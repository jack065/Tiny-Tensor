"""Replay golden-model traces on the vendored RTL (Icarus Verilog + cocotb).

For each tile, the transaction-level models in ``golden_model.py`` generate a
per-cycle stimulus trace with expected outputs; ``replay_test.py`` drives it
into the RTL. A pass means the RTL produces the same outputs at the same cycle
the golden model predicts, i.e. both the numerics *and* the cycle costs used in
the ablations are achievable on the real design.

    python rtl_check/run_rtl_check.py         # writes results/rtl_check.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import golden_model as g  # noqa: E402

BUILD = ROOT / "rtl_check" / "build"
TOPS = {
    "tile1": ("tt_um_mxfp4_quant", ROOT / "rtl" / "tile1_mxfp4_quant.v"),
    "tile2": ("tt_um_mxfp4_tensor_core", ROOT / "rtl" / "tile2_tensor_core.v"),
    "tile3": ("tt_um_vector_sfu", ROOT / "rtl" / "tile3_vector_sfu.v"),
}


def _jsonable(ops):
    return [[o if isinstance(o, str) else int(o) for o in op] for op in ops]


def tile1_traces(rng):
    t = g.Tile1(trace=True)
    blocks = [
        [-128] * 32, [127] * 32, [0] * 32, [(-1) ** i * 127 for i in range(32)],
        list(rng.integers(-128, 128, 32)),
        [int(v) for v in np.clip(rng.normal(0, 3, 32).round(), -128, 127)],
        [int(v) for v in np.clip(rng.standard_t(2, 32) * 12, -128, 127).round()],
        [112] + list(rng.integers(-20, 20, 31)),     # hi2 == 11 -> midmax bump
        [64] + list(rng.integers(-64, 64, 31)),
        list(rng.integers(-7, 8, 9)),                # ragged block (conv1 K=9)
    ]
    n = 0
    for blk in blocks:
        blk = [int(v) for v in blk]
        for mm in (0, 1):
            for fmt in (0, 1):
                t.quantize_block(blk, midmax=mm, fmt=fmt)
                n += 1
    x = [int(v) for v in rng.integers(-128, 128, 32)] + [-128, 127, -1, 0, 15, 16, -16, -17]
    t.ozaki_slice(x, 0)
    t.ozaki_slice(x, 1)
    return [("tile1", f"tile1_{n}blocks_ozaki", t.trace, t.cycles)]


def tile2_traces(rng):
    out = []
    A = rng.integers(-128, 128, (8, 16))
    A[0, :] = -128
    A[1, :] = 127
    B = rng.integers(-128, 128, (16, 3))
    B[:, 0] = -128
    exact = A @ B
    for name, sched, S, merge in (("oz_os_1slot_naive4", "OS", 1, False), ("oz_os_1slot_merged", "OS", 1, True),
                                  ("oz_ws_2slot_merged", "WS", 2, True), ("oz_ws_1slot", "WS", 1, True)):
        tc = g.Tile2(trace=True)
        parts = []
        for j in g.ozaki_jobs(A, B, merge):
            parts += g.run_gemm(tc, j, sched, S)
        acc, sat, _ = g.ozaki_tile3(parts, 8, 3)
        assert np.array_equal(acc, exact) and not sat.any()
        out.append(("tile2", name, tc.trace, tc.total()))
    tc = g.Tile2(trace=True)
    acc, _, _ = g.ozaki_tile3(g.run_ozaki_rerun(tc, A, B), 8, 3)
    assert np.array_equal(acc, exact)
    out.append(("tile2", "oz_2slot_rerun", tc.trace, tc.total()))

    # MXFP4 (E2M1 x E2M1) GEMM with per-32 block segments and a scaled drain.
    X = np.clip(rng.normal(0, 30, (40, 3)).round(), -128, 127).astype(int)
    W = np.clip(rng.normal(0, 30, (8, 40)).round(), -128, 127).astype(int)
    qw = g.t1_quantize(W, "e2m1", 1)
    qx = g.t1_quantize(X.T, "e2m1", 1)
    Kc = 10
    segs = [(s, min(s + 8, Kc), s // 8) for s in range(0, Kc, 8)]
    job = g.GemmJob(qw["nib"], qx["nib"].T, g.FMT_E2M1, segs)
    for sched, S in (("OS", 1), ("WS", 2)):
        tc = g.Tile2(trace=True)
        parts = g.run_gemm(tc, job, sched, S)
        # host: dequantise each block partial with 2^(s_w + s_x) / 4 (E2M1 2x units)
        C = np.zeros((8, 3))
        for i, n, blk, vals in parts:
            for r in range(4):
                C[4 * i + r, n] += vals[r] * 2.0 ** (qw["shift"][4 * i + r, blk] + qx["shift"][n, blk]) / 4
        assert np.allclose(C, qw["val"] @ qx["val"].T)
        tc.set_scale(-2)                       # exercise the barrel shifter too
        tc.scale_commit(1)
        tc.read_raw()
        out.append(("tile2", f"mxfp4_{sched.lower()}_{S}slot_scaled", tc.trace, tc.total()))
    return out


def tile3_traces(rng):
    t = g.Tile3(trace=True)
    A = rng.integers(-128, 128, (8, 16))
    B = rng.integers(-128, 128, (16, 1))
    parts = []
    for j in g.ozaki_jobs(A, B, True):
        parts += g.run_gemm(g.Tile2(), j, "WS", 2)
    acc, _, _ = g.ozaki_tile3(parts, 8, 1, tile3=t)
    assert np.array_equal(acc, A @ B)
    for _ in range(40):
        a, b, sc = int(rng.integers(-32768, 32768)), int(rng.integers(-32768, 32768)), int(rng.integers(0, 4))
        for op in (g.SFU_RELU, g.SFU_LRELU, g.SFU_EW_ADD, g.SFU_SILU, g.SFU_EW_MUL):
            t.write(op, a & 0xFFFF, b & 0xFFFF if op in (g.SFU_EW_ADD, g.SFU_EW_MUL) else None, sc)
            t.start(op, sc)
            t.read_int8(op, sc)
    for _ in range(6):   # fused ReLU + 2x2 max-pool: max(0, a, b, c, d) and argmax
        t.start(g.SFU_OZAKI, 3)
        for v in [0] + [int(x) for x in rng.integers(-3000, 3000, 4)]:
            t.write(g.SFU_MAXPOOL, v & 0xFFFF)
            t.start(g.SFU_MAXPOOL, 0)
        t.check_argmax()
        t.read_int8(g.SFU_MAXPOOL, 0)
    return [("tile3", "tile3_ozaki_acc_and_ops", t.trace, t.cycles)]


def main():
    from cocotb_tools.runner import get_runner

    rng = np.random.default_rng(42)
    traces = tile1_traces(rng) + tile2_traces(rng) + tile3_traces(rng)
    BUILD.mkdir(parents=True, exist_ok=True)
    # Negative control: the same Tile 2 trace with one expected output byte flipped
    # must FAIL, which shows the harness detects a wrong output.
    src_ops = next(ops for t, n, ops, c in traces if n == "oz_ws_2slot_merged")
    bad = [list(op) for op in src_ops]
    chk_idx = [i for i, op in enumerate(bad) if op[0] == "chk"]
    bad[chk_idx[len(chk_idx) // 2]][3] ^= 0x01
    traces.append(("tile2", "NEGATIVE_corrupted_byte", bad,
                   next(c for t, n, o, c in traces if n == "oz_ws_2slot_merged")))

    rows = []
    runners = {}
    for tile, name, ops, cycles in traces:
        top, src = TOPS[tile]
        bdir = BUILD / tile
        if tile not in runners:
            runners[tile] = get_runner("icarus")
            runners[tile].build(sources=[src], hdl_toplevel=top, build_dir=bdir, always=True,
                                timescale=("1ns", "1ps"))
        runner = runners[tile]
        tf = BUILD / f"{name}.json"
        tf.write_text(json.dumps({"name": name, "cycles": int(cycles), "ops": _jsonable(ops)}))
        n_chk = sum(1 for o in ops if o[0] == "chk")
        res = runner.test(hdl_toplevel=top, test_module="replay_test", test_dir=ROOT / "rtl_check",
                          build_dir=bdir, extra_env={"TRACE_FILE": str(tf)},
                          results_xml=str(BUILD / f"{name}.xml"))
        xml = Path(res).read_text()
        ok = "<failure" not in xml and "<error" not in xml
        negative = name.startswith("NEGATIVE")
        passed = (not ok) if negative else ok
        rows.append(dict(tile=tile, trace=name, model_cycles=int(cycles), output_checks=n_chk,
                         expect="FAIL" if negative else "PASS", observed="PASS" if ok else "FAIL",
                         result="PASS" if passed else "FAIL"))
        print(f"[rtl] {name:32s} cycles={cycles:7d} checks={n_chk:6d} expect={'FAIL' if negative else 'PASS'} "
              f"observed={'PASS' if ok else 'FAIL'} -> {'PASS' if passed else 'FAIL'}")
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "rtl_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if not all(r["result"] == "PASS" for r in rows):
        sys.exit("RTL replay FAILED")
    print("RTL replay: all traces PASS (including the negative control)")


if __name__ == "__main__":
    main()
