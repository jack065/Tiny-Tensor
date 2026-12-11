#!/usr/bin/env python3
"""Four reproducible ablations for the 3-tile GF180MCU Mini-GPU.

    python run_ablations.py            # all four ablations -> results/*.csv

Every number comes from ``golden_model.py`` (bit-exact to the RTL, see
``rtl_check/``). Fixed seed 42 everywhere. Ablation 4 combines the
RTL-validated tile cycle counts with an explicit, parameterised host model
(``HOST``); its assumptions are written next to the results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

import golden_model as g

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
DATA = ROOT / "data"
SEED = 42

STORIES_URL = "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin"

MODES = {                      # name -> (Tile 1 fmt, cfg_midmax); None = no quantisation
    "fp32": None,
    "int8": ("int8", None),
    "mxfp4": ("e2m1", 0),
    "mxfp4_midmax": ("e2m1", 1),
    "int4": ("int4", 0),
    "if4": ("if4", 0),
    "if4_midmax": ("if4", 1),
}
MODE_LABEL = {
    "fp32": "FP32 (reference)", "int8": "INT8 staging (Tile 1 input)", "mxfp4": "MXFP4 (OCP, midmax=0)",
    "mxfp4_midmax": "MXFP4 + Midmax", "int4": "INT4 (midmax=0)", "if4": "IF4 (midmax=0)",
    "if4_midmax": "IF4 + Midmax",
}
PRIMARY_MODES = ["fp32", "mxfp4", "mxfp4_midmax", "int4", "if4_midmax"]   # the 5 primary modes


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_csv(path: Path, rows: list[dict]):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k, "")) for k in keys})


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        if math.isinf(v):
            return "inf"
        return f"{v:.6g}"
    return v


def qsnr(ref, x):
    ref = np.asarray(ref, dtype=np.float64)
    den = np.sum((ref - x) ** 2)
    return math.inf if den == 0 else 10 * math.log10(np.sum(ref ** 2) / den)


# ==========================================================================
# Quantisation path: host INT8 staging -> Tile 1 (bit-exact) -> dequantise
# ==========================================================================
def stage_int8(x, axes):
    """Host-side symmetric INT8 staging (absmax / 127) over ``axes``."""
    amax = np.max(np.abs(x), axis=axes, keepdims=True)
    scale = np.where(amax > 0, amax / 127.0, 1.0)
    return np.clip(np.rint(x / scale), -127, 127).astype(np.int64), scale


def fake_quant(x, mode, axes):
    spec = MODES[mode]
    if spec is None:
        return np.asarray(x, dtype=np.float64), None
    q8, s = stage_int8(np.asarray(x, dtype=np.float64), axes)
    if spec[0] == "int8":
        return q8 * s, None
    r = g.t1_quantize(q8, spec[0], spec[1])
    return r["val"] * s, r


def block_stats(r):
    """Tile 1 best_fmt statistics over all blocks of one tensor."""
    n = r["best_int4"].size
    tie = r["err_i4"] == r["err_e2"]
    return dict(n=n, int4=int(r["use_int4"].sum()), e2m1_strict=int((r["err_e2"] < r["err_i4"]).sum()),
                tie=int(tie.sum()), zero=int((r["absmax"] == 0).sum()))


def fmt_mismatch(ra, rw):
    """Fraction of (activation-row, weight-row, K-block) triples whose IF4 formats differ.

    Tile 2 has E2M1xE2M1 and INT4xINT4 modes but no mixed E2M1xINT4 mode, so a
    mismatched pair cannot be issued as one native MAC pass.
    """
    a = ra["use_int4"].reshape(-1, ra["use_int4"].shape[-1]).astype(float)
    w = rw["use_int4"].reshape(-1, rw["use_int4"].shape[-1]).astype(float)
    fa, fw = a.mean(0), w.mean(0)
    return float(np.mean(fa * (1 - fw) + (1 - fa) * fw))


# ==========================================================================
# Workload 1: 8x8 digits CNN (NumPy, trained here)
# ==========================================================================
def im2col(x):
    B, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.empty((B, C, 3, 3, H, W), dtype=x.dtype)
    for i in range(3):
        for j in range(3):
            cols[:, :, i, j] = xp[:, :, i:i + H, j:j + W]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(B, H * W, C * 9)


def col2im(dc, shape):
    B, C, H, W = shape
    cols = dc.reshape(B, H, W, C, 3, 3).transpose(0, 3, 4, 5, 1, 2)
    xp = np.zeros((B, C, H + 2, W + 2), dtype=dc.dtype)
    for i in range(3):
        for j in range(3):
            xp[:, :, i:i + H, j:j + W] += cols[:, :, i, j]
    return xp[:, :, 1:-1, 1:-1]


def maxpool(x):
    B, C, H, W = x.shape
    return x.reshape(B, C, H // 2, 2, W // 2, 2).max(axis=(3, 5))


def maxpool_back(dout, x, out):
    up = np.repeat(np.repeat(out, 2, 2), 2, 3)
    mask = (x == up)
    mask = mask / np.maximum(1, np.repeat(np.repeat(mask.reshape(*out.shape[:2], out.shape[2], 2, out.shape[3], 2)
                                                    .sum(axis=(3, 5)), 2, 2), 2, 3))
    return np.repeat(np.repeat(dout, 2, 2), 2, 3) * mask


CNN_LAYERS = [("conv1", 8, 9), ("conv2", 16, 72), ("fc", 10, 64)]


def cnn_forward(p, x, lin=None):
    """Conv3x3(1->8)+ReLU+Pool -> Conv3x3(8->16)+ReLU+Pool -> FC(64->10).

    ``lin(name, X[B,P,K], W[O,K]) -> X @ W.T`` lets the quantised paths replace
    every GEMM; returns logits and the per-layer (input, pre-activation) caps.
    """
    lin = lin or (lambda n, X, W: X @ W.T)
    B = x.shape[0]
    caps = {}
    c1 = im2col(x)
    z1 = lin("conv1", c1, p["W1"]) + p["b1"]
    caps["conv1"] = (c1, z1)
    a1 = np.maximum(z1.transpose(0, 2, 1).reshape(B, 8, 8, 8), 0)
    p1 = maxpool(a1)
    c2 = im2col(p1)
    z2 = lin("conv2", c2, p["W2"]) + p["b2"]
    caps["conv2"] = (c2, z2)
    a2 = np.maximum(z2.transpose(0, 2, 1).reshape(B, 16, 4, 4), 0)
    p2 = maxpool(a2)
    f = p2.reshape(B, 1, 64)
    z3 = lin("fc", f, p["W3"]) + p["b3"]
    caps["fc"] = (f, z3)
    return z3[:, 0], caps, (c1, z1, a1, p1, c2, z2, a2, p2, f)


def cnn_train(Xtr, ytr, epochs=60, bs=32, lr=3e-3):
    rng = np.random.default_rng(SEED)
    p = {
        "W1": rng.normal(0, math.sqrt(2 / 9), (8, 9)), "b1": np.zeros(8),
        "W2": rng.normal(0, math.sqrt(2 / 72), (16, 72)), "b2": np.zeros(16),
        "W3": rng.normal(0, math.sqrt(2 / 64), (10, 64)), "b3": np.zeros(10),
    }
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    t = 0
    for _ in range(epochs):
        idx = rng.permutation(len(ytr))
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            x, y = Xtr[b], ytr[b]
            B = len(b)
            logits, _, (c1, z1, a1, p1, c2, z2, a2, p2, f) = cnn_forward(p, x)
            pr = np.exp(logits - logits.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            dz3 = pr
            dz3[np.arange(B), y] -= 1
            dz3 /= B
            gr = {"W3": dz3.T @ f[:, 0], "b3": dz3.sum(0)}
            dp2 = (dz3 @ p["W3"]).reshape(p2.shape)
            dz2 = maxpool_back(dp2, a2, p2) * (a2 > 0)
            dz2m = dz2.reshape(B, 16, 16).transpose(0, 2, 1)
            gr["W2"] = np.einsum("bpo,bpk->ok", dz2m, c2)
            gr["b2"] = dz2m.sum((0, 1))
            dp1 = col2im(dz2m @ p["W2"], p1.shape)
            dz1 = maxpool_back(dp1, a1, p1) * (a1 > 0)
            dz1m = dz1.reshape(B, 8, 64).transpose(0, 2, 1)
            gr["W1"] = np.einsum("bpo,bpk->ok", dz1m, c1)
            gr["b1"] = dz1m.sum((0, 1))
            t += 1
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * gr[k]
                v[k] = 0.999 * v[k] + 0.001 * gr[k] ** 2
                p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    return {k: val.astype(np.float32).astype(np.float64) for k, val in p.items()}


def load_digits_split():
    from sklearn.datasets import load_digits
    d = load_digits()
    X = (d.images / 16.0)[:, None].astype(np.float64)
    y = d.target
    idx = np.random.default_rng(SEED).permutation(len(y))
    n_test = int(round(0.3 * len(y)))
    return X[idx[n_test:]], y[idx[n_test:]], X[idx[:n_test]], y[idx[:n_test]]


# ==========================================================================
# Workload 2: stories260K (llama2.c) Transformer
# ==========================================================================
def get_stories260k():
    DATA.mkdir(exist_ok=True)
    path = DATA / "stories260K.bin"
    if not path.exists():
        try:
            log(f"downloading {STORIES_URL}")
            urllib.request.urlretrieve(STORIES_URL, path)
        except Exception as e:                         # pragma: no cover
            log(f"download failed ({e}); falling back to synthetic heavy-tailed weights")
            return None
    return path


def load_llama2c(path):
    hdr = np.fromfile(path, dtype=np.int32, count=7)
    dim, hidden, L, H, KVH, vocab, seq = (int(v) for v in hdr)
    shared = vocab > 0
    vocab = abs(vocab)
    f = np.fromfile(path, dtype=np.float32, offset=28).astype(np.float64)
    hs, kv_dim = dim // H, dim * KVH // H
    ptr = 0

    def take(*shape):
        nonlocal ptr
        n = int(np.prod(shape))
        a = f[ptr:ptr + n].reshape(shape)
        ptr += n
        return a

    P = dict(dim=dim, hidden=hidden, L=L, H=H, KVH=KVH, vocab=vocab, seq=seq, hs=hs, kv_dim=kv_dim)
    P["emb"] = take(vocab, dim)
    P["rms_att"] = take(L, dim)
    P["wq"], P["wk"], P["wv"], P["wo"] = take(L, dim, dim), take(L, kv_dim, dim), take(L, kv_dim, dim), take(L, dim, dim)
    P["rms_ffn"] = take(L, dim)
    P["w1"], P["w2"], P["w3"] = take(L, hidden, dim), take(L, dim, hidden), take(L, hidden, dim)
    P["rms_final"] = take(dim)
    take(seq, hs // 2)
    take(seq, hs // 2)
    P["wcls"] = P["emb"] if shared else take(vocab, dim)
    assert ptr == len(f), "unexpected checkpoint layout"
    P["source"] = "stories260K.bin (karpathy/tinyllamas, real trained weights)"
    return P


def synthetic_llm():                                   # pragma: no cover - offline fallback only
    rng = np.random.default_rng(SEED)
    dim, hidden, L, H, KVH, vocab = 64, 172, 5, 8, 4, 512
    hs, kv_dim = dim // H, dim * KVH // H
    t = lambda *s: rng.standard_t(3, s) * 0.08
    P = dict(dim=dim, hidden=hidden, L=L, H=H, KVH=KVH, vocab=vocab, seq=512, hs=hs, kv_dim=kv_dim)
    P.update(emb=t(vocab, dim), rms_att=np.ones((L, dim)) * (1 + rng.pareto(3, (L, dim))),
             wq=t(L, dim, dim), wk=t(L, kv_dim, dim), wv=t(L, kv_dim, dim), wo=t(L, dim, dim),
             rms_ffn=np.ones((L, dim)) * (1 + rng.pareto(3, (L, dim))),
             w1=t(L, hidden, dim), w2=t(L, dim, hidden), w3=t(L, hidden, dim), rms_final=np.ones(dim))
    P["wcls"] = P["emb"]
    P["source"] = "SYNTHETIC heavy-tailed stand-in (stories260K.bin unavailable)"
    return P


def rmsnorm(x, w):
    return x * w / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)


def rope(v, n_rot_dims, hs):
    T = v.shape[0]
    out = v.copy()
    pos = np.arange(T)[:, None]
    i = np.arange(0, n_rot_dims, 2)
    freq = 1.0 / np.power(10000.0, (i % hs) / hs)
    ang = pos * freq
    c, s = np.cos(ang), np.sin(ang)
    v0, v1 = v[:, i], v[:, i + 1]
    out[:, i] = v0 * c - v1 * s
    out[:, i + 1] = v0 * s + v1 * c
    return out


LLM_LINEARS = ["wq", "wk", "wv", "wo", "w1", "w3", "w2"]


def llm_forward(P, tokens, lin=None):
    """Teacher-forced forward over one sequence (llama2.c ``run.c`` semantics)."""
    lin = lin or (lambda n, X, W: X @ W.T)
    T = len(tokens)
    dim, hs, H, KVH = P["dim"], P["hs"], P["H"], P["KVH"]
    x = P["emb"][tokens].copy()
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for l in range(P["L"]):
        xb = rmsnorm(x, P["rms_att"][l])
        q = lin(f"L{l}.wq", xb, P["wq"][l])
        k = lin(f"L{l}.wk", xb, P["wk"][l])
        v = lin(f"L{l}.wv", xb, P["wv"][l])
        q = rope(q, dim, hs)
        k = rope(k, P["kv_dim"], hs)
        qh = q.reshape(T, H, hs).transpose(1, 0, 2)
        kh = np.repeat(k.reshape(T, KVH, hs).transpose(1, 0, 2), H // KVH, axis=0)
        vh = np.repeat(v.reshape(T, KVH, hs).transpose(1, 0, 2), H // KVH, axis=0)
        sc = qh @ kh.transpose(0, 2, 1) / math.sqrt(hs) + mask
        sc = np.exp(sc - sc.max(-1, keepdims=True))
        sc /= sc.sum(-1, keepdims=True)
        att = (sc @ vh).transpose(1, 0, 2).reshape(T, dim)
        x = x + lin(f"L{l}.wo", att, P["wo"][l])
        xb = rmsnorm(x, P["rms_ffn"][l])
        h1 = lin(f"L{l}.w1", xb, P["w1"][l])
        h3 = lin(f"L{l}.w3", xb, P["w3"][l])
        h = h1 / (1 + np.exp(-h1)) * h3
        x = x + lin(f"L{l}.w2", h, P["w2"][l])
    x = rmsnorm(x, P["rms_final"])
    return lin("cls", x, P["wcls"])


def llm_sample_sequences(P, n_seq=6, T=128):
    """Sequences sampled (temperature 1) from the FP32 model, starting at BOS=1."""
    rng = np.random.default_rng(SEED)
    seqs = []
    for _ in range(n_seq):
        toks = [1]
        while len(toks) < T:
            lg = llm_forward(P, np.array(toks))[-1]
            pr = np.exp(lg - lg.max())
            pr /= pr.sum()
            toks.append(int(rng.choice(len(pr), p=pr)))
        seqs.append(np.array(toks))
    return seqs


# ==========================================================================
# Ablation 1: quantisation format & scaling
# ==========================================================================
class QuantLinear:
    """GEMM hook: Q(x) @ Q(W).T with per-mode cached weight quantisation."""

    def __init__(self, mode, act_axes, weights_cache):
        self.mode, self.act_axes, self.wc = mode, act_axes, weights_cache
        self.caps = {}

    def wq(self, name, W):
        key = (self.mode, name)
        if key not in self.wc:
            self.wc[key] = fake_quant(W, self.mode, (-1,))
        return self.wc[key]

    def __call__(self, name, X, W):
        Wq, _ = self.wq(name, W)
        Xq, _ = fake_quant(X, self.mode, self.act_axes)
        y = Xq @ Wq.T
        self.caps.setdefault(name, []).append(y)
        return y


def ablation1(P_llm):
    rows, summary, fmt_rows = [], [], []

    # ---------------- CNN ----------------
    log("Ablation 1: training 8x8 digits CNN (NumPy, seed 42)")
    Xtr, ytr, Xte, yte = load_digits_split()
    p = cnn_train(Xtr, ytr)
    ref_logits, ref_caps, _ = cnn_forward(p, Xte)
    ref_acc = float((ref_logits.argmax(1) == yte).mean())
    log(f"  CNN FP32 test accuracy {100 * ref_acc:.2f}% on {len(yte)} images")
    wmap = {"conv1": p["W1"], "conv2": p["W2"], "fc": p["W3"]}
    wc = {}
    for mode in MODES:
        ql = QuantLinear(mode, (1, 2), wc)
        logits, caps, _ = cnn_forward(p, Xte, ql if mode != "fp32" else None)
        acc = float((logits.argmax(1) == yte).mean())
        qs_out = []
        for name, O, K in CNN_LAYERS:
            Xref, Zref = ref_caps[name]
            Xq, ra = fake_quant(Xref, mode, (1, 2))
            Wq, rw = fake_quant(wmap[name], mode, (-1,))
            row = dict(workload="CNN-digits", layer=name, mode=mode, mode_label=MODE_LABEL[mode], K=K,
                       qsnr_act_db=qsnr(Xref, Xq), qsnr_w_db=qsnr(wmap[name], Wq),
                       qsnr_out_db=qsnr(Zref, caps[name][1]))
            qs_out.append(row["qsnr_out_db"])
            if ra is not None:
                sa, sw = block_stats(ra), block_stats(rw)
                row.update(act_blocks=sa["n"], act_int4_pct=100 * sa["int4"] / sa["n"],
                           act_best_int4_pct=100 * float(ra["best_int4"].mean()),
                           act_tie_pct=100 * sa["tie"] / sa["n"], act_zero_block_pct=100 * sa["zero"] / sa["n"],
                           w_blocks=sw["n"], w_int4_pct=100 * sw["int4"] / sw["n"],
                           w_best_int4_pct=100 * float(rw["best_int4"].mean()),
                           w_tie_pct=100 * sw["tie"] / sw["n"],
                           act_e2m1_sat_per_blk=float(ra["sat_count"].mean()))
                if MODES[mode][0] == "if4":
                    row["if4_fmt_mismatch_pct"] = 100 * fmt_mismatch(ra, rw)
            rows.append(row)
        summary.append(dict(workload="CNN-digits", mode=mode, mode_label=MODE_LABEL[mode],
                            top1_acc_pct=100 * acc, delta_acc_pp=100 * (acc - ref_acc),
                            mean_qsnr_out_db=float(np.mean(qs_out)) if mode != "fp32" else math.inf,
                            mean_qsnr_act_db=float(np.mean([r["qsnr_act_db"] for r in rows[-3:]])),
                            n_test=len(yte)))
        log(f"  CNN {mode:13s} top-1 {100 * acc:6.2f}%  mean out-QSNR {summary[-1]['mean_qsnr_out_db']:.2f} dB")

    # ---------------- LLM ----------------
    log(f"Ablation 1: LLM workload from {P_llm['source']}")
    seqs = llm_sample_sequences(P_llm)
    ref_logits, ref_lin = [], QuantLinear("fp32", (-1,), {})
    ref_x = {}

    def ref_hook(name, X, W):
        ref_x.setdefault(name, []).append(X)
        return ref_lin(name, X, W)

    for s in seqs:
        ref_logits.append(llm_forward(P_llm, s, ref_hook))
    RL = np.concatenate(ref_logits)
    tgt = np.concatenate([s[1:] for s in seqs])
    keep = np.concatenate([np.arange(len(s) - 1) + off for s, off in
                           zip(seqs, np.cumsum([0] + [len(s) for s in seqs[:-1]]))])

    def nll(LG):
        lg = LG[keep]
        lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1)) + lg.max(1)
        return float(np.mean(lse - lg[np.arange(len(tgt)), tgt]))

    ref_nll = nll(RL)
    wmapL = {f"L{l}.{n}": P_llm[n][l] for l in range(P_llm["L"]) for n in LLM_LINEARS}
    wmapL["cls"] = P_llm["wcls"]
    Xref = {k: np.concatenate(v) for k, v in ref_x.items()}
    Yref = {k: np.concatenate(v) for k, v in ref_lin.caps.items()}
    wc = {}
    for mode in MODES:
        ql = QuantLinear(mode, (-1,), wc)
        LG = np.concatenate([llm_forward(P_llm, s, ql) for s in seqs])
        cos = np.sum(LG * RL, 1) / (np.linalg.norm(LG, axis=1) * np.linalg.norm(RL, axis=1))
        qs_out, qs_act = [], []
        for name in wmapL:
            Wq, rw = fake_quant(wmapL[name], mode, (-1,))
            Xq, ra = fake_quant(Xref[name], mode, (-1,))
            row = dict(workload="stories260K", layer=name, mode=mode, mode_label=MODE_LABEL[mode],
                       K=wmapL[name].shape[1], qsnr_act_db=qsnr(Xref[name], Xq), qsnr_w_db=qsnr(wmapL[name], Wq),
                       qsnr_out_db=qsnr(Yref[name], np.concatenate(ql.caps[name])))
            qs_out.append(row["qsnr_out_db"])
            qs_act.append(row["qsnr_act_db"])
            if ra is not None:
                sa, sw = block_stats(ra), block_stats(rw)
                row.update(act_blocks=sa["n"], act_int4_pct=100 * sa["int4"] / sa["n"],
                           act_best_int4_pct=100 * float(ra["best_int4"].mean()),
                           act_tie_pct=100 * sa["tie"] / sa["n"], act_zero_block_pct=100 * sa["zero"] / sa["n"],
                           w_blocks=sw["n"], w_int4_pct=100 * sw["int4"] / sw["n"],
                           w_best_int4_pct=100 * float(rw["best_int4"].mean()),
                           w_tie_pct=100 * sw["tie"] / sw["n"],
                           act_e2m1_sat_per_blk=float(ra["sat_count"].mean()))
                if MODES[mode][0] == "if4":
                    row["if4_fmt_mismatch_pct"] = 100 * fmt_mismatch(ra, rw)
            rows.append(row)
        m_nll = nll(LG)
        summary.append(dict(workload="stories260K", mode=mode, mode_label=MODE_LABEL[mode],
                            mean_qsnr_out_db=float(np.mean(qs_out)) if mode != "fp32" else math.inf,
                            mean_qsnr_act_db=float(np.mean(qs_act)),
                            logit_cosine=float(cos.mean()), logit_mse=float(np.mean((LG - RL) ** 2)),
                            top1_agree_pct=100 * float((LG.argmax(1) == RL.argmax(1)).mean()),
                            ppl=math.exp(m_nll), delta_ppl=math.exp(m_nll) - math.exp(ref_nll),
                            n_tokens=len(RL), source=P_llm["source"]))
        log(f"  LLM {mode:13s} cos {summary[-1]['logit_cosine']:.5f}  PPL {summary[-1]['ppl']:.3f}  "
            f"mean out-QSNR {summary[-1]['mean_qsnr_out_db']:.2f} dB")

    # ---------------- IF4 block-format census ----------------
    for wl in ("CNN-digits", "stories260K"):
        for mode in ("if4_midmax", "if4"):
            sel = [r for r in rows if r["workload"] == wl and r["mode"] == mode]
            for kind in ("act", "w"):
                nb = sum(r[f"{kind}_blocks"] for r in sel)
                n_i4 = sum(r[f"{kind}_int4_pct"] * r[f"{kind}_blocks"] / 100 for r in sel)
                rec = dict(workload=wl, mode=mode, tensor="activations" if kind == "act" else "weights",
                           blocks=nb, int4_pct=100 * n_i4 / nb, e2m1_pct=100 - 100 * n_i4 / nb)
                rec["tie_pct"] = sum(r[f"{kind}_tie_pct"] * r[f"{kind}_blocks"] / 100 for r in sel) / nb * 100
                rec["e2m1_strictly_better_pct"] = rec["e2m1_pct"] - rec["tie_pct"]
                if kind == "act":
                    rec["zero_block_pct"] = sum(r["act_zero_block_pct"] * r["act_blocks"] / 100 for r in sel) / nb * 100
                    rec["fmt_mismatch_pct"] = float(np.mean([r["if4_fmt_mismatch_pct"] for r in sel]))
                fmt_rows.append(rec)
    return rows, summary, fmt_rows, p, (Xte, yte)


def verify_cnn_through_tile2(p, Xte, n_img=4):
    """Bit-exact check: CNN conv2 / fc GEMMs via Tile 2 integer partials == float path."""
    rng = np.random.default_rng(SEED)
    imgs = Xte[rng.choice(len(Xte), n_img, replace=False)]
    _, caps, _ = cnn_forward(p, imgs)
    n_checked = 0
    for mode, fmt_t2, unit in (("mxfp4_midmax", g.FMT_E2M1, 4.0), ("int4", g.FMT_INT4, 1.0)):
        fmt, mm = MODES[mode]
        for name, W in (("conv2", p["W2"]), ("fc", p["W3"])):
            X = caps[name][0]
            w8, ws = stage_int8(W, (-1,))
            rw = g.t1_quantize(w8, fmt, mm)
            for b in range(n_img):
                x8, xs = stage_int8(X[b], (0, 1))
                rx = g.t1_quantize(x8, fmt, mm)
                Kc = -(-W.shape[1] // 4)
                segs = [(s, min(s + 8, Kc), s // 8) for s in range(0, Kc, 8)]
                job = g.GemmJob(rw["nib"], rx["nib"].T, fmt_t2, segs)
                tc = g.Tile2()
                parts = g.run_gemm(tc, job, "WS", 2, n_tile=8)
                C = np.zeros((W.shape[0], X.shape[1]))
                for i, n, blk, vals in parts:
                    for r in range(4):
                        o = 4 * i + r
                        if o < W.shape[0]:
                            C[o, n] += vals[r] * 2.0 ** (rw["shift"][o, blk] + rx["shift"][n, blk]) / unit
                ref = rw["val"] @ rx["val"].T
                assert np.array_equal(C, ref), (mode, name)
                n_checked += 1
    return n_checked


# ==========================================================================
# Ablation 2: Ozaki INT8 x INT8 emulation
# ==========================================================================
def ozaki_cases(n_total=1000, size=64):
    rng = np.random.default_rng(SEED)
    S = (size, size)
    chk = np.indices(S).sum(0) % 2
    corner = [
        ("all_min_x_all_min", np.full(S, -128), np.full(S, -128)),
        ("all_max_x_all_max", np.full(S, 127), np.full(S, 127)),
        ("all_min_x_all_max", np.full(S, -128), np.full(S, 127)),
        ("all_max_x_all_min", np.full(S, 127), np.full(S, -128)),
        ("checker_min_max", np.where(chk, -128, 127), np.where(chk, -128, 127)),
        ("checker_min_max_T", np.where(chk, -128, 127), np.where(chk, 127, -128)),
        ("alt_sign_rows", np.where(np.indices(S)[0] % 2, -128, 127), np.where(np.indices(S)[1] % 2, 127, -128)),
        ("alt_sign_cols", np.where(np.indices(S)[1] % 2, -128, 127), np.where(np.indices(S)[0] % 2, -128, 127)),
        ("zeros", np.zeros(S, int), rng.integers(-128, 128, S)),
        ("identity_x_rand", np.eye(size, dtype=int) * 127, rng.integers(-128, 128, S)),
        ("minus1_x_minus1", np.full(S, -1), np.full(S, -1)),
        ("limb_edges", rng.choice([-128, -113, -17, -16, -15, -1, 0, 1, 15, 16, 17, 112, 127], S),
         rng.choice([-128, -113, -17, -16, -15, -1, 0, 1, 15, 16, 17, 112, 127], S)),
    ]
    cases = [(n, a.astype(np.int64), b.astype(np.int64)) for n, a, b in corner]
    kinds = ["uniform", "heavy_tail", "sparse", "extremes"]
    i = 0
    while len(cases) < n_total:
        kind = kinds[i % 4]
        if kind == "uniform":
            A, B = rng.integers(-128, 128, S), rng.integers(-128, 128, S)
        elif kind == "heavy_tail":
            A = np.clip(np.rint(rng.standard_t(2, S) * 20), -128, 127)
            B = np.clip(np.rint(rng.standard_t(2, S) * 20), -128, 127)
        elif kind == "sparse":
            A = rng.integers(-128, 128, S) * (rng.random(S) < 0.1)
            B = rng.integers(-128, 128, S) * (rng.random(S) < 0.1)
        else:
            A, B = rng.choice([-128, 127], S), rng.choice([-128, -127, 126, 127], S)
        cases.append((f"rand_{kind}", A.astype(np.int64), B.astype(np.int64)))
        i += 1
    return cases, len(corner)


def ozaki_vectorized(A, B, sched):
    """Vectorised Tile1 -> Tile2 -> Tile3 Ozaki path with the partial order of ``sched``.

    'os4' naive 4 passes / 4 partials, 'os3' HL+LH merged / 3 partials,
    'ws2' dual-bank 2-chunk slabs (32 partials), 'rerun' W_hi/W_lo + RERUN (48).
    """
    parts, tags = [], []
    if sched == "rerun":
        ah, al = g.t1_ozaki_slice(A)
        bh, bl = g.t1_ozaki_slice(B)
        for k in range(A.shape[1] // 4):
            s = slice(4 * k, 4 * k + 4)
            parts.append(g.t2_partial(ah[:, s], bh[s], g.FMT_INT4))
            tags.append(2)
            parts.append(g.wrap16(g.t2_partial(al[:, s], bh[s], g.FMT_U4I4) + g.t2_partial(ah[:, s], bl[s], g.FMT_I4U4)))
            tags.append(1)
            parts.append(g.t2_partial(al[:, s], bl[s], g.FMT_UINT4))
            tags.append(0)
    else:
        jobs = g.ozaki_jobs(A, B, merge_mid=(sched != "os4"))
        for j in jobs:
            for (ks, ke, tag) in j.segments:
                step = 2 if sched == "ws2" else ke - ks
                for s0 in range(ks, ke, step):
                    acc = 0
                    for k in range(s0, min(s0 + step, ke)):
                        sl = slice(4 * k, 4 * k + 4)
                        acc = acc + g.t2_partial(j.w[:, sl], j.x[sl], j.chunk_fmt[k])
                    parts.append(g.wrap16(acc))
                    tags.append(tag)
    acc, sat = g.t3_ozaki_acc(parts, tags)
    return acc, sat, len(parts)


def best_schedule(job, slots, n_tile=None, candidates=("OS", "WS")):
    res = {}
    for sch in candidates:
        tc = g.Tile2(functional=False)
        g.run_gemm(tc, job, sch, slots, n_tile)
        res[sch] = (tc.total(), dict(tc.cyc), tc.n_drains, tc.n_weight_loads)
    best = min(res, key=lambda k: res[k][0])
    return best, res


def ozaki_cycle_rows(M=64, K=64, N=64):
    """Tile 2 (and Tile 1 / Tile 3) cycle cost of a 64x64 INT8 GEMM per schedule."""
    rows = []
    t1_slice = 2 * 2 * (M * K + K * N) * g.CYC_WR / 2          # 2 limbs x 2 operands, 2 cyc/elem

    def add(name, cfg, cyc, drains, wloads, note=""):
        P = drains / ((-(-M // 4)) * N)
        t3 = M * N * (g.T3_CYC_CLEAR + P * g.T3_CYC_PARTIAL + g.T3_CYC_READ24) if "INT4" not in name else 0
        rows.append(dict(section="cycles", schedule=name, pe_config=cfg, M=M, K=K, N=N,
                         tile2_load_w=cyc["load_w"], tile2_load_a=cyc["load_a"], tile2_compute=cyc["compute"],
                         tile2_drain=cyc["drain"], tile2_total=sum(cyc.values()), weight_tile_loads=wloads,
                         partials_per_output=P, tile1_slice_cycles=0 if "INT4" in name else t1_slice,
                         tile3_recomb_cycles=t3, note=note))

    int4 = g.GemmJob.shape_only(M, K, N, g.FMT_INT4)
    for S, cfg in ((1, "1-slot"), (2, "2-slot")):
        b, res = best_schedule(int4, S)
        add(f"INT4 single pass ({b})", cfg, res[b][1], res[b][2], res[b][3], "4-bit operands, not exact INT8")
    for merge, nm in ((False, "Ozaki naive 4-pass (OS)"), (True, "Ozaki HL+LH merged, 3 acc (OS)")):
        tc = g.Tile2(functional=False)
        for j in g.ozaki_jobs((M, K), N, merge, shape_only=True):
            g.run_gemm(tc, j, "OS", 1)
        add(nm, "1-slot", tc.cyc, tc.n_drains, tc.n_weight_loads,
            "each limb tile reloaded per chunk; one drain per pass")
    tc = g.Tile2(functional=False)
    for j in g.ozaki_jobs((M, K), N, True, shape_only=True):
        g.run_gemm(tc, j, "WS", 1)
    add("Ozaki weight-stationary 1-chunk (WS)", "1-slot", tc.cyc, tc.n_drains, tc.n_weight_loads,
        "weights reused across columns; one drain per chunk")
    tc = g.Tile2(functional=False)
    for j in g.ozaki_jobs((M, K), N, True, shape_only=True):
        g.run_gemm(tc, j, "WS", 2)
    add("Ozaki dual-bank 2-chunk slab (WS)", "2-slot", tc.cyc, tc.n_drains, tc.n_weight_loads,
        "two resident chunk tiles per column; one drain per 2 chunks")
    tc = g.Tile2(functional=False)
    g.run_ozaki_rerun(tc, shape=(M, K, N))
    add("Ozaki dual-bank W_hi/W_lo + RERUN_ACT_BUF", "2-slot", tc.cyc, tc.n_drains, tc.n_weight_loads,
        "single accumulator set forces 3 drains per chunk")
    base = rows[0]["tile2_total"]
    same = {r["pe_config"]: r["tile2_total"] for r in rows if r["schedule"].startswith("INT4")}
    for r in rows:
        r["tile2_vs_int4_1slot"] = r["tile2_total"] / base
        r["tile2_vs_int4_same_config"] = r["tile2_total"] / same[r["pe_config"]]
        r["tile2_ms_at_18MHz"] = r["tile2_total"] / (g.F_OP_MHZ * 1e3)
    return rows


def ablation2(n_total=1000):
    cases, n_corner = ozaki_cases(n_total)
    log(f"Ablation 2: {len(cases)} INT8x INT8 64x64 GEMMs ({n_corner} corner cases), 4 partial orderings each")
    stats = {s: dict(max_err=0, n_err=0, sat=0) for s in ("os4", "os3", "ws2", "rerun")}
    kinds = Counter()
    for name, A, B in cases:
        exact = A @ B
        kinds[name.split("_")[0] if name.startswith("rand") else "corner"] += 1
        for s in stats:
            acc, sat, _ = ozaki_vectorized(A, B, s)
            e = int(np.abs(acc - exact).max())
            stats[s]["max_err"] = max(stats[s]["max_err"], e)
            stats[s]["n_err"] += int(e != 0)
            stats[s]["sat"] += int(sat.any())
    # transaction-level cross-check of the vectorised path on full-size GEMMs
    log("  cross-checking vectorised Ozaki vs transaction-level Tile 2/Tile 3 models (full 64x64)")
    xcheck = 0
    for name, A, B in (cases[0], cases[4], cases[n_corner]):
        exact = A @ B
        for sch, S, merge in (("OS", 1, False), ("OS", 1, True), ("WS", 2, True)):
            tc = g.Tile2()
            parts = []
            for j in g.ozaki_jobs(A, B, merge):
                parts += g.run_gemm(tc, j, sch, S)
            acc, _, _ = g.ozaki_tile3(parts, 64, 64)
            assert np.array_equal(acc, exact), (name, sch)
            xcheck += 1
        tc = g.Tile2()
        acc, _, _ = g.ozaki_tile3(g.run_ozaki_rerun(tc, A, B), 64, 64)
        assert np.array_equal(acc, exact)
        xcheck += 1
    rows = []
    for s, label in (("os4", "naive 4-pass, 4 partials"), ("os3", "HL+LH merged, 3 partials"),
                     ("ws2", "dual-bank slab, 32 partials"), ("rerun", "W_hi/W_lo+RERUN, 48 partials")):
        st = stats[s]
        assert st["max_err"] == 0 and st["n_err"] == 0 and st["sat"] == 0, f"Ozaki {s} not exact: {st}"
        rows.append(dict(section="verification", schedule=label, n_gemms=len(cases), n_corner_cases=n_corner,
                         n_random=len(cases) - n_corner, max_abs_err=st["max_err"], gemms_with_error=st["n_err"],
                         acc24_saturation_events=st["sat"], bit_errors=0,
                         transaction_level_xchecks=xcheck, result="PASS"))
    log(f"  Ozaki: {len(cases)} GEMMs x 4 orderings, max |err| = 0, 0 saturation events; "
        f"{xcheck} full-size transaction-level cross-checks PASS")
    cyc = ozaki_cycle_rows()
    for r in cyc:
        log(f"  {r['pe_config']:6s} {r['schedule']:44s} Tile2 {r['tile2_total']:8d} cyc "
            f"({r['tile2_vs_int4_same_config']:.2f}x INT4 same PE, {r['tile2_vs_int4_1slot']:.2f}x 1-slot INT4)  "
            f"partials/out {r['partials_per_output']:.0f}")
    return rows + cyc


# ==========================================================================
# Ablation 3: dual-bank PE payoff
# ==========================================================================
def llm_jobs(P, N):
    d, h, kv = P["dim"], P["hidden"], P["kv_dim"]
    seg = g.K_BLOCK // 4
    per_layer = [("wq", d, d), ("wk", kv, d), ("wv", kv, d), ("wo", d, d), ("w1", h, d), ("w3", h, d), ("w2", d, h)]
    jobs = []
    for l in range(P["L"]):
        for nm, M, K in per_layer:
            jobs.append(g.GemmJob.shape_only(M, K, N, g.FMT_E2M1, seg, name=f"L{l}.{nm}"))
    jobs.append(g.GemmJob.shape_only(P["vocab"], d, N, g.FMT_E2M1, seg, name="cls"))
    return jobs


def cnn_jobs():
    seg = g.K_BLOCK // 4
    return [g.GemmJob.shape_only(8, 9, 64, g.FMT_E2M1, seg, name="conv1"),
            g.GemmJob.shape_only(16, 72, 16, g.FMT_E2M1, seg, name="conv2"),
            g.GemmJob.shape_only(10, 64, 1, g.FMT_E2M1, seg, name="fc")]


_SCHED_CACHE = {}


def eval_job(job, S, n_tile, sched):
    key = (job.M, job.K, job.N, tuple(job.segments), tuple(job.chunk_fmt), S, n_tile, sched)
    if key not in _SCHED_CACHE:
        tc = g.Tile2(functional=False)
        g.run_gemm(tc, job, sched, S, n_tile)
        _SCHED_CACHE[key] = (dict(tc.cyc), tc.n_drains, tc.n_weight_loads)
    return _SCHED_CACHE[key]


def run_workload(jobs, S, n_tile=None, cost=None):
    """Per-GEMM schedule choice minimising ``cost(cyc, drains)`` (default: Tile 2 cycles)."""
    cost = cost or (lambda cyc, dr, job: sum(cyc.values()))
    tot = dict.fromkeys(g.Tile2.CATS, 0)
    drains = wl = 0
    mix = Counter()
    for job in jobs:
        opts = {s: eval_job(job, S, n_tile, s) for s in ("OS", "WS")}
        b = min(opts, key=lambda s: cost(opts[s][0], opts[s][1], job))
        for k in tot:
            tot[k] += opts[b][0][k]
        drains += opts[b][1]
        wl += opts[b][2]
        mix[b] += 1
    return tot, drains, wl, mix


def ozaki_workload(S, cost=None):
    """Best Ozaki schedule for a PE config (OS / WS slab, plus RERUN on 2-slot)."""
    cost = cost or (lambda cyc, dr: sum(cyc.values()))
    cands = {}
    for sch in ("OS", "WS"):
        tc = g.Tile2(functional=False)
        for j in g.ozaki_jobs((64, 64), 64, True, shape_only=True):
            g.run_gemm(tc, j, sch, S)
        cands[f"{sch}-merged"] = (dict(tc.cyc), tc.n_drains, tc.n_weight_loads)
    if S == 2:
        tc = g.Tile2(functional=False)
        g.run_ozaki_rerun(tc, shape=(64, 64, 64))
        cands["W_hi/W_lo+RERUN"] = (dict(tc.cyc), tc.n_drains, tc.n_weight_loads)
    b = min(cands, key=lambda k: cost(cands[k][0], cands[k][1]))
    return b, cands


def ablation3(P):
    rows = []
    wls = [("stories260K B=1 decode", llm_jobs(P, 1), None, "per token", 1),
           ("stories260K B=8 prefill", llm_jobs(P, 8), None, "per 8 tokens", 8),
           ("CNN 3x3 im2col", cnn_jobs(), 8, "per image", 1)]
    log("Ablation 3: dual-bank PE payoff (min-cycle schedule per GEMM)")
    for name, jobs, n_tile, unit, _ in wls:
        res = {}
        for S, cfg in ((1, "1-slot"), (2, "2-slot + RERUN")):
            tot, drains, wl, mix = run_workload(jobs, S, n_tile)
            res[cfg] = sum(tot.values())
            rows.append(dict(workload=name, pe_config=cfg, unit=unit, load_weights=tot["load_w"],
                             load_activations=tot["load_a"], compute=tot["compute"], scale_drain=tot["drain"],
                             total_cycles=sum(tot.values()), weight_tile_loads=wl, drains=drains,
                             schedule_mix=" ".join(f"{k}x{v}" for k, v in sorted(mix.items())),
                             compute_util_pct=100 * tot["compute"] / sum(tot.values())))
        rows[-1]["speedup_x"] = res["1-slot"] / res["2-slot + RERUN"]
        rows[-2]["speedup_x"] = 1.0
    for S, cfg in ((1, "1-slot"), (2, "2-slot + RERUN")):
        b, c = ozaki_workload(S)
        cyc, drains, wl = c[b]
        rows.append(dict(workload="Ozaki 64x64 INT8xINT8", pe_config=cfg, unit="per GEMM", load_weights=cyc["load_w"],
                         load_activations=cyc["load_a"], compute=cyc["compute"], scale_drain=cyc["drain"],
                         total_cycles=sum(cyc.values()), weight_tile_loads=wl, drains=drains, schedule_mix=b,
                         compute_util_pct=100 * cyc["compute"] / sum(cyc.values())))
        if S == 2:
            rerun = c["W_hi/W_lo+RERUN"]
            rows.append(dict(workload="Ozaki 64x64 INT8xINT8", pe_config="2-slot, forced W_hi/W_lo+RERUN",
                             unit="per GEMM", load_weights=rerun[0]["load_w"], load_activations=rerun[0]["load_a"],
                             compute=rerun[0]["compute"], scale_drain=rerun[0]["drain"],
                             total_cycles=sum(rerun[0].values()), weight_tile_loads=rerun[2], drains=rerun[1],
                             schedule_mix="W_hi/W_lo+RERUN",
                             compute_util_pct=100 * rerun[0]["compute"] / sum(rerun[0].values())))
    base = {}
    for r in rows:
        if r["pe_config"] == "1-slot":
            base[r["workload"]] = r["total_cycles"]
        r["speedup_x"] = base[r["workload"]] / r["total_cycles"]
        log(f"  {r['workload']:34s} {r['pe_config']:30s} {r['total_cycles']:9d} cyc  {r['speedup_x']:.3f}x  "
            f"[{r['schedule_mix']}]")
    return rows


# ==========================================================================
# Ablation 4: disaggregated system overhead (tt-mux + RP2040)
# ==========================================================================
HOST = dict(
    # --- RP2040 host model (assumptions, not measurements) ---
    rp2040_mhz=125.0,          # RP2040 core clock (SDK default); bus is PIO-driven at the tile clock
    cyc_int=2,                 # simple integer op incl. load/store (pack, add, compare, shift)
    cyc_mac=3,                 # Q16 fixed-point multiply-accumulate (single-cycle multiplier + ld/st)
    cyc_div=12,                # SIO hardware divider (8 cycles) + overhead
    cyc_exp=20,                # exp() via LUT + linear interpolation
    cyc_rsqrt=60,              # 1/sqrt via LUT + one Newton step
    flash_mb_s=20.0,           # effective XIP QSPI streaming bandwidth for weights
    tmux_us=1000.0,            # tt-mux project switch (MicroPython SDK class); sensitivity below
    tmux_us_fast=20.0,         # tt-mux switch with a C/PIO driver (sensitivity)
    llm_ctx=64,                # decode position for B=1 (attention over 64 cached tokens)
)


class Ledger:
    """Accumulates tile cycles (silicon vs bus) and host work for one workload run."""

    def __init__(self):
        self.silicon = 0       # tile cycles spent computing (bus idle)
        self.bus = 0           # tile cycles spent on uio[7:0] transfers and strobes
        self.switches = 0
        self.host_cyc = 0      # RP2040 core cycles
        self.flash_bytes = 0
        self.detail = Counter()

    def tile1(self, rows, K, passes2=1):
        nb_full, rem = divmod(K, g.K_BLOCK)
        c = rows * (nb_full * g.t1_block_cycles(g.K_BLOCK, passes2) + (g.t1_block_cycles(rem, passes2) if rem else 0))
        self.bus += c
        self.detail["tile1"] += c
        # host: INT8 staging (absmax + scale), nibble packing
        self.host(rows * K * (HOST["cyc_int"] + HOST["cyc_mac"] + HOST["cyc_int"]), "stage_pack")

    def tile2(self, cyc, drains):
        self.silicon += cyc["compute"]
        self.bus += cyc["load_w"] + cyc["load_a"] + cyc["drain"]
        self.detail["tile2"] += sum(cyc.values())
        # host: sign-extend, apply 2^(s_w+s_x) and accumulate each drained partial
        self.host(4 * drains * (2 * HOST["cyc_int"] + HOST["cyc_mac"]), "partials")

    def tile3(self, n_elem, per_elem, busy_per_elem=0):
        self.silicon += n_elem * busy_per_elem
        self.bus += n_elem * (per_elem - busy_per_elem)
        self.detail["tile3"] += n_elem * per_elem
        self.host(n_elem * 2 * HOST["cyc_int"], "tile3_fmt")

    def switch(self, n=1):
        self.switches += n

    def host(self, cyc, what):
        self.host_cyc += cyc
        self.detail["host_" + what] += cyc

    def times_ms(self, f_mhz, tmux_us):
        return dict(silicon_ms=self.silicon / (f_mhz * 1e3), bus_ms=self.bus / (f_mhz * 1e3),
                    tmux_ms=self.switches * tmux_us / 1e3,
                    rp2040_glue_ms=self.host_cyc / (HOST["rp2040_mhz"] * 1e3),
                    rp2040_flash_ms=self.flash_bytes / (HOST["flash_mb_s"] * 1e3))


def sys_cost_fn(f_mhz):
    """Schedule choice by end-to-end time: Tile 2 cycles + host time for partials."""
    r = HOST["rp2040_mhz"] / f_mhz
    return lambda cyc, dr, job=None: sum(cyc.values()) + 4 * dr * (2 * HOST["cyc_int"] + HOST["cyc_mac"]) / r


def sys_cnn(f_mhz):
    L = Ledger()
    cost = sys_cost_fn(f_mhz)
    # per image: [T1 quantise im2col rows] -> [T2 GEMM] -> [T3 fused ReLU+2x2 maxpool] per conv layer
    for job, P, Kin, n_pool_out in ((cnn_jobs()[0], 64, 9, 8 * 16), (cnn_jobs()[1], 16, 72, 16 * 4)):
        L.host(P * Kin * HOST["cyc_int"], "im2col")
        L.switch()
        L.tile1(P, Kin)
        L.switch()
        tot, dr, _, _ = run_workload([job], 2, 8, cost)
        L.tile2(tot, dr)
        L.host(job.M * P * 2 * HOST["cyc_int"], "bias_requant")
        L.switch()
        # max(0, a, b, c, d): clear + 5 x (write op_a, start) + read int8
        per = (g.T3_CYC_CLEAR + 5 * g.T3_CYC_PARTIAL + g.T3_CYC_READ8)
        L.tile3(n_pool_out, per)
    fc = cnn_jobs()[2]
    L.switch()
    L.tile1(1, 64)
    L.switch()
    tot, dr, _, _ = run_workload([fc], 2, 8, cost)
    L.tile2(tot, dr)
    L.switch()
    L.tile3(1, g.T3_CYC_CLEAR + 10 * g.T3_CYC_PARTIAL + g.T3_CYC_READ8)   # ARGMAX over 10 logits
    L.flash_bytes += (8 * 9 + 16 * 72 + 10 * 64) // 2 + 64
    return L, 1, "image"


def sys_llm(P, N, f_mhz):
    """One forward pass over N tokens (B=1 decode: N=1 at position ctx; B=8 prefill: N=8)."""
    L = Ledger()
    cost = sys_cost_fn(f_mhz)
    d, h, kv, Hn, hs = P["dim"], P["hidden"], P["kv_dim"], P["H"], P["hs"]
    jobs = {j.name: j for j in llm_jobs(P, N)}
    ctx = [HOST["llm_ctx"]] if N == 1 else list(range(1, N + 1))
    n_params = 0
    L.host(N * d * HOST["cyc_int"], "embed")
    L.flash_bytes += N * d                         # INT8 embedding rows
    for l in range(P["L"]):
        def gemm(*names):
            nonlocal n_params
            L.switch()
            for nm in names:
                j = jobs[f"L{l}.{nm}"]
                tot, dr, _, _ = run_workload([j], 2, None, cost)
                L.tile2(tot, dr)
                n_params += j.M * j.K
        L.host(N * (2 * d * HOST["cyc_mac"] + HOST["cyc_rsqrt"]), "rmsnorm")
        L.switch(); L.tile1(N, d); gemm("wq", "wk", "wv")
        L.host(N * (d + kv) * (2 * HOST["cyc_mac"] + HOST["cyc_int"]), "rope")
        for c in ctx:                                  # attention on the host (Q16 fixed point)
            L.host(Hn * c * (2 * hs * HOST["cyc_mac"] + HOST["cyc_exp"] + HOST["cyc_mac"]) + Hn * HOST["cyc_div"]
                   + 2 * kv * HOST["cyc_int"], "attention")
        L.switch(); L.tile1(N, d); gemm("wo")
        L.host(N * d * HOST["cyc_int"], "residual")
        L.host(N * (2 * d * HOST["cyc_mac"] + HOST["cyc_rsqrt"]), "rmsnorm")
        L.switch(); L.tile1(N, d); gemm("w1", "w3")
        L.switch(); L.tile3(N * h, g.T3_CYC_SILU, g.T3_BUSY[g.SFU_SILU]); L.tile3(N * h, g.T3_CYC_EW_MUL, g.T3_BUSY[g.SFU_EW_MUL])
        L.switch(); L.tile1(N, h); gemm("w2")
        L.host(N * d * HOST["cyc_int"], "residual")
    L.host(N * (2 * d * HOST["cyc_mac"] + HOST["cyc_rsqrt"]), "rmsnorm")
    L.switch(); L.tile1(N, d)
    L.switch()
    tot, dr, _, _ = run_workload([jobs["cls"]], 2, None, cost)
    L.tile2(tot, dr)
    n_params += P["vocab"] * d
    L.host(N * P["vocab"] * HOST["cyc_int"], "sampling")
    L.flash_bytes += n_params // 2 + n_params // g.K_BLOCK        # E2M1 nibbles + E8M0 per 32
    return L, N, "token"


def sys_ozaki(f_mhz, recomb="tile3"):
    L = Ledger()
    M = K = N = 64
    L.switch()
    L.tile1_c = 2 * 2 * (M * K + K * N)            # 2 limbs x 2 operands x 2 cycles/elem
    L.bus += L.tile1_c
    L.detail["tile1"] += L.tile1_c
    L.host(2 * 2 * M * K * HOST["cyc_int"], "pack")
    L.switch()
    tile3_cost = lambda dr: M * N * (g.T3_CYC_CLEAR + dr / (16 * N) * g.T3_CYC_PARTIAL + g.T3_CYC_READ24)
    r = HOST["rp2040_mhz"] / f_mhz
    if recomb == "tile3":
        b, c = ozaki_workload(2, lambda cyc, dr: sum(cyc.values()) + tile3_cost(dr))
    else:
        b, c = ozaki_workload(2, lambda cyc, dr: sum(cyc.values()) + 4 * dr * 3 * HOST["cyc_int"] / r)
    cyc, dr, _ = c[b]
    L.silicon += cyc["compute"]
    L.bus += cyc["load_w"] + cyc["load_a"] + cyc["drain"]
    L.detail["tile2"] += sum(cyc.values())
    if recomb == "tile3":
        L.host(4 * dr * HOST["cyc_int"], "partials")
        L.switch()
        t3 = tile3_cost(dr)
        L.bus += t3
        L.detail["tile3"] += t3
    else:
        L.host(4 * dr * 3 * HOST["cyc_int"], "partials_shift_add")
    return L, 1, "GEMM", b


def ablation4(P):
    rows = []
    log("Ablation 4: disaggregated system breakdown")
    for f in (g.F_OP_MHZ, g.F_TYP_MHZ):
        runs = [("CNN 8x8 digits", *sys_cnn(f), ""), ("stories260K B=1 decode", *sys_llm(P, 1, f), ""),
                ("stories260K B=8 prefill", *sys_llm(P, 8, f), "")]
        oz, n, unit, sch = sys_ozaki(f)
        runs.append(("Ozaki 64x64 INT8 GEMM", oz, n, unit, sch))
        ozh, n, unit, schh = sys_ozaki(f, "host")
        runs.append(("Ozaki 64x64 INT8 GEMM (host recombination)", ozh, n, unit, schh))
        for tmux, tlabel in ((HOST["tmux_us"], "default"), (HOST["tmux_us_fast"], "fast-driver")):
            for name, L, n_units, unit, sch in runs:
                t = L.times_ms(f, tmux)
                total = sum(t.values())
                row = dict(workload=name, f_mhz=f, tmux_us=tmux, tmux_case=tlabel, unit=unit, units_per_run=n_units,
                           **t, rp2040_total_ms=t["rp2040_glue_ms"] + t["rp2040_flash_ms"], total_ms=total,
                           ms_per_unit=total / n_units, n_switches=L.switches,
                           silicon_pct=100 * t["silicon_ms"] / total, bus_pct=100 * t["bus_ms"] / total,
                           tmux_pct=100 * t["tmux_ms"] / total,
                           rp2040_pct=100 * (t["rp2040_glue_ms"] + t["rp2040_flash_ms"]) / total,
                           tile1_cycles=L.detail["tile1"], tile2_cycles=L.detail["tile2"],
                           tile3_cycles=L.detail["tile3"], host_cycles=L.host_cyc, flash_bytes=L.flash_bytes,
                           ozaki_schedule=sch)
                if unit == "token":
                    row["tok_per_s"] = 1e3 / row["ms_per_unit"]
                rows.append(row)
                if tlabel == "default":
                    log(f"  {f:5.1f} MHz {name:44s} {row['ms_per_unit']:9.3f} ms/{unit}  silicon {row['silicon_pct']:5.2f}%"
                        f"  bus {row['bus_pct']:5.1f}%  tt-mux {row['tmux_pct']:5.1f}%  RP2040 {row['rp2040_pct']:5.1f}%")
    return rows


# ==========================================================================
# Optional LaTeX tables, written only to the folder named by $MT_TEX_DIR
# ==========================================================================
def _f(v, nd=2):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    if math.isinf(v):
        return "$\\infty$"
    return f"{v:.{nd}f}"


def latex_tables(a1s, a1f, a2, a3, a4, seeds_agg):
    F = {(r["workload"], r["mode"], r["tensor"]): r for r in a1f}
    A = {(r["workload"], r["mode"]): r for r in seeds_agg}
    n_seeds = seeds_agg[0]["n_seeds"]

    def ms(r, m, nd):
        mu, sd = r.get(f"{m}_mean"), r.get(f"{m}_std")
        if mu is None or not np.isfinite(mu):
            return "$\\infty$"
        return f"{mu:.{nd}f}$\\pm${sd:.{nd}f}"

    L = []
    L.append("% Auto-generated by run_ablations.py. Do not edit by hand.")
    L.append("% Requires \\usepackage{booktabs,multirow}.")
    L.append("\\begin{table}[t]\n\\centering\n\\caption{Quantization ablation ($K{=}32$, Tile~1 bit-exact), "
             f"mean $\\pm$ sample SD over {n_seeds} seeds. "
             "Top-1 in \\%; QSNR is the mean layer-output QSNR vs.\\ FP32 in dB; Cos.\\ is the logit cosine similarity.}\n"
             "\\label{tab:quant}\n\\footnotesize\n"
             "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n"
             " & \\multicolumn{2}{c}{8$\\times$8 CNN} & \\multicolumn{2}{c}{stories260K} \\\\\n"
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
             "Mode & Top-1 & QSNR & Cos. & PPL \\\\\n\\midrule")
    for m in PRIMARY_MODES + ["if4", "int8"]:
        c, l = A[("CNN-digits", m)], A[("stories260K", m)]
        lab = {"fp32": "FP32", "mxfp4": "MXFP4 (OCP)", "mxfp4_midmax": "MXFP4 + Midmax", "int4": "INT4",
               "if4_midmax": "IF4 + Midmax", "if4": "IF4 (no Midmax)", "int8": "\\textit{INT8 staging}"}[m]
        if m == "int8":
            L.append("\\midrule")
        L.append(f"{lab} & {ms(c, 'top1_acc_pct', 1)} & {ms(c, 'mean_qsnr_out_db', 1)} & "
                 f"{ms(l, 'logit_cosine', 3)} & {ms(l, 'ppl', 2)} \\\\")
    fi = lambda w, t: F[(w, "if4_midmax", t)]
    L.append("\\midrule\n\\multicolumn{5}{@{}p{0.97\\columnwidth}}{Seeds " + f"{SEED}--{SEED + n_seeds - 1}" +
             " vary the CNN split, initialization and batch order and the sampled LLM text. "
             f"IF4+Midmax blocks choosing INT4 (act.\\,/\\,wgt., seed {SEED}): "
             f"CNN {_f(fi('CNN-digits', 'activations')['int4_pct'], 1)}\\,/\\,{_f(fi('CNN-digits', 'weights')['int4_pct'], 1)}\\%, "
             f"LLM {_f(fi('stories260K', 'activations')['int4_pct'], 1)}\\,/\\,{_f(fi('stories260K', 'weights')['int4_pct'], 1)}\\%}} \\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    v = [r for r in a2 if r["section"] == "verification"][0]
    oc = {(r["pe_config"], r["schedule"]): r for r in a2 if r["section"] == "cycles"}
    A3 = {(r["workload"], r["pe_config"]): r for r in a3}
    A4 = {(r["workload"], r["f_mhz"], r["tmux_case"]): r for r in a4}
    L.append("\\begin{table}[t]\n\\centering\n\\caption{Tile~2 cycles (1-slot vs.\\ 2-slot dual-bank PE, best "
             "legal schedule per GEMM) and modelled end-to-end latency at 18\\,MHz with a "
             f"{HOST['tmux_us']:.0f}\\,$\\mu$s tt-mux switch. "
             f"Ozaki: {v['n_gemms']} INT8 GEMMs ({v['n_corner_cases']} corner cases), max $|$err$|$ = {v['max_abs_err']}.}}\n"
             "\\label{tab:cycles}\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n"
             "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
             "Workload & 1-slot & 2-slot & Speedup & End-to-end \\\\\n\\midrule")
    for wl, sysk, unit in (("stories260K B=1 decode", "stories260K B=1 decode", "ms/tok"),
                           ("stories260K B=8 prefill", "stories260K B=8 prefill", "ms/tok"),
                           ("CNN 3x3 im2col", "CNN 8x8 digits", "ms/img"),
                           ("Ozaki 64x64 INT8xINT8", "Ozaki 64x64 INT8 GEMM", "ms")):
        a, b = A3[(wl, "1-slot")], A3[(wl, "2-slot + RERUN")]
        s = A4[(sysk, g.F_OP_MHZ, "default")]
        short = wl.replace("stories260K ", "LLM ").replace("3x3", "3$\\times$3").replace("INT8xINT8", "Ozaki").replace("Ozaki 64x64 Ozaki", "Ozaki 64$\\times$64")
        L.append(f"{short} & {a['total_cycles']:,} & {b['total_cycles']:,} & {b['speedup_x']:.2f}$\\times$ & "
                 f"{s['ms_per_unit']:.1f} {unit} \\\\")
    nv = oc[("1-slot", "Ozaki naive 4-pass (OS)")]
    ws = oc[("2-slot", "Ozaki dual-bank 2-chunk slab (WS)")]
    rr = oc[("2-slot", "Ozaki dual-bank W_hi/W_lo + RERUN_ACT_BUF")]
    L.append("\\midrule\n\\multicolumn{5}{@{}p{0.97\\columnwidth}}{Ozaki Tile~2 cost vs.\\ single-pass INT4 on the same PE: "
             f"1-slot naive {nv['tile2_vs_int4_same_config']:.2f}$\\times$, 2-slot slab {ws['tile2_vs_int4_same_config']:.2f}$\\times$, "
             f"W$_{{hi}}$/W$_{{lo}}$+RERUN {rr['tile2_vs_int4_same_config']:.2f}$\\times$}} \\\\")
    fr = A3[("Ozaki 64x64 INT8xINT8", "2-slot, forced W_hi/W_lo+RERUN")]
    oh = A4[("Ozaki 64x64 INT8 GEMM (host recombination)", g.F_OP_MHZ, "default")]
    L.append(f"\\multicolumn{{5}}{{@{{}}p{{0.97\\columnwidth}}}}{{Ozaki on the 2-slot PE with the W$_{{hi}}$/W$_{{lo}}$+RERUN schedule: "
             f"{fr['speedup_x']:.2f}$\\times$. Ozaki end-to-end with recombination on the RP2040 instead of Tile~3: "
             f"{oh['ms_per_unit']:.1f} ms}} \\\\")
    d1 =A4[("stories260K B=1 decode", g.F_OP_MHZ, "default")]
    L.append(f"\\multicolumn{{5}}{{@{{}}p{{0.97\\columnwidth}}}}{{LLM B=1 time split: silicon {d1['silicon_pct']:.1f}\\%, bus "
             f"{d1['bus_pct']:.1f}\\%, tt-mux {d1['tmux_pct']:.1f}\\%, RP2040 {d1['rp2040_pct']:.1f}\\%}} \\\\")
    df = A4[("stories260K B=1 decode", g.F_OP_MHZ, "fast-driver")]
    L.append(f"\\multicolumn{{5}}{{@{{}}p{{0.97\\columnwidth}}}}{{LLM B=1 with a {HOST['tmux_us_fast']:.0f}\\,$\\mu$s tt-mux switch: "
             f"{df['ms_per_unit']:.1f} ms/tok ({df['tok_per_s']:.1f} tok/s)}} \\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    return "\n".join(L)


# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-ozaki", type=int, default=1000)
    args = ap.parse_args()
    np.random.seed(SEED)
    RES.mkdir(exist_ok=True)
    t0 = time.time()

    log("Golden model self-check against the per-repo cocotb golden models")
    sc = g.self_check(ROOT.parent)
    for k, v in sc.items():
        log(f"  {k}: {v}")
    rtl_csv = RES / "rtl_check.csv"
    if rtl_csv.exists():
        with open(rtl_csv) as f:
            rr = list(csv.DictReader(f))
        log(f"  RTL replay (rtl_check/run_rtl_check.py): {sum(r['result'] == 'PASS' for r in rr)}/{len(rr)} traces PASS")
    else:
        log("  RTL replay not run yet: python rtl_check/run_rtl_check.py")

    path = get_stories260k()
    P = load_llama2c(path) if path else synthetic_llm()

    a1_rows, a1_sum, a1_fmt, cnn_p, (Xte, _) = ablation1(P)
    n_chk = verify_cnn_through_tile2(cnn_p, Xte)
    log(f"  CNN GEMMs through transaction-level Tile 2 == dequantised float path: {n_chk} GEMMs bit-exact")
    write_csv(RES / "ablation1_quant.csv", a1_rows)
    write_csv(RES / "ablation1_summary.csv", a1_sum)
    write_csv(RES / "ablation1_blockfmt.csv", a1_fmt)
    import seed_sweep                                   # imports this file as a module; SEED here is untouched
    _, seeds_agg, _ = seed_sweep.sweep(P, list(range(SEED, SEED + 5)))

    a2 = ablation2(args.n_ozaki)
    write_csv(RES / "ablation2_ozaki.csv", a2)
    a3 = ablation3(P)
    write_csv(RES / "ablation3_dualbank.csv", a3)
    a4 = ablation4(P)
    write_csv(RES / "ablation4_system.csv", a4)
    (RES / "ablation4_assumptions.json").write_text(json.dumps(HOST, indent=2))

    tex_dir = Path(os.environ["MT_TEX_DIR"]) if os.environ.get("MT_TEX_DIR") else None
    if tex_dir is not None and tex_dir.is_dir():
        tex = latex_tables(a1_sum, a1_fmt, a2, a3, a4, seeds_agg)
        tables = ["\\begin{table}" + t for t in tex.split("\\begin{table}")[1:]]
        (tex_dir / "table_quant.tex").write_text(tables[0])
        (tex_dir / "table_cycles.tex").write_text(tables[1])
    meta = dict(seed=SEED, llm_source=P["source"], self_check=sc, runtime_s=round(time.time() - t0, 1),
                numpy=np.__version__)
    (RES / "run_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
