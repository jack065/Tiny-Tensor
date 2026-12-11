"""Bit-exact golden model of the 3-tile GF180MCU Mini-GPU (Tiny Tapeout).

Every function in this file is a re-implementation of the RTL in ``rtl/*.v``
(vendored from the three Tiny Tapeout repositories). It is checked three ways:

* against the per-repo cocotb golden models (``test/golden.py``), exhaustively
  where the input space allows it (``self_check()``);
* against the RTL itself, by replaying per-cycle stimulus traces produced by the
  transaction-level simulators below through Icarus Verilog
  (``rtl_check/run_rtl_check.py``), which checks both the outputs and that the
  cycle counts used in the ablations can actually be achieved;
* the vectorised fast paths are checked against the transaction-level
  simulators in ``run_ablations.py`` before any numbers are produced.

Tile 1  tt_um_mxfp4_quant        two-pass INT8 -> {E2M1, INT4} block quantizer
Tile 2  tt_um_mxfp4_tensor_core  4x4 multi-format tensor core, dual-bank weights
Tile 3  tt_um_vector_sfu         8-opcode vector SFU incl. 24-bit OZAKI_ACC
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Clock / bus parameters
# --------------------------------------------------------------------------
F_OP_MHZ = 18.0          # RP2040-generated operating clock (worst-case safe)
F_TYP_MHZ = 34.7         # typical-corner system f_max (slowest tile)
F_SS_MHZ = 18.9          # worst-case slow-corner system f_max (slowest tile)

# Bus primitive costs in tile clock cycles. All transfers on uio[7:0] are
# edge-detected on a strobe pin, so one byte needs a low and a high cycle.
CYC_WR = 2               # one byte host -> tile (strobe low, strobe high)
CYC_RD = 2               # one byte tile -> host (strobe low + sample, strobe high)
CYC_TURN = 1             # bus turnaround after a read burst (uio_oe released)

K_BLOCK = 32             # MX block size


def wrap16(v):
    return ((np.asarray(v, dtype=np.int64) + 0x8000) & 0xFFFF) - 0x8000


def _wrap16_int(v: int) -> int:
    return ((v + 0x8000) & 0xFFFF) - 0x8000


# ==========================================================================
# Tile 1: tt_um_mxfp4_quant
# ==========================================================================
def t1_int8_mag(x: int) -> tuple[int, int]:
    """RTL: in_sign / in_mag (``-128`` clamps to magnitude 127)."""
    u = x & 0xFF
    sign = u >> 7
    if u == 0x80:
        return sign, 127
    if sign:
        return sign, (-(u & 0x7F)) & 0x7F
    return sign, u & 0x7F


def t1_calc_shift(absmax: int, cfg_midmax: int) -> int:
    """RTL: priority encoder (lead_idx, hi2) -> base_shift + midmax_bump."""
    lead_idx, hi2 = 0, 0
    for b in range(6, 0, -1):
        if (absmax >> b) & 1:
            lead_idx = b
            hi2 = (absmax >> (b - 2)) & 0x3 if b >= 2 else 0
            break
    base = lead_idx - 2 if lead_idx >= 2 else 0
    bump = 1 if (cfg_midmax and lead_idx >= 2 and hi2 == 0x3) else 0
    return base + bump


def t1_elem(x: int, shift: int) -> dict:
    """RTL combinational quantizer for one INT8 element under a latched shift."""
    sign, mag = t1_int8_mag(x)
    scaled = ((mag << 2) >> shift) & 0x1FF
    sticky = {3: mag & 0x1, 4: int((mag & 0x3) != 0), 5: int((mag & 0x7) != 0)}.get(shift, 0)

    e2m1_sat = int(scaled > 24 or (scaled == 24 and sticky))
    if scaled == 0 or (scaled == 1 and not sticky):
        e_mag, deq_e = 0, 0
    elif (scaled == 1 and sticky) or scaled == 2:
        e_mag, deq_e = 1, 2
    elif 3 <= scaled <= 4 or (scaled == 5 and not sticky):
        e_mag, deq_e = 2, 4
    elif (scaled == 5 and sticky) or scaled == 6:
        e_mag, deq_e = 3, 6
    elif 7 <= scaled <= 9 or (scaled == 10 and not sticky):
        e_mag, deq_e = 4, 8
    elif (scaled == 10 and sticky) or 11 <= scaled <= 13:
        e_mag, deq_e = 5, 12
    elif 14 <= scaled <= 19 or (scaled == 20 and not sticky):
        e_mag, deq_e = 6, 16
    else:
        e_mag, deq_e = 7, 24
    e2m1_nib = (sign << 3) | e_mag

    frac = scaled & 0x3
    up = int(frac > 2 or (frac == 2 and (sticky or ((scaled >> 2) & 1))))
    rnd = (scaled >> 2) + up
    int4_sat = int(rnd > 7)
    i_mag = 7 if int4_sat else rnd
    int4_nib = 0 if i_mag == 0 else (((-i_mag) & 0xF) if sign else i_mag)
    deq_i = i_mag << 2

    x_fp = 31 if scaled > 31 else scaled
    return dict(
        e2m1_nib=e2m1_nib, int4_nib=int4_nib, e2m1_sat=e2m1_sat, int4_sat=int4_sat,
        err_e2=abs(x_fp - deq_e), err_i4=abs(x_fp - deq_i),
        # signed dequantised values in INT8 units = (quarter units / 4) * 2^shift
        val_e2=(-1 if sign else 1) * deq_e * (1 << shift) / 4.0,
        val_i4=(-1 if sign else 1) * i_mag * (1 << shift),
    )


def _build_t1_lut():
    keys = ("e2m1_nib", "int4_nib", "e2m1_sat", "int4_sat", "err_e2", "err_i4", "val_e2", "val_i4")
    lut = {k: np.zeros((256, 6), dtype=np.float64 if k.startswith("val") else np.int64) for k in keys}
    for u in range(256):
        x = u - 256 if u >= 128 else u
        for s in range(6):
            r = t1_elem(x, s)
            for k in keys:
                lut[k][u, s] = r[k]
    shift_lut = np.zeros((2, 128), dtype=np.int64)
    for m in (0, 1):
        for a in range(128):
            shift_lut[m, a] = t1_calc_shift(a, m)
    mag_lut = np.array([t1_int8_mag(u - 256 if u >= 128 else u)[1] for u in range(256)], dtype=np.int64)
    return lut, shift_lut, mag_lut


T1_LUT, T1_SHIFT_LUT, T1_MAG_LUT = _build_t1_lut()


def t1_quantize(x_int8: np.ndarray, fmt: str, midmax: int, k_block: int = K_BLOCK) -> dict:
    """Vectorised Tile 1 over the last axis, in blocks of ``k_block``.

    ``fmt`` is ``'e2m1'`` (cfg_fmt=0), ``'int4'`` (cfg_fmt=1) or ``'if4'``
    (per-block format chosen by the hardware ``best_fmt`` flag). Elements past
    the end of a ragged last block are padded with zeros, which is exactly
    equivalent to not streaming them (zero adds nothing to absmax, L1 error or
    sat_count). Returns dequantised values in INT8 units and block metadata.
    """
    x = np.asarray(x_int8, dtype=np.int64)
    lead = x.shape[:-1]
    K = x.shape[-1]
    nb = -(-K // k_block)
    pad = nb * k_block - K
    xp = np.concatenate([x, np.zeros(lead + (pad,), dtype=np.int64)], axis=-1) if pad else x
    xb = xp.reshape(lead + (nb, k_block))
    u = xb & 0xFF
    absmax = T1_MAG_LUT[u].max(axis=-1)
    shift = T1_SHIFT_LUT[midmax][absmax]
    sh = np.broadcast_to(shift[..., None], xb.shape)
    err_e2 = np.minimum(T1_LUT["err_e2"][u, sh].sum(-1), 0xFFF)
    err_i4 = np.minimum(T1_LUT["err_i4"][u, sh].sum(-1), 0xFFF)
    best_int4 = err_i4 < err_e2                     # RTL best_fmt
    if fmt == "e2m1":
        use_i4 = np.zeros_like(best_int4)
    elif fmt == "int4":
        use_i4 = np.ones_like(best_int4)
    elif fmt == "if4":
        use_i4 = best_int4
    else:
        raise ValueError(fmt)
    ui4 = np.broadcast_to(use_i4[..., None], xb.shape)
    val = np.where(ui4, T1_LUT["val_i4"][u, sh], T1_LUT["val_e2"][u, sh])
    nib = np.where(ui4, T1_LUT["int4_nib"][u, sh], T1_LUT["e2m1_nib"][u, sh])
    sat = np.where(ui4, T1_LUT["int4_sat"][u, sh], T1_LUT["e2m1_sat"][u, sh]).sum(-1)
    val = val.reshape(lead + (nb * k_block,))[..., :K]
    nib = nib.reshape(lead + (nb * k_block,))[..., :K]
    return dict(val=val, nib=nib, shift=shift, e8m0=127 + shift, absmax=absmax,
                best_int4=best_int4, use_int4=use_i4, sat_count=np.minimum(sat, 255),
                err_e2=err_e2, err_i4=err_i4)


def t1_ozaki_slice(x_int8):
    """cfg_ozaki=1: cfg_fmt=0 -> x[7:4] (signed INT4 hi limb), cfg_fmt=1 -> x[3:0]."""
    u = np.asarray(x_int8, dtype=np.int64) & 0xFF
    hi_nib = (u >> 4) & 0xF
    lo_nib = u & 0xF
    return hi_nib, lo_nib


# ==========================================================================
# Tile 2: tt_um_mxfp4_tensor_core
# ==========================================================================
FMT_E2M1, FMT_INT4, FMT_UINT4, FMT_I4U4, FMT_U4I4 = 0, 1, 2, 3, 4
E2M1_2X = [0, 1, 2, 3, 4, 6, 8, 12]


def t2_kinds(fmt: int) -> tuple[int, int]:
    wk = 0 if fmt == 0 else (1 if fmt in (1, 3) else 2)
    ak = 0 if fmt == 0 else (1 if fmt in (1, 4) else 2)
    return wk, ak


def t2_dec(nib: int, kind: int) -> int:
    nib &= 0xF
    if kind == 0:
        m = E2M1_2X[nib & 7]
        return -m if nib & 8 else m
    if kind == 1:
        return nib - 16 if nib & 8 else nib
    return nib


T2_DEC = np.array([[t2_dec(n, k) for n in range(16)] for k in range(3)], dtype=np.int64)

# ui_in bit positions of tile 2
_T2_STROBE, _T2_DIR, _T2_COMMIT, _T2_SCALE_EN = 1 << 6, 1 << 5, 1 << 7, 1 << 4
T2_CMD_PING, T2_CMD_LOAD_W, T2_CMD_LOAD_ACT, T2_CMD_CLEAR, T2_CMD_RERUN, T2_CMD_SCALE = 0x00, 0x40, 0x80, 0xC0, 0xC1, 0xC2


class Tile2:
    """Transaction-level, cycle-counting model of the tensor core.

    Each host transaction is a method. In ``functional`` mode the architectural
    state (both weight banks, the 16-byte activation buffer, the four 16-bit
    wrapping accumulators) is updated exactly like the RTL; with ``trace=True``
    a per-cycle stimulus list with expected outputs is recorded for replay on
    the RTL. Cycles are booked into four categories.

    ``bank`` arguments name the bank that *compute* reads (0 -> w0, 1 -> w1).
    The RTL writes the bank opposite to ``bank_sel`` during LOAD_WEIGHTS, so
    filling compute bank b uses bank_sel = 1 - b.
    """

    CATS = ("load_w", "load_a", "compute", "drain")

    def __init__(self, functional: bool = True, trace: bool = False):
        self.functional = functional
        self.trace = [] if trace else None
        self.w = [[0] * 16, [0] * 16]
        self.act = [0] * 16
        self.act_vecs = 0
        self.acc = [0, 0, 0, 0]
        self.scale_shift = 0
        self.cyc = dict.fromkeys(self.CATS, 0)
        self.n_drains = 0
        self.n_weight_loads = 0

    # ---- primitives ---------------------------------------------------
    @staticmethod
    def _ui(fmt=0, bank=0, scale_en=0):
        return (fmt & 7) | ((bank & 1) << 3) | ((scale_en & 1) << 4)

    def _set(self, ui, uio, n):
        if self.trace is not None:
            self.trace.append(("set", ui, uio, n))

    def _chk(self, port, mask, val):
        if self.trace is not None:
            self.trace.append(("chk", port, mask, val))

    def _wr(self, byte, ui, cat):
        self._set(ui, byte & 0xFF, 1)
        self._set(ui | _T2_STROBE, byte & 0xFF, 1)
        self.cyc[cat] += CYC_WR

    def _wait(self, ui, n, cat):
        self._set(ui, 0, n)
        self.cyc[cat] += n

    # ---- transactions -------------------------------------------------
    def load_weights(self, bank: int, nibs, fmt: int = 0):
        ui = self._ui(fmt, 1 - bank)
        self._wr(T2_CMD_LOAD_W, ui, "load_w")
        for j in range(8):
            byte = ((nibs[2 * j] & 0xF) | ((nibs[2 * j + 1] & 0xF) << 4)) if self.functional else 0
            self._wr(byte, ui, "load_w")
        if self.functional:
            self.w[bank] = [int(v) & 0xF for v in nibs]
        self.n_weight_loads += 1

    def _compute(self, bank, fmt):
        wk, ak = t2_kinds(fmt)
        w = self.w[bank]
        for v in range(self.act_vecs + 1):
            for c in range(4):
                byte = self.act[2 * v + (c >> 1)]
                a = t2_dec((byte >> 4) if (c & 1) else byte, ak)
                for r in range(4):
                    self.acc[r] = _wrap16_int(self.acc[r] + t2_dec(w[r * 4 + c], wk) * a)

    def load_act_run(self, vecs, bank: int, fmt: int):
        n = len(vecs)
        assert 1 <= n <= 8
        ui = self._ui(fmt, bank)
        self._wr(T2_CMD_LOAD_ACT | (n - 1), ui, "load_a")
        packed = []
        for v in vecs:
            packed += [(v[0] & 0xF) | ((v[1] & 0xF) << 4), (v[2] & 0xF) | ((v[3] & 0xF) << 4)]
        for b in packed:
            self._wr(b, ui, "load_a")
        self._wait(ui, 4 * n, "compute")
        if self.functional:
            self.act[: 2 * n] = packed
            self.act_vecs = n - 1
            self._compute(bank, fmt)

    def rerun(self, bank: int, fmt: int):
        ui = self._ui(fmt, bank)
        self._wr(T2_CMD_RERUN, ui, "load_a")
        self._wait(ui, 4 * (self.act_vecs + 1), "compute")
        if self.functional:
            self._compute(bank, fmt)

    def clear(self):
        self._wr(T2_CMD_CLEAR, self._ui(), "drain")
        if self.functional:
            self.acc = [0, 0, 0, 0]

    def read_raw(self):
        """Non-destructive 8-byte readback of the raw accumulators from IDLE."""
        ui = self._ui() | _T2_DIR
        raw = []
        if self.functional:
            for r in range(4):
                u = self.acc[r] & 0xFFFF
                raw += [u & 0xFF, u >> 8]
        for i in range(8):
            self._set(ui, 0, 1)
            if self.functional:
                self._chk("uio_out", 0xFF, raw[i])
            self._set(ui | _T2_STROBE, 0, 1)
        self._set(self._ui(), 0, CYC_TURN)
        self.cyc["drain"] += 8 * CYC_RD + CYC_TURN
        self.n_drains += 1
        return list(self.acc) if self.functional else None

    def set_scale(self, shift: int):
        self._wr(T2_CMD_SCALE, self._ui(), "drain")
        self._wr(shift & 0xF, self._ui(), "drain")
        self.scale_shift = ((shift & 0xF) ^ 8) - 8

    def scale_commit(self, scale_en: int = 1):
        """scale_commit pulse + 4-cycle barrel-shifter pass over the accumulators."""
        ui = self._ui(scale_en=scale_en)
        self._set(ui | _T2_COMMIT, 0, 1)
        self._set(ui, 0, 4)
        self.cyc["drain"] += 5
        if self.functional:
            out = []
            for a in self.acc:
                s = self.scale_shift
                if not scale_en or s == 0:
                    out.append(a)
                elif s < 0:
                    out.append(a >> (-s))
                else:
                    v = a << s
                    out.append(32767 if v > 32767 else (-32768 if v < -32768 else v))
            self.acc = out
            self._chk("uo_out", 0x08, 0x08)   # res_pkt_valid

    def total(self) -> int:
        return sum(self.cyc.values())


def t2_partial(w_nib, x_nib, fmt):
    """Vectorised 16-bit wrapped partial: sum_k dec(W[m,k]) * dec(X[k,n])."""
    wk, ak = t2_kinds(fmt)
    return wrap16(T2_DEC[wk][w_nib] @ T2_DEC[ak][x_nib])


# ==========================================================================
# Tile 3: tt_um_vector_sfu
# ==========================================================================
SFU_RELU, SFU_LRELU, SFU_SILU, SFU_MAXPOOL, SFU_AVGPOOL, SFU_EW_ADD, SFU_EW_MUL, SFU_OZAKI = range(8)
_T3_STROBE, _T3_DIR, _T3_START = 1 << 6, 1 << 5, 1 << 7
T3_BUSY = {SFU_SILU: 7, SFU_EW_MUL: 15}   # extra cycles after the start pulse


def _s16(v):
    v &= 0xFFFF
    return v - 0x10000 if v & 0x8000 else v


def _s24(v):
    v &= 0xFFFFFF
    return v - 0x1000000 if v & 0x800000 else v


def _clamp8(v):
    return (127, 1) if v > 127 else ((-128, 1) if v < -128 else (v, 0))


class Tile3:
    """Transaction-level, cycle-counting model of the vector SFU."""

    def __init__(self, functional: bool = True, trace: bool = False):
        self.functional = functional
        self.trace = [] if trace else None
        self.op_a = self.op_b = 0
        self.acc24 = 0
        self.pool_init = 0
        self.pool_cnt = 0
        self.argmax = 0
        self.y = 0
        self.sat = 0
        self.cycles = 0

    @staticmethod
    def _ui(op, shift_cfg=0):
        return (op & 7) | ((shift_cfg & 3) << 3)

    def _set(self, ui, uio, n):
        if self.trace is not None:
            self.trace.append(("set", ui, uio, n))
        self.cycles += n

    def _chk(self, port, mask, val):
        if self.trace is not None:
            self.trace.append(("chk", port, mask, val))

    def write(self, op, op_a, op_b=None, shift_cfg=0):
        ui = self._ui(op, shift_cfg)
        vals = [op_a & 0xFF, (op_a >> 8) & 0xFF]
        if op_b is not None:
            vals += [op_b & 0xFF, (op_b >> 8) & 0xFF]
        for b in vals:
            self._set(ui, b, 1)
            self._set(ui | _T3_STROBE, b, 1)
        if self.functional:
            self.op_a = _s16(op_a)
            if op_b is not None:
                self.op_b = _s16(op_b)

    def start(self, op, shift_cfg=0):
        ui = self._ui(op, shift_cfg)
        self._set(ui | _T3_START, 0, 1)
        self._set(ui, 0, 1 + T3_BUSY.get(op, 0))
        if self.functional:
            self._execute(op, shift_cfg)

    def _execute(self, op, sc):
        rsh = (4, 6, 8, 10)[sc]
        a, b = self.op_a, self.op_b
        if op == SFU_OZAKI:
            if sc == 3:
                self.acc24 = self.pool_init = self.pool_cnt = self.argmax = self.sat = 0
            else:
                s = self.acc24 + (a << (0, 4, 8)[sc])
                if s > 0x7FFFFF or s < -0x800000:
                    self.sat = 1
                self.acc24 = max(-0x800000, min(0x7FFFFF, s))
            return
        if op == SFU_SILU:
            sig = max(0, min(255, 128 + (a >> 3)))
            self.y, self.sat = _clamp8((a * sig) >> (8 + rsh))
            return
        if op == SFU_EW_MUL:
            self.y, self.sat = _clamp8((a * b) >> rsh)
            return
        if op == SFU_RELU:
            pre = max(a, 0)
        elif op == SFU_LRELU:
            pre = (a >> 3) if a < 0 else a
        elif op == SFU_MAXPOOL:
            cur = _s16(self.acc24)
            take = (not self.pool_init) or a > cur
            pre = a if take else cur
            if take:
                self.argmax = self.pool_cnt
            self.acc24 = (self.acc24 & ~0xFFFF & 0xFFFFFF) | (pre & 0xFFFF)
            self.acc24 = _s24(self.acc24)
            self.pool_init = 1
            self.pool_cnt = (self.pool_cnt + 1) & 0xF
        elif op == SFU_AVGPOOL:
            pre = _s24(self.acc24 + a)
            self.acc24 = pre
        elif op == SFU_EW_ADD:
            pre = a + b
        else:
            raise ValueError(op)
        self.y, self.sat = _clamp8(pre >> rsh)

    def read_int8(self, op, shift_cfg=0):
        ui = self._ui(op, shift_cfg)
        self._set(ui | _T3_DIR, 0, 1)
        if self.functional:
            self._chk("uio_out", 0xFF, self.y & 0xFF)
        self._set(ui, 0, CYC_TURN)
        return self.y

    def read_acc24(self):
        ui = self._ui(SFU_OZAKI)
        u = self.acc24 & 0xFFFFFF
        for i in range(3):
            self._set(ui | _T3_DIR, 0, 1)
            if self.functional:
                self._chk("uio_out", 0xFF, (u >> (8 * i)) & 0xFF)
            self._set(ui | _T3_DIR | _T3_STROBE, 0, 1)
        self._set(ui, 0, CYC_TURN)
        return self.acc24

    def check_argmax(self):
        self._chk("uo_out", 0x0F, self.argmax & 0xF)


# Per-element Tile 3 costs (cycles), derived from the transactions above.
T3_CYC_PARTIAL = 2 * CYC_WR + 2          # write op_a, start pulse
T3_CYC_CLEAR = 2                         # OZAKI_ACC with shift_cfg = 3
T3_CYC_READ24 = 3 * CYC_RD + CYC_TURN
T3_CYC_READ8 = 1 + CYC_TURN
T3_CYC_SILU = 2 * CYC_WR + 2 + T3_BUSY[SFU_SILU] + T3_CYC_READ8
T3_CYC_EW_MUL = 4 * CYC_WR + 2 + T3_BUSY[SFU_EW_MUL] + T3_CYC_READ8


def t3_ozaki_acc(partials, shift_cfgs):
    """Vectorised OZAKI_ACC: partials [P, ...] int16, applied in order with saturation."""
    acc = np.zeros(np.asarray(partials[0]).shape, dtype=np.int64)
    sat = np.zeros(acc.shape, dtype=bool)
    for p, sc in zip(partials, shift_cfgs):
        s = acc + (wrap16(p) << (0, 4, 8)[sc])
        sat |= (s > 0x7FFFFF) | (s < -0x800000)
        acc = np.clip(s, -0x800000, 0x7FFFFF)
    return acc, sat


# ==========================================================================
# Tile 1 transaction model (cycle cost + trace for RTL replay)
# ==========================================================================
_T1_STROBE, _T1_DIR, _T1_COMMIT = 1 << 6, 1 << 5, 1 << 7


class Tile1:
    def __init__(self, functional: bool = True, trace: bool = False):
        self.functional = functional
        self.trace = [] if trace else None
        self.cycles = 0

    @staticmethod
    def _ui(op, midmax=0, fmt=0, ozaki=0):
        return (op & 3) | (midmax << 2) | (fmt << 3) | (ozaki << 4)

    def _set(self, ui, uio, n):
        if self.trace is not None:
            self.trace.append(("set", ui, uio, n))
        self.cycles += n

    def _chk(self, port, mask, val):
        if self.trace is not None:
            self.trace.append(("chk", port, mask, val))

    def quantize_block(self, samples, midmax=0, fmt=0, read_meta=True):
        """CLEAR, PASS1, blk_commit, PASS2 (nibbles on uo_out[3:0]), E8M0 read."""
        self._set(self._ui(0), 0, 1)
        ui1 = self._ui(1, midmax)
        for x in samples:
            self._set(ui1, x & 0xFF, 1)
            self._set(ui1 | _T1_STROBE, x & 0xFF, 1)
        self._set(ui1 | _T1_COMMIT, 0, 1)
        self._set(ui1, 0, 1)
        q = t1_quantize(np.array([samples]), "int4" if fmt else "e2m1", midmax, k_block=len(samples))
        ui2 = self._ui(2, midmax, fmt)
        for i, x in enumerate(samples):
            self._set(ui2, x & 0xFF, 1)
            self._set(ui2 | _T1_STROBE, x & 0xFF, 1)
            self._chk("uo_out", 0x1F, 0x10 | int(q["nib"][0, i]))
        self._chk("uo_out", 0xE0, (0x80 | (0x40 if q["absmax"][0, 0] == 0 else 0)
                                   | (0x20 if q["best_int4"][0, 0] else 0)))
        if read_meta:
            ui3 = self._ui(3) | _T1_DIR
            self._set(ui3, 0, 1)
            self._chk("uio_out", 0xFF, int(q["e8m0"][0, 0]))
            self._set(self._ui(3), 0, CYC_TURN)
        return q

    def ozaki_slice(self, samples, limb):
        """cfg_ozaki=1 limb streaming: one PASS2 traversal per limb."""
        hi, lo = t1_ozaki_slice(np.array(samples))
        nibs = lo if limb else hi
        ui2 = self._ui(2, 0, limb, 1)
        for x, n in zip(samples, nibs):
            self._set(ui2, x & 0xFF, 1)
            self._set(ui2 | _T1_STROBE, x & 0xFF, 1)
            self._chk("uo_out", 0x1F, 0x10 | int(n))
        return nibs


def t1_block_cycles(n: int, passes2: int = 1, read_meta: bool = True) -> int:
    """Cycles for one Tile 1 block of n elements (1x PASS1, ``passes2`` x PASS2)."""
    return 1 + CYC_WR * n + 2 + passes2 * CYC_WR * n + ((1 + CYC_TURN) if read_meta else 0)


# ==========================================================================
# Self-check against the per-repo cocotb golden models
# ==========================================================================
def self_check(repo_root=None, seed: int = 42) -> dict:
    """Exhaustive / randomised equivalence to the three repos' test/golden.py."""
    import importlib.util
    from pathlib import Path

    root = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent

    out = {}

    def load(name, rel):
        p = root / rel
        if not p.exists():
            out[name + "_SKIPPED"] = f"{p} not found (clone the tile repos next to Mini-Tensor)"
            return None
        spec = importlib.util.spec_from_file_location(name, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    qg = load("qg", "tinytapeout_MXFP4_Quantizer/test/golden.py")
    if qg is not None:
        for x in range(-128, 128):
            for s in range(6):
                ref = qg.quantize_elem(x, s)
                me = t1_elem(x, s)
                assert ref == (me["e2m1_nib"], me["int4_nib"], me["e2m1_sat"], me["int4_sat"],
                               me["err_e2"], me["err_i4"]), (x, s)
        for a in range(128):
            for m in (0, 1):
                assert qg.calc_shift(a, m) == t1_calc_shift(a, m)
        rng = np.random.default_rng(seed)
        for _ in range(2000):
            n = int(rng.integers(1, 40))
            scale = int(rng.choice([1, 4, 16, 64, 128]))
            blk = [int(v) for v in np.clip(rng.normal(0, scale, n).round(), -128, 127)]
            for mm in (0, 1):
                for fmt in (0, 1):
                    e8, am, sc, bz, bf, nibs = qg.quantize_block(blk, mm, fmt)
                    q = t1_quantize(np.array([blk]), "int4" if fmt else "e2m1", mm, k_block=n)
                    assert e8 == q["e8m0"][0, 0] and am == q["absmax"][0, 0]
                    assert sc == q["sat_count"][0, 0] and bf == int(q["best_int4"][0, 0])
                    assert nibs == [int(v) for v in q["nib"][0]]
            for fmt in (0, 1):
                hi, lo = t1_ozaki_slice(np.array(blk))
                assert qg.quantize_block(blk, cfg_fmt=fmt, cfg_ozaki=1)[5] == [int(v) for v in (lo if fmt else hi)]
        out["tile1_vs_repo_golden"] = "exhaustive 256 inputs x 6 shifts and 128 absmax x 2 midmax; 2000 random blocks x {e2m1,int4} x {midmax 0,1} + Ozaki limbs: PASS"

    tg = load("tg", "tinytapeout_4x4_systolic_array/test/golden.py")
    if tg is not None:
        rng = np.random.default_rng(seed + 1)
        for _ in range(3000):
            fmt = int(rng.integers(0, 5))
            nv = int(rng.integers(1, 9))
            w = [int(v) for v in rng.integers(0, 16, 16)]
            acts = [[int(v) for v in rng.integers(0, 16, 4)] for _ in range(nv)]
            ref, _ = tg.gemm_4x4(w, acts, 0, fmt_mode=fmt, scale_en=0)
            t = Tile2()
            t.load_weights(0, w)
            t.load_act_run(acts, 0, fmt)
            assert t.read_raw() == ref
            wn = np.array(w).reshape(4, 4)
            xn = np.array(acts).T
            vec = t2_partial(wn, xn, fmt).sum(axis=1)
            assert [int(v) for v in wrap16(vec)] == ref
        out["tile2_vs_repo_golden"] = "3000 random tiles (random format of 5, 1-8 vectors): PASS"

    sg = load("sg", "tinytapeout_vector_sfu/test/golden.py")
    if sg is not None:
        rng = np.random.default_rng(seed + 2)
        t = Tile3()
        for _ in range(3000):
            a, b, sc = int(rng.integers(-32768, 32768)), int(rng.integers(-32768, 32768)), int(rng.integers(0, 4))
            t.op_a, t.op_b = a, b
            t._execute(SFU_SILU, sc)
            assert (t.y, t.sat) == sg.silu_golden(a & 0xFFFF, sc)
            t._execute(SFU_EW_MUL, sc)
            assert (t.y, t.sat) == sg.ew_mul_golden(a & 0xFFFF, b & 0xFFFF, sc)
        out["tile3_vs_repo_golden"] = "3000 random operand pairs through SILU and EW_MUL (random shift each): PASS"
    return out


if __name__ == "__main__":
    for k, v in self_check().items():
        print(f"{k}: {v}")


# ==========================================================================
# Tile 2 GEMM schedules (host programs for C[M,N] = W[M,K] @ X[K,N])
# ==========================================================================
class GemmJob:
    """A GEMM as Tile 2 sees it: 4x4 weight tiles W(i,k), 4-element act vectors X(k,n).

    ``segments`` are runs of K-chunks whose products may share one accumulator
    before a drain (an MX block, or the whole K for exact integer work). Each
    segment carries a tag that is returned with its partials (e.g. the Ozaki
    OZAKI_ACC shift_cfg). ``chunk_fmt`` gives the tile-2 fmt_mode per chunk.
    """

    def __init__(self, w_nib, x_nib, chunk_fmt, segments, name=""):
        w_nib = np.asarray(w_nib, dtype=np.int64)
        x_nib = np.asarray(x_nib, dtype=np.int64)
        M, K = w_nib.shape
        K2, N = x_nib.shape
        assert K == K2
        Mp, Kp = -(-M // 4) * 4, -(-K // 4) * 4
        self.M, self.K, self.N = M, K, N
        self.w = np.zeros((Mp, Kp), dtype=np.int64)
        self.w[:M, :K] = w_nib
        self.x = np.zeros((Kp, N), dtype=np.int64)
        self.x[:K] = x_nib
        self.Mb, self.Kc = Mp // 4, Kp // 4
        self.chunk_fmt = list(chunk_fmt) if hasattr(chunk_fmt, "__len__") else [chunk_fmt] * self.Kc
        assert len(self.chunk_fmt) == self.Kc
        self.segments = segments          # list of (k_start, k_end, tag)
        self.name = name

    @classmethod
    def shape_only(cls, M, K, N, fmt, seg_chunks=None, tag=0, name=""):
        """Cycle counting only: zero data, segments of ``seg_chunks`` chunks."""
        job = cls.__new__(cls)
        job.M, job.K, job.N = M, K, N
        job.Mb, job.Kc = -(-M // 4), -(-K // 4)
        job.w = job.x = None
        job.chunk_fmt = [fmt] * job.Kc
        sc = seg_chunks or job.Kc
        job.segments = [(s, min(s + sc, job.Kc), tag) for s in range(0, job.Kc, sc)]
        job.name = name
        return job

    def tile(self, i, k):
        return self.w[4 * i:4 * i + 4, 4 * k:4 * k + 4].reshape(-1)

    def vec(self, k, n):
        return self.x[4 * k:4 * k + 4, n]


_DUMMY_VEC = [[0, 0, 0, 0]]


def _vecs(job, tc, k, n):
    return [list(job.vec(k, n))] if tc.functional else _DUMMY_VEC


def _tile(job, tc, i, k):
    return job.tile(i, k) if tc.functional else None


def run_gemm(tc: Tile2, job: GemmJob, schedule: str, slots: int, n_tile: int | None = None):
    """Run ``job`` on ``tc`` with a host schedule. Returns the drained partials.

    schedule 'OS'  output-stationary: for each (row-block, column, segment) stream
                   every chunk's weight tile (an LRU over ``slots`` banks avoids a
                   reload only if the tile is still resident) and its act vector.
    schedule 'WS'  weight-stationary slabs: keep ``slots`` consecutive chunk tiles
                   resident and stream every column through them, draining one
                   partial per (column, slab). ``n_tile`` forces a weight reload
                   every n_tile columns (host buffering limit).
    Partials are ``(i, n, tag, [4 x int16])``.
    """
    parts = []
    resident = {}            # bank -> (i, k)
    lru = list(range(slots))

    def ensure(i, k):
        for b, key in resident.items():
            if key == (i, k):
                lru.remove(b)
                lru.append(b)
                return b
        b = lru.pop(0)
        lru.append(b)
        tc.load_weights(b, _tile(job, tc, i, k), job.chunk_fmt[k])
        resident[b] = (i, k)
        return b

    if schedule == "OS":
        for i in range(job.Mb):
            for n in range(job.N):
                for (ks, ke, tag) in job.segments:
                    tc.clear()
                    for k in range(ks, ke):
                        b = ensure(i, k)
                        tc.load_act_run(_vecs(job, tc, k, n), b, job.chunk_fmt[k])
                    parts.append((i, n, tag, tc.read_raw()))
    elif schedule == "WS":
        nt = n_tile or job.N
        for i in range(job.Mb):
            for (ks, ke, tag) in job.segments:
                for s0 in range(ks, ke, slots):
                    slab = list(range(s0, min(s0 + slots, ke)))
                    for n0 in range(0, job.N, nt):
                        resident.clear()
                        for b, k in enumerate(slab):
                            tc.load_weights(b, _tile(job, tc, i, k), job.chunk_fmt[k])
                            resident[b] = (i, k)
                        for n in range(n0, min(n0 + nt, job.N)):
                            tc.clear()
                            for b, k in enumerate(slab):
                                tc.load_act_run(_vecs(job, tc, k, n), b, job.chunk_fmt[k])
                            parts.append((i, n, tag, tc.read_raw()))
    else:
        raise ValueError(schedule)
    return parts


def combine_partials(parts, M, N, weight_of_tag):
    """Host-side recombination: C[4i+r, n] += weight(tag) * partial[r]."""
    Mp = -(-M // 4) * 4
    C = np.zeros((Mp, N), dtype=np.int64)
    for i, n, tag, vals in parts:
        for r in range(4):
            C[4 * i + r, n] += weight_of_tag(tag) * vals[r]
    return C[:M]


# ---- Ozaki INT8 x INT8 on Tile 2 -----------------------------------------
OZ_TAG_SHIFT = {"HH": 2, "MID": 1, "LL": 0}           # OZAKI_ACC shift_cfg


def ozaki_jobs(A_int8, B_int8, merge_mid=True, shape_only=False):
    """Split C = A @ B into Tile 2 limb passes.

    A rows become weight tiles, B columns become act vectors. Limbs come from the
    Tile 1 slicer: hi = signed INT4 x[7:4], lo = unsigned x[3:0].
    HH (fmt INT4xINT4, x256), HL (INT4xUINT4, x16), LH (UINT4xINT4, x16),
    LL (UINT4xUINT4, x1). With ``merge_mid`` HL and LH share one accumulator
    (same weight 16, |HL+LH| <= 2*64*120 < 2^15 for K = 64).
    """
    if shape_only:
        M, K = A_int8
        N = B_int8
        mk = lambda fmt, kmul, tag, nm: GemmJob.shape_only(M, K * kmul, N, fmt, tag=tag, name=nm)
        if merge_mid:
            j = mk(FMT_I4U4, 2, 1, "HL+LH")
            j.chunk_fmt = [FMT_I4U4] * (j.Kc // 2) + [FMT_U4I4] * (j.Kc // 2)
            return [mk(FMT_INT4, 1, 2, "HH"), j, mk(FMT_UINT4, 1, 0, "LL")]
        return [mk(FMT_INT4, 1, 2, "HH"), mk(FMT_I4U4, 1, 1, "HL"),
                mk(FMT_U4I4, 1, 1, "LH"), mk(FMT_UINT4, 1, 0, "LL")]
    a_hi, a_lo = t1_ozaki_slice(A_int8)
    b_hi, b_lo = t1_ozaki_slice(B_int8)
    K = A_int8.shape[1]
    Kc = -(-K // 4)
    full = lambda kc, tag: [(0, kc, tag)]
    jobs = [GemmJob(a_hi, b_hi, FMT_INT4, full(Kc, 2), "HH")]
    if merge_mid:
        jobs.append(GemmJob(np.concatenate([a_hi, a_lo], 1), np.concatenate([b_lo, b_hi], 0),
                            [FMT_I4U4] * Kc + [FMT_U4I4] * Kc, full(2 * Kc, 1), "HL+LH"))
    else:
        jobs.append(GemmJob(a_hi, b_lo, FMT_I4U4, full(Kc, 1), "HL"))
        jobs.append(GemmJob(a_lo, b_hi, FMT_U4I4, full(Kc, 1), "LH"))
    jobs.append(GemmJob(a_lo, b_lo, FMT_UINT4, full(Kc, 0), "LL"))
    return jobs


def run_ozaki_rerun(tc: Tile2, A_int8=None, B_int8=None, shape=None):
    """Dual-bank W_hi/W_lo + RERUN_ACT_BUF schedule.

    Per (row-block i, chunk k): W_hi -> bank 0, W_lo -> bank 1, loaded once.
    Per column n: load a_hi and run bank 0 (HH) | drain | RERUN bank 1 (LH),
    load a_lo and run bank 0 (HL) | drain | RERUN bank 1 (LL) | drain.
    The single accumulator set forces a drain between differently weighted
    passes, which is what limits the payoff of RERUN.
    """
    if shape is not None:
        M, K, N = shape
        Mb, Kc = -(-M // 4), -(-K // 4)
        th = tl = None
    else:
        M, K = A_int8.shape
        N = B_int8.shape[1]
        Mb, Kc = -(-M // 4), -(-K // 4)
        ah, al = t1_ozaki_slice(A_int8)
        bh, bl = t1_ozaki_slice(B_int8)
        th = GemmJob(ah, bh, FMT_INT4, [(0, Kc, 2)])
        tl = GemmJob(al, bl, FMT_UINT4, [(0, Kc, 0)])
    parts = []
    for i in range(Mb):
        for k in range(Kc):
            tc.load_weights(0, th.tile(i, k) if th else None, FMT_INT4)
            tc.load_weights(1, tl.tile(i, k) if tl else None, FMT_UINT4)
            for n in range(N):
                vh = [list(th.vec(k, n))] if th else _DUMMY_VEC
                vl = [list(tl.vec(k, n))] if tl else _DUMMY_VEC
                tc.clear()
                tc.load_act_run(vh, 0, FMT_INT4)
                parts.append((i, n, 2, tc.read_raw()))
                tc.clear()
                tc.rerun(1, FMT_U4I4)
                tc.load_act_run(vl, 0, FMT_I4U4)
                parts.append((i, n, 1, tc.read_raw()))
                tc.clear()
                tc.rerun(1, FMT_UINT4)
                parts.append((i, n, 0, tc.read_raw()))
    return parts


def ozaki_tile3(parts, M, N, tile3: Tile3 | None = None):
    """Recombine Ozaki partials with OZAKI_ACC (24-bit, x1/x16/x256), per output.

    Vectorised over outputs; if ``tile3`` is given, the first output column is
    additionally pushed through the transaction-level Tile 3 model (trace).
    """
    Mp = -(-M // 4) * 4
    order = {}
    for i, n, tag, vals in parts:
        order.setdefault((i, n), []).append((tag, vals))
    P = len(next(iter(order.values())))
    vals = np.zeros((P, Mp, N), dtype=np.int64)
    tags = None
    for (i, n), lst in order.items():
        assert len(lst) == P
        t = [tg for tg, _ in lst]
        tags = tags or t
        assert t == tags
        for p, (_, v) in enumerate(lst):
            vals[p, 4 * i:4 * i + 4, n] = v
    acc, sat = t3_ozaki_acc(list(vals), tags)
    if tile3 is not None:
        for r in range(min(Mp, 8)):
            tile3.start(SFU_OZAKI, 3)
            for p in range(P):
                tile3.write(SFU_OZAKI, int(vals[p, r, 0]) & 0xFFFF, shift_cfg=tags[p])
                tile3.start(SFU_OZAKI, tags[p])
            assert tile3.read_acc24() == acc[r, 0]
    return acc[:M], sat[:M], P
