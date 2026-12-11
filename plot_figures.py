#!/usr/bin/env python3
"""IEEE single-column (3.5 in) figures from results/*.csv -> figures/*.pdf + 300-DPI .png."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
RES, FIG = ROOT / "results", ROOT / "figures"

# Okabe-Ito
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
          blue="#0072B2", vermillion="#D55E00", purple="#CC79A7", grey="#8C8C8C")
COL_W = 3.5

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#D9D9D9", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "hatch.linewidth": 0.5, "hatch.color": "white", "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})
BAR_EDGE = dict(edgecolor="white", linewidth=0.6)


def read(name):
    with open(RES / name) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print(f"wrote figures/{name}.pdf / .png")


# --------------------------------------------------------------------------
def fig_quant():
    A = {(r["workload"], r["mode"]): r for r in read("ablation1_seeds_summary.csv")}
    F = {(r["workload"], r["mode"], r["tensor"]): r for r in read("ablation1_blockfmt.csv")}
    n_seeds = int(next(iter(A.values()))["n_seeds"])
    modes = ["mxfp4", "mxfp4_midmax", "int4", "if4_midmax", "if4"]
    labels = ["MXFP4\n(OCP)", "MXFP4\n+Midmax", "INT4", "IF4\n+Midmax", "IF4\n(no Midmax)"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_W, 3.75), gridspec_kw=dict(height_ratios=[1.25, 1]))

    w = 0.36
    for j, (wl, nm, c) in enumerate((("CNN-digits", "8$\\times$8 CNN", OI["blue"]),
                                    ("stories260K", "stories260K", OI["orange"]))):
        vals = [float(A[(wl, m)]["mean_qsnr_out_db_mean"]) for m in modes]
        sds = [float(A[(wl, m)]["mean_qsnr_out_db_std"]) for m in modes]
        xs = [i + (j - 0.5) * w for i in range(len(modes))]
        ax1.bar(xs, vals, w, color=c, label=nm, yerr=sds, capsize=1.5,
                error_kw=dict(elinewidth=0.6, capthick=0.6, ecolor="#333333"), **BAR_EDGE)
        for x, v, sd in zip(xs, vals, sds):
            ax1.text(x, v + sd + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0)
    ax1.set_xticks(range(len(modes)), labels, fontsize=6.8)
    ax1.set_ylabel("Mean layer-output\nQSNR vs. FP32 (dB)")
    ax1.set_ylim(0, 22)
    ax1.set_yticks([0, 5, 10, 15, 20])
    ax1.legend(loc="upper left", ncol=2, handlelength=1.0, borderaxespad=0.1)
    ax1.set_title(f"(a) Quantization quality, $K{{=}}32$, mean $\\pm$ SD over {n_seeds} seeds", loc="left", pad=3)

    cats = [("CNN-digits", "activations", "CNN act."), ("CNN-digits", "weights", "CNN wgt."),
            ("stories260K", "activations", "LLM act."), ("stories260K", "weights", "LLM wgt.")]
    i4 = [float(F[(w_, "if4_midmax", t)]["int4_pct"]) for w_, t, _ in cats]
    e2 = [float(F[(w_, "if4_midmax", t)]["e2m1_strictly_better_pct"]) for w_, t, _ in cats]
    tie = [float(F[(w_, "if4_midmax", t)]["tie_pct"]) for w_, t, _ in cats]
    ys = range(len(cats))
    ax2.barh(ys, i4, 0.62, color=OI["blue"], label="INT4 (lower L1 err.)", **BAR_EDGE)
    ax2.barh(ys, e2, 0.62, left=i4, color=OI["orange"], label="E2M1 (lower L1 err.)", **BAR_EDGE)
    ax2.barh(ys, tie, 0.62, left=[a + b for a, b in zip(i4, e2)], color="#F5D28A", hatch="////",
             label="tie $\\rightarrow$ E2M1", **BAR_EDGE)
    for y, a in zip(ys, i4):
        ax2.text(a + 1, y, f"{a:.1f}%", va="center", ha="left", fontsize=6.3, color="#1a1a1a")
    ax2.set_yticks(list(ys), [c[2] for c in cats])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of $K{=}32$ blocks (%)")
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", visible=True)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handlelength=1.2, columnspacing=0.8,
               borderaxespad=0.2)
    ax2.set_title("(b) Tile 1 IF4+Midmax format choice (best_fmt), seed 42", loc="left", pad=15)
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig_ablation_quant")


# --------------------------------------------------------------------------
def fig_cycles():
    rows = read("ablation3_dualbank.csv")
    wls = [("stories260K B=1 decode", "LLM B=1\ndecode"), ("stories260K B=8 prefill", "LLM B=8\nprefill"),
           ("CNN 3x3 im2col", "CNN 3$\\times$3\nim2col"),
           ("Ozaki 64x64 INT8xINT8", "Ozaki\nINT8$\\times$INT8")]
    R = {(r["workload"], r["pe_config"]): r for r in rows}
    comps = [("load_weights", "Load W", OI["blue"], None), ("load_activations", "Load A", OI["sky"], None),
             ("compute", "Compute", OI["green"], None), ("scale_drain", "Scale/Drain", OI["orange"], "////")]
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    w = 0.36
    for i, (wl, _) in enumerate(wls):
        base = float(R[(wl, "1-slot")]["total_cycles"])
        for j, cfg in enumerate(("1-slot", "2-slot + RERUN")):
            r = R[(wl, cfg)]
            x = i + (j - 0.5) * (w + 0.03)
            bottom = 0.0
            for key, lab, c, h in comps:
                v = float(r[key]) / base
                ax.bar(x, v, w, bottom=bottom, color=c, hatch=h, label=lab if (i == 0 and j == 0) else None,
                       **BAR_EDGE)
                bottom += v
            ax.text(x, -0.035, "1" if j == 0 else "2", ha="center", va="top", fontsize=6.3, color="#333333")
            if j == 1:
                ax.text(x, bottom + 0.015, f"{float(r['speedup_x']):.2f}$\\times$", ha="center", va="bottom",
                        fontsize=7, fontweight="bold")
        ax.text(i, 1.13, f"{base / 1e3:,.0f}k cyc", ha="center", va="bottom", fontsize=6.0, color="#555555")
    ax.set_xticks(range(len(wls)), [w_[1] for w_ in wls])
    ax.tick_params(axis="x", pad=9, length=0)
    ax.set_ylim(0, 1.32)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Tile 2 cycles\n(norm. to 1-slot)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=4, handlelength=1.2, columnspacing=0.9)
    fig.tight_layout()
    save(fig, "fig_ablation_cycles")


# --------------------------------------------------------------------------
def fig_system():
    rows = [r for r in read("ablation4_system.csv") if abs(float(r["f_mhz"]) - 18.0) < 1e-6]
    R = {(r["workload"], r["tmux_case"]): r for r in rows}
    wls = [("CNN 8x8 digits", "CNN", "ms/img"), ("stories260K B=1 decode", "LLM B=1", "ms/tok"),
           ("stories260K B=8 prefill", "LLM B=8", "ms/tok"), ("Ozaki 64x64 INT8 GEMM", "Ozaki GEMM", "ms")]
    comps = [("silicon_ms", "Silicon compute", OI["green"], None), ("bus_ms", "uio[7:0] bus", OI["blue"], None),
             ("tmux_ms", "tt-mux switch", OI["vermillion"], "////"),
             ("rp2040_total_ms", "RP2040 glue + flash", OI["purple"], None)]
    fig, ax = plt.subplots(figsize=(COL_W, 2.55))
    labels, y = [], 0
    ys = []
    for wl, short, unit in wls:
        for case, tag in (("default", "1 ms"), ("fast-driver", "20 $\\mu$s")):
            r = R[(wl, case)]
            tot = float(r["total_ms"])
            left = 0.0
            for key, lab, c, h in comps:
                v = 100 * float(r[key]) / tot
                ax.barh(y, v, 0.72, left=left, color=c, hatch=h, label=lab if y == 0 else None, **BAR_EDGE)
                left += v
            ax.text(101.5, y, f"{float(r['ms_per_unit']):.1f} {unit}", va="center", ha="left", fontsize=6.5)
            labels.append(f"{short}, mux {tag}")
            ys.append(y)
            y += 1
        y += 0.45
    ax.set_yticks(ys, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of end-to-end time at 18 MHz (%)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fig_system_breakdown")


if __name__ == "__main__":
    fig_quant()
    fig_cycles()
    fig_system()
