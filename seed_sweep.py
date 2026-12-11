"""Seed sweep for Ablation 1 (quantization formats).

The seed sets the CNN train/test split, weight init and batch order, and the
stories260K evaluation text (sampled from the FP32 model). The stories260K
weights and the quantizers themselves are deterministic. Each seed reruns the
whole of Ablation 1. Outputs (results/):

    ablation1_seeds.csv          per-seed metrics
    ablation1_seeds_summary.csv  mean and sample SD per mode
    ablation1_seed_pairs.csv     paired per-seed differences between modes

run_ablations.py calls sweep() itself; this file can also run on its own:

    python seed_sweep.py            # seeds 42..46
    python seed_sweep.py --seeds 0 1 2
"""
import argparse

import numpy as np

import run_ablations as ra

SEEDS = [42, 43, 44, 45, 46]
METRICS = ("top1_acc_pct", "mean_qsnr_out_db", "logit_cosine", "ppl")
PAIRS = (("mxfp4_midmax", "mxfp4"), ("int4", "mxfp4"), ("if4", "mxfp4"), ("if4_midmax", "mxfp4"),
         ("if4", "if4_midmax"), ("if4", "int4"), ("if4", "mxfp4_midmax"), ("if4_midmax", "mxfp4_midmax"),
         ("int4", "mxfp4_midmax"))


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def sweep(P, seeds=SEEDS):
    seed0 = ra.SEED
    per_seed = []
    try:
        for s in seeds:
            ra.SEED = s
            np.random.seed(s)
            ra.log(f"Seed sweep: seed {s}")
            _, summary, _, _, _ = ra.ablation1(P)
            for r in summary:
                per_seed.append(dict(seed=s, workload=r["workload"], mode=r["mode"], mode_label=r["mode_label"],
                                     **{m: r.get(m, "") for m in METRICS}))
    finally:
        ra.SEED = seed0

    def series(wl, mode, m):
        d = {r["seed"]: _num(r[m]) for r in per_seed if r["workload"] == wl and r["mode"] == mode}
        return np.array([d[s] for s in seeds if d.get(s) is not None])

    agg = []
    for wl, mode, label in dict.fromkeys((r["workload"], r["mode"], r["mode_label"]) for r in per_seed):
        rec = dict(workload=wl, mode=mode, mode_label=label, n_seeds=len(seeds))
        for m in METRICS:
            v = series(wl, mode, m)
            if len(v):
                rec[f"{m}_mean"] = float(v.mean())
                rec[f"{m}_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        agg.append(rec)

    pairs = []
    for wl, metrics in (("CNN-digits", ("top1_acc_pct",)), ("stories260K", ("ppl", "logit_cosine"))):
        for a, b in PAIRS:
            for m in metrics:
                d = series(wl, a, m) - series(wl, b, m)
                pairs.append(dict(workload=wl, metric=m, mode_a=a, mode_b=b, mean_diff=float(d.mean()),
                                  sd_diff=float(d.std(ddof=1)), min_diff=float(d.min()), max_diff=float(d.max()),
                                  n_a_greater=int((d > 0).sum()), n_seeds=len(d)))

    ra.RES.mkdir(exist_ok=True)
    ra.write_csv(ra.RES / "ablation1_seeds.csv", per_seed)
    ra.write_csv(ra.RES / "ablation1_seeds_summary.csv", agg)
    ra.write_csv(ra.RES / "ablation1_seed_pairs.csv", pairs)
    return per_seed, agg, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()
    path = ra.get_stories260k()
    P = ra.load_llama2c(path) if path else ra.synthetic_llm()
    _, agg, pairs = sweep(P, args.seeds)
    for r in agg:
        print(r["workload"], r["mode_label"],
              {k: round(v, 4) for k, v in r.items() if k.endswith(("_mean", "_std"))})
    for r in pairs:
        print(f"{r['workload']:12} {r['metric']:13} {r['mode_a']:13} - {r['mode_b']:13} "
              f"{r['mean_diff']:+.4f} +/- {r['sd_diff']:.4f}  (a>b in {r['n_a_greater']}/{r['n_seeds']})")


if __name__ == "__main__":
    main()
