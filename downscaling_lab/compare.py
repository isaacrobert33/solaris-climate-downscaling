"""
Collect every evaluated run (runs/<arch>/<run>/eval/metrics.json) into one table.

Usage (from the repo root):
    python downscaling_lab/compare.py                  # print the table, write runs/comparison.csv
                                                       # and runs/learning_curves.png (all runs' losses)
    python downscaling_lab/compare.py --sort FSS_10mm_9px

Runs evaluated with the per-hour / per-season breakdown also go into runs/comparison_by_time.csv
(one row per run x UTC hour / monsoon season), so time-dependent errors can be compared across runs.

Lower is better for RMSE/MAE/|bias|; higher is better for r, FSS and the class scores.
"""
import argparse
import csv
import glob
import json
import os

import learning_curves

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
COLUMNS = ["RMSE_mm", "MAE_mm", "bias_mm", "pearson_r", "spatial_r_mean", "temporal_r_mean", "FSS_1mm_9px", "FSS_5mm_9px", "FSS_10mm_9px",
           "balanced_accuracy", "macro_f1", "heavy_CSI"]
LOWER_IS_BETTER = {"RMSE_mm", "MAE_mm"}


def row(name, run, params, epochs, down, cls):
    return {"arch": name, "run": run, "params": params, "epochs": epochs,
            **{k: down[k] for k in COLUMNS if k in down}, **{k: cls[k] for k in COLUMNS if k in cls}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sort", default="MAE_mm", choices=COLUMNS)
    args = ap.parse_args()

    rows, baseline, by_time = [], None, []
    for path in sorted(glob.glob(os.path.join(RUNS, "*", "*", "eval*", "metrics.json"))):
        m = json.load(open(path))
        variant = os.path.basename(os.path.dirname(path))[len("eval"):]   # "", "_last", "_mean", ...
        rows.append(row(m["arch"], m["run"] + (f" [{variant.strip('_')}]" if variant else ""),
                        m["n_params"], m["epochs_completed"],
                        m["downscaling"]["model"], m["classification_from_rain"]["model"]))
        for kind, groups in m.get("by_time", {}).items():
            for group, v in groups.items():
                for who, label in (("model", f"{m['arch']} / {rows[-1]['run']}"),
                                   ("baseline_bilinear_ensemble_mean", "BASELINE bilinear ens-mean")):
                    by_time.append({"model": label, "by": kind, "group": group, "n_steps": v["n_steps"],
                                    "truth_mean_mm": v["truth_mean_mm"], **v[who]})
        if baseline is None:
            baseline = row("BASELINE bilinear ens-mean", "-", 0, 0,
                           m["downscaling"]["baseline_bilinear_ensemble_mean"],
                           m["classification_from_rain"]["baseline_ensemble_mean_binned"])
    if not rows:
        print(f"no evaluated runs under {RUNS}; run train.py then evaluate.py first")
        return

    sign = 1 if args.sort in LOWER_IS_BETTER else -1
    rows.sort(key=lambda r: sign * r.get(args.sort, float("inf")))
    table = rows + [baseline]

    header = ["arch", "run", "params", "epochs"] + COLUMNS
    widths = [max(len(h), *(len(f"{r.get(h, '')}") if not isinstance(r.get(h), float) else 7 for r in table)) for h in header]
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v if v is not None else "")
    print("  ".join(h.rjust(w) for h, w in zip(header, widths)))
    for r in table:
        print("  ".join(fmt(r.get(h)).rjust(w) for h, w in zip(header, widths)))

    out = os.path.join(RUNS, "comparison.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(table)
    print(f"\nsorted by {args.sort}; written to {out}")

    if by_time:
        seen, uniq = set(), []                                   # the baseline appears once per run: keep one
        for r in by_time:
            key = (r["model"], r["by"], r["group"])
            if key not in seen:
                seen.add(key)
                uniq.append(r)
        out_t = os.path.join(RUNS, "comparison_by_time.csv")
        with open(out_t, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(uniq[0]))
            w.writeheader()
            w.writerows(uniq)
        print(f"per-hour / per-season scores of {len({r['model'] for r in uniq}) - 1} run(s): {out_t}")

    curves = os.path.join(RUNS, "learning_curves.png")
    try:
        learning_curves.plot_runs(learning_curves.all_run_dirs(), curves)
        print(f"learning curves of every run: {curves}")
    except ImportError:
        print("(matplotlib not available: learning curves skipped)")


if __name__ == "__main__":
    main()
