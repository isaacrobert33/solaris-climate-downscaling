"""
Six-fold cross-validation of the wind downscaling, then a final model trained on all years.

    fold      tested on     trained on
    1         1979-1984     1985-2014
    2         1985-1990     1979-1984, 1991-2014
    3         1991-1996     1979-1990, 1997-2014
    4         1997-2002     1979-1996, 2003-2014
    5         2003-2008     1979-2002, 2009-2014
    6         2009-2014     1979-2008
    final     -             1979-2014

For every fold: prepare its data (wind.py --fold K: bias correction and all statistics from its 30 training years
only), train a new model from scratch (train.py --fold K: fixed number of epochs, constant learning rate, no validation
years, so the test block influences nothing), score it on the six unseen years (evaluate_wind.py), delete the large
data files. The final model has no unseen years left: the cross-validation score is the estimate of its skill.

Blocks of whole years are used because neighbouring days are alike; random days would leak into the test.

Interrupt with Ctrl+C at any time. Running the same command again skips what is finished and continues an unfinished
training after its last complete epoch.

Output, in downscaling_lab/runs_wind/<arch>/<name>/:
    fold1/ ... fold6/, final/   normal run folders
    settings.json               the settings shared by all folds
    cv_summary.json             scores over all test days together, and mean / std / min / max over the folds
    cv_scores.csv               one row per fold and method
    cv_plots.png                error per fold, training curves, and maps of the error over all test days
                                (maps.png and learning_curves.png of each fold are in fold1/eval/ ... fold6/eval/)

Usage (from the repo root):
    caffeinate -i python downscaling_lab/cross_validate_wind.py
    python downscaling_lab/cross_validate_wind.py --status
    python downscaling_lab/cross_validate_wind.py --name smoke --smoke --folds 1 2      # quick test of every step
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

import wind

HERE = os.path.dirname(os.path.abspath(__file__))
LARGE = ("X_train.npy", "y_train.npy", "X_test.npy", "y_test.npy", "X_miroc.npy", "miroc_raw_wind.npy")
METHODS = {"model": "model", "bilinear_clim": "interpolation + climatology", "bilinear": "plain interpolation",
           "model_without_tas_hurs": "model without tas, hurs"}


def read_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)


class Run:
    """One fold, or the final model."""

    def __init__(self, base, arch, name, fold):
        self.fold, self.final = fold, fold == "all"
        self.label = "final" if self.final else f"fold{fold}"
        self.dir = os.path.join(base, self.label)
        self.name = os.path.join(name, self.label)
        self.data = wind.fold_dir(fold)

    def prepared(self):
        return all(os.path.exists(os.path.join(self.data, f)) for f in ("meta.json", "X_train.npy", "y_train.npy"))

    def test_data(self):
        return all(os.path.exists(os.path.join(self.data, f)) for f in ("meta.json", "X_test.npy", "y_test.npy", "X_miroc.npy"))

    def epochs(self):
        """Finished epochs that can be continued from."""
        h = os.path.join(self.dir, "history.csv")
        if not (os.path.exists(h) and os.path.exists(os.path.join(self.dir, "last.keras"))):
            return 0
        n = 0
        for p in (h, os.path.join(self.dir, "history_resume.csv")):
            if os.path.exists(p):
                with open(p, newline="") as f:
                    n += len(list(csv.DictReader(f)))
        return n

    def trained(self, epochs):
        return (read_json(os.path.join(self.dir, "config.json")) or {}).get("epochs_completed", 0) >= epochs

    def scored(self):
        return os.path.exists(os.path.join(self.dir, "eval", "metrics.json"))

    def done(self, epochs):
        return self.trained(epochs) and (self.final or self.scored())

    def delete_large(self):
        """Keeps stats.npz, which the trained model needs, and for the final model the MIROC inputs."""
        for f in LARGE:
            if self.final and "miroc" in f:
                continue
            path = os.path.join(self.data, f)
            if os.path.exists(path):
                os.remove(path)


def script(name, *args):
    """Run a lab script in its own process (memory is freed afterwards) on this terminal, so its bars show."""
    subprocess.run([sys.executable, os.path.join(HERE, name), *map(str, args)], check=True,
                   env={"TF_CPP_MIN_LOG_LEVEL": "1", **os.environ})      # hide TensorFlow's start-up messages


def process(run, s, smoke, keep_data):
    epochs = s["epochs"]
    if not run.trained(epochs):
        if not run.prepared():
            script("wind.py", "--fold", run.fold)
        if run.epochs():
            script("train.py", "--resume", run.dir, "--epochs", epochs)
        else:
            script("train.py", "--task", "wind", "--fold", run.fold, "--arch", s["arch"], "--name", run.name,
                   "--epochs", epochs, "--batch-size", s["batch_size"], "--lr", s["lr"], "--seed", s["seed"],
                   "--wind-loss", s["wind_loss"], "--train-eval", s["train_eval"], "--overwrite",
                   *(["--limit-train", s["limit_train"]] if s["limit_train"] else []),
                   *(["--hp", *s["hp"]] if s["hp"] else []))
    if not run.final and not run.scored():
        if not run.test_data():
            script("wind.py", "--fold", run.fold)
        script("evaluate_wind.py", "--run", run.dir, *(["--limit", 64] if smoke else []))
    if not keep_data:
        run.delete_large()


def spread(values):
    v = np.array(values, float)
    return {"mean": v.mean(), "std": v.std(ddof=1) if len(v) > 1 else None, "min": v.min(), "max": v.max()}


def plot_summary(m, runs, n, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from learning_curves import INK, PALETTE, _style, load_history

    def rmse_map(k):
        f = [np.load(os.path.join(r.dir, "eval", "paired_sums.npz")) for r in runs if not r.final]
        return np.sqrt(sum(x[f"s_{k}"][2] for x in f) / sum(x["n"] for x in f))
    fig, ax = plt.subplots(2, 2, figsize=(14, 12), constrained_layout=True)
    a = ax[0, 0]
    x = np.arange(len(m))
    for k, col, mark in (("bilinear", PALETTE[1], "s"), ("bilinear_clim", PALETTE[2], "^"), ("model", PALETTE[0], "o")):
        y = [v["paired_era5"][k]["RMSE_ms"] for v in m.values()]
        a.plot(x, y, color=col, marker=mark, ms=8, lw=2, label=METHODS[k])
        a.annotate(f"{METHODS[k]}: {np.mean(y):.3f}", (x.mean(), np.mean(y)), xytext=(0, 9), textcoords="offset points",
                   ha="center", color=INK, fontsize=10)
    _style(a)
    a.set_xticks(x, [f"{k}\n{v['test_period'][0][:4]}-{v['test_period'][1][:4]}" for k, v in m.items()])
    a.set_ylim(0, 1.12 * a.get_ylim()[1])
    a.set_ylabel("RMSE on the unseen years, m/s", color=INK)
    a.set_title("Error of each fold (lower is better)", loc="left", color=INK)
    a.legend(frameon=False, loc="lower left", fontsize=9)

    a = ax[0, 1]
    for r in runs:
        h = load_history(r.dir)
        a.plot(h["epoch"], h["train"], color=INK if r.final else PALETTE[0], lw=2, alpha=1 if r.final else 0.45,
               ls="--" if r.final else "-", label="final model" if r.final else "folds" if r is runs[0] else None)
    _style(a)
    a.set_xlabel("epoch", color=INK)
    a.set_ylabel("training loss (1 = interpolation)", color=INK)
    a.set_title("Training curves (no validation years, fixed epochs)", loc="left", color=INK)
    a.legend(frameon=False)

    model, base = rmse_map("model"), rmse_map("bilinear_clim")
    st = wind_stats(runs[0])
    lost = float((model > base).mean())
    for a, z, title, kw, lab in (
            (ax[1, 0], model, f"Model RMSE over all {n:,} unseen days", dict(cmap="Blues", vmin=0, vmax=float(np.quantile(model, 0.99))), "m/s"),
            (ax[1, 1], 100 * (1 - model / base), f"Error removed compared with interpolation + climatology\n(model worse in {100 * lost:.1f}% of cells)",
             dict(cmap="RdBu", vmin=-80, vmax=80), "%")):
        im = a.pcolormesh(st["lon"], st["lat"], z, shading="nearest", rasterized=True, **kw)
        a.set_aspect("equal")
        a.set_title(title, loc="left", color=INK)
        fig.colorbar(im, ax=a, label=lab, shrink=0.85, extend="max" if lab == "m/s" else "neither")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def wind_stats(run):
    return np.load(os.path.join(run.data, "stats.npz"))


def summarise(base, runs, s):
    from evaluate_wind import pooled
    final = [r for r in runs if r.final and r.trained(s["epochs"])]
    runs = [r for r in runs if not r.final and r.scored()]
    if not runs:
        return
    m = {r.label: read_json(os.path.join(r.dir, "eval", "metrics.json")) for r in runs}
    all_days, n = pooled([os.path.join(r.dir, "eval", "paired_sums.npz") for r in runs])
    first = next(iter(m.values()))
    paired = {k: {q: spread([x["paired_era5"][k][q] for x in m.values()]) for q in v}
              for k, v in first["paired_era5"].items()}
    clim = {k: {q: {e: spread([x["miroc_climate_vs_era5"][k][q][e] for x in m.values()]) for e in v[q]} for q in v}
            for k, v in first["miroc_climate_vs_era5"].items()}
    summary = {"settings": s, "folds": {k: x["test_period"] for k, x in m.items()}, "n_test_days": n,
               "paired_era5_all_days": all_days, "paired_era5_over_folds": paired,
               "miroc_climate_vs_era5_over_folds": clim}
    with open(os.path.join(base, "cv_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(base, "cv_scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold", "test_start", "test_end", "method", *first["paired_era5"]["model"]])
        for k, x in m.items():
            for method, v in x["paired_era5"].items():
                w.writerow([k, *x["test_period"], method, *(f"{y:.5f}" for y in v.values())])

    plot_summary(m, runs + final, n, os.path.join(base, "cv_plots.png"))

    print(f"\n=== cross-validation: {len(m)} of {len(wind.FOLDS)} folds, {n:,} unseen days ===")
    print("day by day, coarse ERA5 -> ERA5, RMSE in m/s")
    print(f"  {'method':30s}{'all days':>9s}{'fold mean':>11s}{'std':>8s}   " + "".join(f"{k:>7s}" for k in m))
    for k, label in METHODS.items():
        p = paired[k]["RMSE_ms"]
        print(f"  {label:30s}{all_days[k]['RMSE_ms']:9.3f}{p['mean']:11.3f}{p['std'] or 0:8.3f}   "
              + "".join(f"{x['paired_era5'][k]['RMSE_ms']:7.3f}" for x in m.values()))
    print("MIROC climate against ERA5, area-mean absolute error in m/s, mean over folds")
    for k, v in clim.items():
        print(f"  {k:30s}" + "  ".join(f"{q} {e['abs_error_ms']['mean']:.3f}" for q, e in v.items()))
    print(f"saved to {base}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="cv6", help="results folder under runs_wind/<arch>/")
    ap.add_argument("--arch", default="unet2d_calendar")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wind-loss", choices=["mse", "mae"], default="mse")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hp", nargs="*", default=[], metavar="KEY=VALUE", help="architecture settings, as in train.py")
    ap.add_argument("--folds", nargs="*", choices=[*wind.FOLDS, "all"], default=[*wind.FOLDS, "all"],
                    help="which folds to run now ('all' = the final model on every year); default: everything")
    ap.add_argument("--keep-data", action="store_true", help="do not delete the prepared data of finished folds")
    ap.add_argument("--smoke", action="store_true", help="quick test: 1 epoch on 480 days, 64 test days, data kept")
    ap.add_argument("--status", action="store_true", help="show progress and scores so far, then exit")
    args = ap.parse_args()

    base = os.path.join(HERE, "runs_wind", args.arch, args.name)
    path = os.path.join(base, "settings.json")
    s = {"arch": args.arch, "epochs": 1 if args.smoke else args.epochs, "batch_size": args.batch_size, "lr": args.lr,
         "wind_loss": args.wind_loss, "seed": args.seed, "hp": args.hp, "train_eval": 64 if args.smoke else 512,
         "limit_train": 480 if args.smoke else None}
    old = read_json(path)
    if args.status:
        s = old or s
    elif old and old != s:
        raise SystemExit(f"{base} was started with other settings; use another --name.\n  there: {old}\n  now:   {s}")
    every = [Run(base, args.arch, args.name, f) for f in [*wind.FOLDS, "all"]]
    if args.status:
        for r in every:
            state = "done" if r.done(s["epochs"]) else "trained, not scored" if r.trained(s["epochs"]) else \
                f"{r.epochs()} of {s['epochs']} epochs"
            print(f"  {r.label:6s} {state}")
        return summarise(base, every, s)

    os.makedirs(base, exist_ok=True)
    with open(path, "w") as f:
        json.dump(s, f, indent=2)
    todo = [r for r in every if r.fold in args.folds]
    for i, r in enumerate(todo, 1):
        if r.done(s["epochs"]):
            print(f"[{i}/{len(todo)}] {r.label}: already done")
            continue
        sp, t0 = wind.fold_splits(r.fold), time.time()
        years = lambda k: ", ".join(f"{a[:4]}-{b[:4]}" for a, b in sp.get(k, [])) or "-"  # noqa: E731
        print(f"\n{'=' * 100}\n[{i}/{len(todo)}] {r.label}: train {years('train')} | test {years('test')}"
              f" | started {time.strftime('%a %H:%M')}\n{'=' * 100}", flush=True)
        process(r, s, args.smoke, args.keep_data or args.smoke)
        print(f"{r.label} finished in {(time.time() - t0) / 60:.0f} min", flush=True)
    summarise(base, every, s)
    final = every[-1]
    if final.done(s["epochs"]):
        rel = os.path.relpath(final.dir)
        print(f"\nfinal model: {rel}\nnext: python downscaling_lab/downscale_wind.py --run {rel} --start 1979-01-01 --end 2014-12-31")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped. Run the same command again to continue after the last finished epoch.")
        sys.exit(130)
    except subprocess.CalledProcessError as e:
        sys.exit(f"\nstopped: {os.path.basename(e.cmd[1])} failed (exit code {e.returncode}). "
                 "After fixing the cause, run the same command again to continue.")
