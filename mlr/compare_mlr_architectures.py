"""
Compare the MLR (correctly scaled inputs) with the lab's other architectures on the test period.

    python mlr/compare_mlr_convlstm.py             # first: builds the reanalysis, MLR and ConvLSTM fields
    python mlr/compare_mlr_architectures.py        # then this one
    python mlr/compare_mlr_architectures.py --plots-only

Each architecture is represented by its run with the lowest validation loss (rain loss only for the
multi-task model), so the test period plays no part in choosing the runs. Every prediction is checked
against the run's own eval/metrics.json before it is used.

Outputs, in mlr/comparison/:
    all_architectures/   metrics.csv / metrics.json, a scoreboard of every architecture, and maps and
                         series of the MLR next to the three strongest networks (TOP)
    unet3d_coarse/, unet3d_hr/   the same eight figures as corrected/, for that network vs the MLR
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import compare_mlr_convlstm as base
from compare_mlr_convlstm import CACHE, LAB, NAMES, OUT, POST, SCOREBOARD, load

RUNS = {"convlstm": "unet_convlstm/bi_kt3", "unet3d_coarse": "unet3d_coarse/training_10&20epch",
        "unet3d_hr": "unet3d_hr/unet3d_hr_transpose", "unet3d_hr_calendar": "unet3d_hr_calendar/tw5",
        "unet2d_calendar": "unet2d_calendar/cal_concat", "cnn_dense": "cnn_dense/deepesd_35epch",
        "srresnet": "srresnet_multitask/ref"}
NAMES.update(unet3d_coarse="U-Net 3D coarse", unet3d_hr="U-Net 3D HR", unet3d_hr_calendar="U-Net 3D HR + calendar",
             unet2d_calendar="U-Net 2D + calendar", cnn_dense="CNN dense", srresnet="SRResNet multitask")
TOP = ["unet3d_coarse", "convlstm", "unet3d_hr"]
ORDER = ["mlr"] + TOP + ["unet2d_calendar", "unet3d_hr_calendar", "cnn_dense", "srresnet", "bilinear"]
ALL = os.path.join(OUT, "all_architectures")
METRICS = os.path.join(ALL, "metrics.json")


def predict(name):
    """Test rain of one run in mm, cached like the other fields."""
    path = os.path.join(CACHE, f"{name}.npy")
    if os.path.exists(path):
        return
    sys.path.insert(0, LAB)
    from device import select_device
    run = os.path.join(LAB, "runs", RUNS[name])
    cfg = json.load(open(os.path.join(run, "config.json")))
    select_device("cpu")
    import keras
    import architectures
    import dataio
    import evaluate
    ref = evaluate.ref
    tp = ref.load_reanalysis()
    log_min, log_max = ref.train_log_range(tp.sel(time=slice(*ref.TRAIN)).values)
    X = np.load(os.path.join(POST, "X_test_ensemble.npy"))
    model = keras.models.load_model(os.path.join(run, "best.keras"), compile=False)
    cal = dataio.calendar_features(np.load(os.path.join(CACHE, "times.npy"))) if dataio.uses_calendar(model) else None
    p = dataio.predict(model, X, bool(cfg.get("temporal", architectures.get(cfg["arch"]).temporal)),
                       int(cfg["hparams"].get("time_window", 1)), 32,
                       sequence_output=bool(cfg.get("sequence_output", False)), cal=cal)["rain"][..., 0]
    np.save(path, ref.to_mm(np.minimum(p, 1.0), log_min, log_max).astype("f4"))


def all_metrics():
    os.makedirs(ALL, exist_ok=True)
    with ProcessPoolExecutor(3) as ex:
        res = {n: {"overall": f, "by": b} for n, f, b in ex.map(base.score, ORDER)}
    for n, run in RUNS.items():
        saved = json.load(open(os.path.join(LAB, "runs", run, "eval", "metrics.json")))["downscaling"]["model"]
        gap = max(abs(saved[k] - res[n]["overall"][k]) for k in saved)
        print(f"{n:20s} largest difference from the lab's own evaluation: {gap:.1e}")
        if gap > 1e-3:
            raise RuntimeError(f"{n}: predictions do not reproduce {run}/eval/metrics.json")
        res[n]["run"] = run
    z = {n: np.load(os.path.join(CACHE, f"score_{n}.npz")) for n in ORDER}
    wet = load("obs").mean((1, 2)) > 0.1
    masked = lambda n: np.where(wet, z[n]["rs"], np.nan)  # noqa: E731
    pairs = [(n, "mlr") for n in RUNS] + [("unet3d_coarse", "convlstm"), ("unet3d_hr", "convlstm")]
    res["difference_95ci"] = {f"{a} - {b}": {"MAE_mm": base.bootstrap(z[a]["mae"], z[b]["mae"]),
                                             "spatial_r": base.bootstrap(masked(a), masked(b))} for a, b in pairs}
    json.dump(res, open(METRICS, "w"), indent=2)
    with open(os.path.join(ALL, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "metric"] + [NAMES[n] for n in ORDER])
        for k in res["mlr"]["overall"]:
            w.writerow(["overall", k] + [res[n]["overall"][k] for n in ORDER])
        for kind, gs in res["mlr"]["by"].items():
            for g, v in gs.items():
                for k in v:
                    if k not in ("n", "obs_mean"):
                        w.writerow([f"{kind}: {g}", k] + [res[n]["by"][kind][g][k] for n in ORDER])


def pair_plots(name):
    base.make_plots("mlr", dl=name, out=os.path.join(OUT, name), metrics=METRICS)
    return os.path.join(OUT, name)


def overview(_=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    sys.path.insert(0, LAB)
    import evaluate
    ref = evaluate.ref
    INK, MUTED = "#191919", "#666666"
    COL = {"obs": INK, "mlr": "#eb6834", "unet3d_coarse": "#00a383", "convlstm": "#2a78d6", "unet3d_hr": "#6a4ce2"}
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                         "axes.titlesize": 10.5, "legend.frameon": False, "axes.edgecolor": "#999", "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    M = json.load(open(METRICS))
    models = ["mlr"] + TOP
    F = {k: np.array(load(k)) for k in ["obs"] + models}
    times = np.load(os.path.join(CACHE, "times.npy"))

    def finish(fig, name, title):
        fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold")
        fig.savefig(os.path.join(ALL, name), dpi=140, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    def draw(ax, f, **kw):
        im = ax.pcolormesh(ref.FINE_LON, ref.FINE_LAT, f, shading="nearest", cmap="Blues", rasterized=True, **kw)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7.5)
        return im

    # 1 -- scoreboard of every architecture
    fig, ax = plt.subplots(figsize=(17, 8))
    ax.axis("off")
    xs = np.linspace(.23, 1, len(ORDER))
    for x, k in zip(xs, ORDER):
        ax.text(x, len(SCOREBOARD) - .2, NAMES[k].replace(" + ", "\n+ ").replace("U-Net ", "U-Net\n", 1).replace("Bilinear ", "Bilinear\n").replace("SRResNet ", "SRResNet\n").replace("CNN ", "CNN\n"),
                ha="right", va="bottom", fontweight="bold")
    for i, (m, t, s) in enumerate(SCOREBOARD):
        y = len(SCOREBOARD) - 1 - i
        v = [M[k]["overall"][m] for k in ORDER]
        g = [-abs(q) if s == 0 else s * q for q in v]
        ax.text(0, y, t + {1: "  ↑", -1: "  ↓", 0: "  → 0"}[s], va="center")
        for x, q, gg in zip(xs, v, g):
            ax.text(x, y, f"{q:.3f}", ha="right", va="center", fontweight="bold" if gg == max(g) else "normal",
                    color=INK if gg == max(g) else MUTED)
        ax.axhline(y - .5, color="#e6e6e6", lw=.7)
    ax.set(xlim=(-.01, 1.01), ylim=(-.6, len(SCOREBOARD) + 1.8))
    finish(fig, "01_scoreboard.png", "Test-period scores, MLR and every lab architecture (bold = best; ↑ higher is better, ↓ lower is better)")

    # 2 -- the lab's events, all models on one scale per row
    gefs = ref.load_forecast_ensemble_mean(times)
    rows = ref.pick_cases(F["obs"], times) + [(None, "test-period mean")]
    fig, axes = plt.subplots(len(rows), 6, figsize=(24, 3.3 * len(rows)), constrained_layout=True)
    for ax, (i, label) in zip(axes, rows):
        pick = (lambda a: a.mean(0)) if i is None else (lambda a: a[i])
        c, t = pick(gefs), pick(F["obs"])
        kw = dict(vmin=0, vmax=float(max(np.percentile(t, 99.5), c.max(), 0.5)))
        ax[0].pcolormesh(ref.COARSE_LON, ref.COARSE_LAT, c, shading="nearest", cmap="Blues", **kw)
        ax[0].set_aspect("equal")
        ax[0].tick_params(labelsize=7.5)
        ax[0].set_title(f"GEFS ensemble mean (input, 8×11)\nr {ref._corr(ref.upsample(c[None])[0], t):.2f}")
        for a, k in zip(ax[1:], models + ["obs"]):
            f = pick(F[k])
            im = draw(a, f, **kw)
            a.set_title(f"{NAMES[k]}\n" + (f"mean {t.mean():.2f} mm" if k == "obs" else
                        f"r {ref._corr(f, t):.2f} · MAE {np.abs(f - t).mean():.2f} · bias {(f - t).mean():+.2f}"))
        when = "whole test period" if i is None else np.datetime_as_string(times[i], unit="h") + " UTC"
        ax[0].set_ylabel(f"{label}\n{when}", color=INK)
        fig.colorbar(im, ax=ax, label="mm / 6 h", extend="max", shrink=.9, pad=.01)
    finish(fig, "02_spatial_comparison.png", "MLR and the three strongest architectures vs reanalysis (one colour scale per row)")

    # 3 -- temporal correlation
    rt = {k: np.load(os.path.join(CACHE, f"score_{k}.npz"))["rt"] for k in models}
    lo = np.floor(min(r.min() for r in rt.values()) * 20) / 20
    fig, ax = plt.subplots(1, 4, figsize=(19, 3.6), constrained_layout=True)
    for a, k in zip(ax, models):
        im = draw(a, rt[k], vmin=lo, vmax=1)
        a.set_title(f"{NAMES[k]}\nmean r {rt[k].mean():.3f}"
                    + ("" if k == "mlr" else f", better than MLR at {(rt[k] > rt['mlr']).mean():.1%} of pixels"))
    fig.colorbar(im, ax=ax, label="temporal Pearson r", shrink=.85, pad=.01)
    finish(fig, "03_temporal_correlation.png", "Temporal correlation with the reanalysis: is the timing right at each place?")

    # 4 -- time series
    dm = {k: v.mean((1, 2), dtype="f8") for k, v in F.items()}
    um, mi, n = np.unique(times.astype("datetime64[M]"), return_inverse=True, return_counts=True)
    monthly = {k: np.bincount(mi, v)[n > 100] for k, v in dm.items()}
    months = um[n > 100]
    wettest = months[np.argmax(monthly["obs"])]
    m = times.astype("datetime64[M]") == wettest
    fig, ax = plt.subplots(2, 1, figsize=(16, 8), constrained_layout=True)
    for k in F:
        st = dict(color=COL[k], lw=2.4 if k == "obs" else 1.6, label=NAMES[k], zorder=3 if k == "obs" else 2)
        ax[0].plot(months.astype("datetime64[D]"), monthly[k], "-o", ms=4, **st)
        ax[1].plot(times[m], dm[k][m], **st)
    ax[0].set(ylabel="mm / month", title="Monthly totals", ylim=(0, None))
    ax[1].set(ylabel="mm / 6 h", title=f"Wettest month at 6-hourly steps: {wettest}", ylim=(0, None), xlim=(times[m][0], times[m][-1]))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    for a in ax:
        a.grid(color="#e6e6e6", lw=.7)
    ax[0].legend(ncols=5, loc="upper right", bbox_to_anchor=(1, 1.13))
    finish(fig, "04_timeseries.png", "Domain-mean rain: MLR and the three strongest architectures vs reanalysis")
    return ALL


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plots-only", action="store_true", help="reuse the cached fields and metrics")
    args = ap.parse_args()
    if not os.path.exists(os.path.join(CACHE, "info.json")):
        raise SystemExit("run mlr/compare_mlr_convlstm.py first: it builds the reanalysis, MLR and ConvLSTM fields")
    if not args.plots_only:
        with ProcessPoolExecutor(2, max_tasks_per_child=1) as ex:      # one fresh TensorFlow process per model
            list(ex.map(predict, RUNS))
        all_metrics()
    with ProcessPoolExecutor(3) as ex:
        jobs = [ex.submit(overview)] + [ex.submit(pair_plots, n) for n in TOP if n != "convlstm"]
        for j in jobs:
            print("figures:", j.result())


if __name__ == "__main__":
    main()
