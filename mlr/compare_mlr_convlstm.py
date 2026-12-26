"""
Compare the pixel-wise MLR with the ConvLSTM U-Net (unet_convlstm) against the reanalysis on the test
period (2016-12-31T18 .. 2019-12-31T18), in mm per 6 h on the 96x132 grid.

    python mlr/compare_mlr_convlstm.py                 # everything (first run also predicts, ~2 min on CPU)
    python mlr/compare_mlr_convlstm.py --plots-only    # redraw from the cached fields and metrics
    python mlr/compare_mlr_convlstm.py --run downscaling_lab/runs/unet_convlstm/bi   # another ConvLSTM run

Outputs, in mlr/comparison/:
    metrics.csv, metrics.json    every score for both models, the as-saved MLR and the bilinear baseline
    corrected/*.png              figures with the MLR given correctly scaled inputs   <- the fair comparison
    as_saved/*.png               the same figures with MLR_test_predictions.npy exactly as saved
    cache/*.npy                  the fields in mm (git-ignored), rebuilt when missing

Two things about the MLR files this script has to handle:
  1. Orientation. The mlr/ arrays run south -> north, the lab's north -> south. They are flipped here.
  2. MLR_test_predictions.npy was made with wrongly scaled inputs: the five pwat channels were
     log10-transformed before a MinMax scaler fitted on non-log pwat, so they sit near -0.34 instead of
     0..1 (the bug since fixed in preprocessing_ens_GEFS.ipynb). The coefficients were trained on correct
     inputs. "corrected" applies those same coefficients to the correct X_test_ensemble.npy.
     check_mlr_inputs() proves both statements on every run and stops if they no longer hold.
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LAB = os.path.join(ROOT, "downscaling_lab")
POST = os.path.join(ROOT, "postprocessed_data")
OUT = os.path.join(HERE, "comparison")
CACHE = os.path.join(OUT, "cache")

NAMES = {"obs": "Reanalysis", "mlr": "MLR", "mlr_saved": "MLR (as saved)", "convlstm": "U-Net ConvLSTM",
         "bilinear": "Bilinear GEFS mean"}
THRESHOLDS = (1.0, 5.0, 10.0, 25.0, 50.0)
QUANTILES = (50, 75, 90, 95, 99, 99.9)
PIXEL_BINS = [(0, 0.1, "dry\n<0.1"), (0.1, 1, "low\n0.1–1"), (1, 10, "moderate\n1–10"),
              (10, 25, "heavy\n10–25"), (25, 50, "very heavy\n25–50"), (50, np.inf, "extreme\n≥50")]


def load(name):
    return np.load(os.path.join(CACHE, f"{name}.npy"), mmap_mode="r")


# ------------------------------------------------------------------------------------- fields

def mlr_coefficients():
    d = np.loadtxt(os.path.join(HERE, "MLR_regression_coefficients.csv"), delimiter=",", skiprows=1)
    d = d[np.lexsort((d[:, 1], d[:, 0]))]
    return d[:, 2].reshape(96, 132).astype("f4"), d[:, 3:].reshape(96, 132, 13).astype("f4")


def mlr_predict(X, chunk=250):
    """Scaled MLR prediction, south -> north like the mlr/ files, floored at 0 as they are."""
    import scipy.ndimage as nd
    intercept, beta = mlr_coefficients()
    out = np.empty((len(X), 96, 132), "f4")
    for s in range(0, len(X), chunk):
        Z = nd.zoom(X[s:s + chunk, ::-1], (1, 12, 12, 1), order=1)
        out[s:s + chunk] = np.maximum((Z * beta).sum(-1) + intercept, 0)
    return out


def check_mlr_inputs(X_test, saved_test, step=37):
    """Reproduce the saved MLR files: train from correct inputs, test from the mis-scaled pwat inputs."""
    import joblib
    k = slice(None, None, 199)
    train = np.asarray(np.load(os.path.join(HERE, "MLR_train_predictions.npy"), mmap_mode="r")[k]).squeeze()
    d_train = np.abs(mlr_predict(np.load(os.path.join(POST, "X_train_ensemble.npy"), mmap_mode="r")[k]) - train).max()
    scalers = list(joblib.load(os.path.join(POST, "scalers_X.joblib")).items())
    bad = X_test[::step].copy()
    for c, (name, s) in enumerate(scalers):
        if name.startswith("pwat"):
            raw = bad[..., c] * s.data_range_[0] + s.data_min_[0]
            bad[..., c] = (np.log10(raw + 1) - s.data_min_[0]) / s.data_range_[0]
    d_test = np.abs(mlr_predict(bad) - saved_test[::step]).max()
    print(f"MLR check: train file = coefficients x correct inputs (max diff {d_train:.1e}); "
          f"test file = coefficients x mis-scaled pwat inputs (max diff {d_test:.1e})")
    if d_train > 1e-3 or d_test > 1e-3:
        raise RuntimeError("the saved MLR files no longer match this explanation; re-check them before comparing")
    return {"train_max_diff_correct_inputs": float(d_train), "test_max_diff_misscaled_pwat": float(d_test)}


def build_fields(run):
    sys.path.insert(0, LAB)
    from device import select_device
    select_device("cpu")
    import keras
    import dataio
    import architectures  # noqa: F401  (registers the custom layers)
    import evaluate
    ref = evaluate.ref
    os.makedirs(CACHE, exist_ok=True)
    save = lambda n, a: np.save(os.path.join(CACHE, f"{n}.npy"), a.astype("f4"))  # noqa: E731

    tp = ref.load_reanalysis()
    log_min, log_max = ref.train_log_range(tp.sel(time=slice(*ref.TRAIN)).values)
    q = np.quantile(tp.sel(time=slice(*ref.TRAIN)).values, [0.5, 0.75, 0.95])
    test = tp.sel(time=slice(*ref.TEST))
    times = test.time.values.astype("datetime64[s]")
    obs = ref.upsample(test.values)
    X = np.load(os.path.join(POST, "X_test_ensemble.npy"))

    y = np.load(os.path.join(HERE, "y_hr_test.npy"), mmap_mode="r")[..., 0][:, ::-1]
    gap = float(np.abs(ref.to_mm(y[::20], log_min, log_max) - obs[::20]).max())
    print(f"MLR target flipped north-south vs reanalysis: max difference {gap:.1e} mm")
    if gap > 0.01:
        raise RuntimeError("the MLR target is not the same reanalysis field")

    saved = np.load(os.path.join(HERE, "MLR_test_predictions.npy"))[..., 0]
    info = check_mlr_inputs(X, saved)
    mm = lambda s: ref.to_mm(np.minimum(s, 1.0), log_min, log_max)  # noqa: E731  (same cap as evaluate.py)
    save("obs", obs)
    save("mlr_saved", mm(saved)[:, ::-1])
    save("mlr", mm(mlr_predict(X))[:, ::-1])
    save("bilinear", np.clip(ref.upsample(ref.load_forecast_ensemble_mean(times)), 0, None))
    cfg = json.load(open(os.path.join(run, "config.json")))
    model = keras.models.load_model(os.path.join(run, "best.keras"), compile=False)
    cal = dataio.calendar_features(times) if dataio.uses_calendar(model) else None
    pred = dataio.predict(model, X, cfg["temporal"], int(cfg["hparams"]["time_window"]), 32,
                          sequence_output=cfg["sequence_output"], cal=cal)["rain"][..., 0]
    save("convlstm", mm(pred))
    np.save(os.path.join(CACHE, "times.npy"), times)
    info.update(run=os.path.relpath(run, ROOT), n_params=cfg["n_params"], class_edges_mm=q.tolist())
    json.dump(info, open(os.path.join(CACHE, "info.json"), "w"), indent=2)


# ------------------------------------------------------------------------------------- metrics

def regimes(dm):
    """Steps grouped by domain-mean reanalysis rain; percentiles are over wet steps (> 0.1 mm)."""
    p50, p90, p99 = np.percentile(dm[dm > 0.1], [50, 90, 99])
    return {"dry": dm <= 0.1, "low": (dm > 0.1) & (dm < p50), "moderate": (dm >= p50) & (dm < p90),
            "heavy": (dm >= p90) & (dm < p99), "extreme": dm >= p99}, (p50, p90, p99)


def score(name):
    """All scores of one field, using the lab's own metric functions."""
    sys.path.insert(0, LAB)
    import evaluate
    from sklearn.metrics import confusion_matrix
    ref = evaluate.ref
    P, O, times = np.array(load(name)), np.array(load("obs")), np.load(os.path.join(CACHE, "times.npy"))
    info = json.load(open(os.path.join(CACHE, "info.json")))
    dm = O.mean((1, 2), dtype="f8")
    flat = {"mean_mm": float(P.mean(dtype="f8"))}
    flat.update(ref.regression_scores(P, O))
    flat["R2"] = 1 - flat["RMSE_mm"] ** 2 / float(O.var(dtype="f8"))
    corr, rs, rt = evaluate.correlation_scores(P, O, dm > 0.1)
    flat.update(corr)
    for t in THRESHOLDS:
        f, o = P >= t, O >= t
        hit, nf, no = int((f & o).sum()), int(f.sum()), int(o.sum())
        flat.update({f"POD_{t:g}mm": hit / no, f"FAR_{t:g}mm": 1 - hit / nf if nf else float("nan"),
                     f"CSI_{t:g}mm": hit / (nf + no - hit), f"freq_bias_{t:g}mm": nf / no})
    for k, v in zip(QUANTILES, np.percentile(P, QUANTILES)):
        flat[f"P{k:g}_mm"] = float(v)
    flat["max_mm"] = float(P.max())
    y = np.load(os.path.join(POST, "y_class_test.npy"))[..., 0].astype(int)
    pc = ref.classify(evaluate.to_coarse(P), np.array(info["class_edges_mm"]))
    flat.update({f"class_{k}": v for k, v in ref.class_scores(y, pc).items()})

    d = P - O
    groups = {"regime": regimes(dm)[0], **evaluate.time_groups(times)}
    by = {kind: {g: {"n": int(m.sum()), "obs_mean": float(O[m].mean()), "mean": float(P[m].mean()),
                     "bias": float(d[m].mean()), "MAE": float(np.abs(d[m]).mean()),
                     "RMSE": float(np.sqrt((d[m].astype("f8") ** 2).mean())),
                     "pearson_r": float(np.corrcoef(P[m].ravel(), O[m].ravel())[0, 1]),
                     "spatial_r": float(np.nanmean(rs[m]))}
                 for g, m in gs.items()} for kind, gs in groups.items()}
    by["pixel_rain"] = {}
    for lo, hi, lab in PIXEL_BINS:
        m = (O >= lo) & (O < hi)
        by["pixel_rain"][lab.replace("\n", " ")] = {"n": int(m.sum()), "obs_mean": float(O[m].mean()),
                                                   "mean": float(P[m].mean()), "bias": float(d[m].mean()),
                                                   "MAE": float(np.abs(d[m]).mean())}
    np.savez(os.path.join(CACHE, f"score_{name}.npz"), rs=rs, rt=rt, mae=np.abs(d).mean((1, 2)), dm=P.mean((1, 2)),
             cm=confusion_matrix(y.ravel(), pc.ravel(), labels=[0, 1, 2, 3]))
    return name, flat, by


def bootstrap(a, b, block=28, n=2000, seed=0):
    """Mean of a - b with a 95% interval, resampling 7-day blocks (steps are autocorrelated)."""
    d = np.asarray(a) - np.asarray(b)
    d = d[:len(d) // block * block].reshape(-1, block)
    s, c = np.nansum(d, 1), np.isfinite(d).sum(1)
    i = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    return float(s.sum() / c.sum()), *np.percentile(s[i].sum(1) / c[i].sum(1), [2.5, 97.5]).tolist()


def all_metrics():
    order = ["mlr", "convlstm", "mlr_saved", "bilinear"]
    with ProcessPoolExecutor(4) as ex:
        res = {n: {"overall": f, "by": b} for n, f, b in ex.map(score, order)}
    z = {n: np.load(os.path.join(CACHE, f"score_{n}.npz")) for n in order}
    O = np.array(load("obs"))
    res["obs"] = {"mean_mm": float(O.mean(dtype="f8")), "max_mm": float(O.max()),
                  **{f"P{k:g}_mm": float(v) for k, v in zip(QUANTILES, np.percentile(O, QUANTILES))}}
    wet = O.mean((1, 2)) > 0.1
    wetnan = lambda r: np.where(wet, r, np.nan)  # noqa: E731
    res["convlstm_minus_mlr_95ci"] = {
        m: {"MAE_mm": bootstrap(z["convlstm"]["mae"], z[m]["mae"]),
            "spatial_r": bootstrap(wetnan(z["convlstm"]["rs"]), wetnan(z[m]["rs"]))} for m in ("mlr", "mlr_saved")}
    res["info"] = json.load(open(os.path.join(CACHE, "info.json")))
    json.dump(res, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    with open(os.path.join(OUT, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "metric", "reanalysis"] + [NAMES[n] + (" corrected" if n == "mlr" else "") for n in order])
        for k in res["mlr"]["overall"]:
            w.writerow(["overall", k, res["obs"].get(k, "")] + [res[n]["overall"][k] for n in order])
        for kind, gs in res["mlr"]["by"].items():
            for g, v in gs.items():
                for k in v:
                    if k not in ("n", "obs_mean"):
                        w.writerow([f"{kind}: {g}", k, v["obs_mean"] if k == "mean" else ""]
                                   + [res[n]["by"][kind][g][k] for n in order])


# ------------------------------------------------------------------------------------- figures

def make_plots(mlr_key):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    sys.path.insert(0, LAB)
    import evaluate
    LAT, LON = evaluate.ref.FINE_LAT, evaluate.ref.FINE_LON
    INK, MUTED = "#191919", "#666666"
    COL = {"obs": INK, mlr_key: "#eb6834", "convlstm": "#2a78d6"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.7, "axes.axisbelow": True, "axes.edgecolor": "#999",
                         "axes.titlesize": 10.5, "axes.titlelocation": "left", "legend.frameon": False,
                         "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    RAIN = LinearSegmentedColormap.from_list("rain", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#08264f"])
    DIFF = LinearSegmentedColormap.from_list("diff", ["#8f1d1e", "#ec4647", "#f0f0f0", "#338ced", "#0e3d7e"])

    out = os.path.join(OUT, "corrected" if mlr_key == "mlr" else "as_saved")
    os.makedirs(out, exist_ok=True)
    models = [mlr_key, "convlstm"]
    keys = ["obs"] + models
    L = {k: NAMES[k] for k in keys}
    F = {k: np.array(load(k)) for k in keys}
    O = F["obs"]
    times = np.load(os.path.join(CACHE, "times.npy"))
    M = json.load(open(os.path.join(OUT, "metrics.json")))
    Z = {k: np.load(os.path.join(CACHE, f"score_{k}.npz")) for k in models}
    dm = {k: F[k].mean((1, 2), dtype="f8") for k in keys}
    wet = dm["obs"] > 0.1
    reg, (p50, p90, p99) = regimes(dm["obs"])

    def finish(fig, name, title=None):
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold")
        fig.savefig(os.path.join(out, name), dpi=140, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    coast = []
    try:
        from cartopy.io import shapereader
        p = os.path.expanduser("~/.local/share/cartopy/shapefiles/natural_earth/physical/ne_10m_coastline.shp")
        if os.path.exists(p):
            from shapely.geometry import box
            for g in shapereader.Reader(p).geometries():
                g = g.intersection(box(LON.min(), LAT.min(), LON.max(), LAT.max()))
                coast += [np.array(s.coords) for s in getattr(g, "geoms", [g]) if not s.is_empty]
    except ImportError:
        pass

    def draw(ax, field, **kw):
        im = ax.pcolormesh(LON, LAT, field, shading="nearest", rasterized=True, **kw)
        for c in coast:
            ax.plot(c[:, 0], c[:, 1], color="#333", lw=0.7)
        ax.set(aspect="equal", xlim=(LON.min(), LON.max()), ylim=(LAT.min(), LAT.max()))
        ax.grid(False)
        ax.tick_params(labelsize=7.5)
        return im

    def r_of(a, b):
        return np.corrcoef(a.ravel(), b.ravel())[0, 1] if a.std() > 0 and b.std() > 0 else np.nan

    def map_rows(rows, name, title):
        """rows: (label, {key: map}). Reanalysis and both models share one colour scale and bar per row,
        and the two error maps share another."""
        fig, axes = plt.subplots(len(rows), 5, figsize=(19, 2.95 * len(rows)), constrained_layout=True, squeeze=False)
        for ax, (label, f) in zip(axes, rows):
            vmax = max(float(max(a.max() for a in f.values())), 0.1)
            lim = max(float(max(np.abs(f[k] - f["obs"]).max() for k in models)), 0.05)
            for a, k in zip(ax[:3], keys):
                im = draw(a, f[k], cmap=RAIN, vmin=0, vmax=vmax)
                extra = "" if k == "obs" else f", r {r_of(f[k], f['obs']):.2f}"
                a.set_title(f"{L[k]}\nmean {f[k].mean():.2f}, max {f[k].max():.1f}{extra}", fontsize=9.5)
            for a, k in zip(ax[3:], models):
                e = f[k] - f["obs"]
                ie = draw(a, e, cmap=DIFF, vmin=-lim, vmax=lim)
                a.set_title(f"{L[k]} − reanalysis\nbias {e.mean():+.2f}, MAE {np.abs(e).mean():.2f}", fontsize=9.5)
            ax[0].set_ylabel(label, fontsize=10, color=INK)
            fig.colorbar(im, ax=ax[:3], shrink=0.9, pad=0.01, label="mm / 6 h")
            fig.colorbar(ie, ax=ax[3:], shrink=0.9, pad=0.01, label="error (mm / 6 h)")
        finish(fig, name, title)

    # 1-3 -- plain maps: single events, regime averages, wet-tail climatology
    order = np.where(wet)[0][np.argsort(dm["obs"][wet])]
    at = lambda q: int(order[int(round(q * (len(order) - 1)))])  # noqa: E731
    cases = [("Extreme: wettest step", at(1)), ("Extreme: 99th pct", at(.99)), ("Heavy: 95th pct", at(.95)),
             ("Moderate: 75th pct", at(.75)), ("Low: 25th pct", at(.25))]
    map_rows([(f"{n}\n{np.datetime_as_string(times[i], unit='h')} UTC", {k: F[k][i] for k in keys}) for n, i in cases],
             "01_maps_single_events.png",
             "Single 6-hour events, chosen by reanalysis domain-mean rain (percentiles of wet steps)")
    rng = {"extreme": f"≥ {p99:.1f} mm", "heavy": f"{p90:.1f}–{p99:.1f} mm", "moderate": f"{p50:.1f}–{p90:.1f} mm",
           "low": f"0.1–{p50:.1f} mm", "dry": "≤ 0.1 mm"}
    map_rows([(f"{g.capitalize()} ({rng[g]})\n{int(reg[g].sum())} steps", {k: F[k][reg[g]].mean(0) for k in keys}) for g in rng]
             + [(f"All steps\n{len(O)} steps", {k: F[k].mean(0) for k in keys})],
             "02_maps_mean_by_rain_regime.png", "Average rain in each regime (steps grouped by reanalysis domain-mean rain)")
    ext = {k: np.percentile(F[k], [90, 95, 99], axis=0) for k in keys}
    map_rows([(f"{q}th percentile\nat each pixel", {k: ext[k][i] for k in keys}) for i, q in enumerate((90, 95, 99))]
             + [("Maximum\nat each pixel", {k: F[k].max(0) for k in keys})],
             "03_maps_extreme_percentiles.png", "How heavy the heaviest rain gets at each place (test period)")

    # 4 -- temporal correlation
    rt = {k: Z[k]["rt"] for k in models}
    fig, ax = plt.subplots(1, 4, figsize=(20, 3.9), constrained_layout=True, width_ratios=[1, 1, 1, .9])
    lo = np.floor(min(np.nanmin(r) for r in rt.values()) * 20) / 20
    for a, k in zip(ax, models):
        im = draw(a, rt[k], cmap=RAIN, vmin=lo, vmax=1)
        a.set_title(f"{L[k]} vs reanalysis\nmean r {np.nanmean(rt[k]):.3f}")
    fig.colorbar(im, ax=ax[:2], label="temporal Pearson r", shrink=.85, pad=.01)
    d = rt["convlstm"] - rt[mlr_key]
    lim = np.abs(d).max()
    im = draw(ax[2], d, cmap=DIFF, vmin=-lim, vmax=lim)
    ax[2].set_title(f"{L['convlstm']} − {L[mlr_key]}\nConvLSTM better at {(d > 0).mean():.1%} of pixels")
    fig.colorbar(im, ax=ax[2], label="Δr", shrink=.85, pad=.01)
    bins = np.linspace(lo, 1, 50)
    for k in models:
        ax[3].hist(rt[k].ravel(), bins, color=COL[k], alpha=.65, label=L[k])
    ax[3].set(xlabel="temporal r", ylabel="pixels", title="Distribution over pixels")
    ax[3].legend()
    finish(fig, "04_temporal_correlation.png", "Temporal correlation: is the timing right at each place?")

    # 5 -- spatial correlation
    rs = {k: Z[k]["rs"] for k in models}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4), constrained_layout=True)
    bins = np.linspace(-.6, 1, 50)
    for k in models:
        ax[0].hist(rs[k][wet], bins, color=COL[k], alpha=.6, label=f"{L[k]} (mean {np.nanmean(rs[k][wet]):.3f})")
    ax[0].set(xlabel="spatial r of one map", ylabel="wet steps", title="Distribution over wet steps")
    ax[0].legend(loc="upper left")
    names = ["low", "moderate", "heavy", "extreme"]
    for j, k in enumerate(models):
        b = ax[1].boxplot([rs[k][reg[g]][np.isfinite(rs[k][reg[g]])] for g in names], positions=np.arange(4) + (j - .5) * .36,
                          widths=.3, whis=(5, 95), showfliers=False, patch_artist=True, medianprops=dict(color="white", lw=2))
        for p in b["boxes"]:
            p.set(facecolor=COL[k], edgecolor=COL[k])
        for p in b["whiskers"] + b["caps"]:
            p.set_color(COL[k])
        b["boxes"][0].set_label(L[k])
    ax[1].set_xticks(range(4), [f"{g}\n(n={int(reg[g].sum())})" for g in names])
    ax[1].set(ylabel="spatial r", title="By rain regime (box: quartiles, whiskers: 5–95%)")
    ax[1].legend(loc="lower right")
    h = ax[2].hexbin(rs[mlr_key][wet], rs["convlstm"][wet], gridsize=45, mincnt=1, cmap="Greys", extent=(-.6, 1, -.6, 1),
                     norm=LogNorm())
    ax[2].plot([-.6, 1], [-.6, 1], color="#ec4647", lw=1)
    win = np.nanmean((rs["convlstm"] > rs[mlr_key])[wet])
    ax[2].set(xlabel=f"{L[mlr_key]} spatial r", ylabel=f"{L['convlstm']} spatial r", aspect="equal",
              title=f"Same step, both models\nConvLSTM higher on {win:.0%} of wet steps")
    fig.colorbar(h, ax=ax[2], label="wet steps")
    finish(fig, "05_spatial_correlation.png", "Spatial correlation: is the rain pattern in the right place at each step?")

    # 6-9 -- time series
    day = times.astype("datetime64[D]")
    ud, inv, n = np.unique(day, return_inverse=True, return_counts=True)
    full = n == 4
    daily = {k: np.bincount(inv, dm[k])[full] for k in keys}
    ud = ud[full]

    def series(which, name, title):
        fig, ax = plt.subplots(3, 1, figsize=(16, 9), constrained_layout=True, sharey=True)
        top = 1.05 * max(v.max() for v in daily.values())        # same scale in all three figures
        for a, yr in zip(ax, (2017, 2018, 2019)):
            m = ud.astype("datetime64[Y]").astype(int) + 1970 == yr
            a.fill_between(ud[m], daily["obs"][m], color="#d0d0d0", lw=0, label="Reanalysis")
            for k in which:
                a.plot(ud[m], daily[k][m], color=COL[k], lw=1.3, alpha=.9, label=L[k])
            s = "   ".join(f"{L[k]}: r {np.corrcoef(daily[k][m], daily['obs'][m])[0, 1]:.2f}, "
                           f"bias {(daily[k][m] - daily['obs'][m]).mean():+.2f} mm/day" for k in which)
            a.set_title(f"{yr}   {s}")
            a.set(ylabel="mm / day", xlim=(ud[m][0], ud[m][-1]), ylim=(0, top))
            a.xaxis.set_major_locator(mdates.MonthLocator())
            a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax[0].legend(ncols=3, loc="upper right")
        finish(fig, name, title)

    series([mlr_key], "06_timeseries_mlr_vs_reanalysis.png", f"{L[mlr_key]} vs reanalysis: daily domain-mean rain")
    series(["convlstm"], "07_timeseries_convlstm_vs_reanalysis.png", "U-Net ConvLSTM vs reanalysis: daily domain-mean rain")
    series(models, "08_timeseries_both_vs_reanalysis.png", "Both models vs reanalysis: daily domain-mean rain")

    month = times.astype("datetime64[M]")
    um, mi, mn = np.unique(month, return_inverse=True, return_counts=True)
    um, keep = um[mn > 100], mn > 100
    monthly = {k: (np.bincount(mi, dm[k]))[keep] for k in keys}
    wm, dmn = um[np.argmax(monthly["obs"])], um[np.argmin(monthly["obs"])]
    fig, ax = plt.subplots(3, 1, figsize=(16, 10), constrained_layout=True)
    for k in keys:
        ax[0].plot(um.astype("datetime64[D]"), monthly[k], "-o", ms=5, color=COL[k], lw=2, label=L[k])
    ax[0].set(ylabel="mm / month", title="Monthly totals", ylim=(0, None))
    ax[0].legend(ncols=3, loc="upper right")
    for a, mth, lab in ((ax[1], wm, "Wettest"), (ax[2], dmn, "Driest")):
        m = month == mth
        for k in keys:
            a.plot(times[m], dm[k][m], color=COL[k], lw=1.7, label=L[k])
        a.set(ylabel="mm / 6 h", ylim=(0, None), xlim=(times[m][0], times[m][-1]), title=f"{lab} month at 6-hourly steps: {mth}")
        a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    finish(fig, "09_timeseries_monthly_and_zoom.png", "Domain-mean rain: monthly totals, and the wettest and driest months in detail")

    # 10 -- distribution and conditional error
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True)
    qs = np.concatenate([np.linspace(1, 99, 99), [99.5, 99.9, 99.95, 99.99]])
    qv = {k: np.percentile(F[k], qs) for k in keys}
    top = qv["obs"][-1] * 1.05
    ax[0].plot([0, top], [0, top], color="#999", lw=1)
    for k in models:
        ax[0].plot(qv["obs"], qv[k], "-o", ms=4, lw=1.5, color=COL[k], label=L[k])
    ax[0].set(xlabel="reanalysis quantile (mm / 6 h)", ylabel="model quantile (mm / 6 h)",
              title="Quantile–quantile (last point: 99.99th pct)\nbelow the line = extremes too weak")
    ax[0].legend()
    x = np.logspace(-1, 2.2, 60)
    for k in keys:
        s = np.sort(F[k][::3].ravel())
        ex = 1 - np.searchsorted(s, x) / s.size
        ax[1].loglog(x, np.where(ex > 0, ex, np.nan), color=COL[k], lw=2, label=L[k])
    ax[1].set(xlabel="threshold (mm / 6 h)", ylabel="fraction of pixels and steps above", title="How often each intensity is exceeded",
              ylim=(1e-7, 1))
    ax[1].legend()
    labs = [b[2] for b in PIXEL_BINS]
    for j, k in enumerate(models):
        v = [M[k]["by"]["pixel_rain"][s.replace("\n", " ")]["bias"] for s in labs]
        b = ax[2].bar(np.arange(6) + (j - .5) * .4, v, .37, color=COL[k], label=L[k])
        ax[2].bar_label(b, fmt="%+.1f", fontsize=7.5, padding=2)
    ax[2].axhline(0, color="#999", lw=1)
    ax[2].set_xticks(range(6), labs, fontsize=8)
    ax[2].set(ylabel="mean error (mm / 6 h)", title="Bias by true rain at the pixel")
    ax[2].legend(loc="lower left")
    ax[2].margins(y=.12)
    finish(fig, "10_extremes_distribution.png", "Extremes: do the models produce enough heavy rain?")

    # 11 -- event detection
    fig, ax = plt.subplots(1, 5, figsize=(20, 4), constrained_layout=True)
    x = np.arange(len(THRESHOLDS))
    for a, (m, t) in zip(ax, (("POD", "Hit rate (POD)\nhigher is better"), ("FAR", "False-alarm ratio\nlower is better"),
                              ("CSI", "Critical success index\nhigher is better"), ("freq_bias", "Frequency bias\n1 = right number of events"))):
        for k in models:
            a.plot(x, [M[k]["overall"][f"{m}_{t_:g}mm"] for t_ in THRESHOLDS], "-o", ms=7, lw=2, color=COL[k], label=L[k])
        a.set_xticks(x, [f"{t_:g}" for t_ in THRESHOLDS])
        a.set(xlabel="threshold (mm / 6 h)", title=t, ylim=(0, None if m == "freq_bias" else 1))
    ax[3].axhline(1, color="#999", lw=1)
    ax[0].legend()
    for t_, ls in ((1, "-"), (5, "--"), (10, ":")):
        for k in models:
            ax[4].plot(range(4), [M[k]["overall"][f"FSS_{t_}mm_{w}px"] for w in (1, 3, 9, 25)], ls, marker="o", ms=5, lw=2, color=COL[k])
        ax[4].plot([], [], ls, color=MUTED, label=f"≥ {t_} mm")
    ax[4].set_xticks(range(4), ["1", "3", "9", "25"])
    ax[4].set(xlabel="window (pixels, ~2 km each)", ylim=(0, 1), title="Fractions skill score\nhigher is better")
    ax[4].legend(loc="lower right")
    finish(fig, "11_event_detection.png", "Detecting rain above a threshold")

    # 12 -- by regime, hour, season
    fig, ax = plt.subplots(3, 3, figsize=(17, 10.5), constrained_layout=True)
    pretty = {"NE_monsoon_NDJFM": "NE monsoon\nNov–Mar", "inter_monsoon_AM": "Inter\nApr–May",
              "SW_monsoon_JJAS": "SW monsoon\nJun–Sep", "inter_monsoon_O": "Inter\nOct"}
    for c, (kind, t) in enumerate((("regime", "Rain regime"), ("hour_utc", "Time of day"), ("season", "Season"))):
        gs = list(M["convlstm"]["by"][kind])
        tick = [pretty.get(g, f"{g} UTC\n{(int(g) + 8) % 24:02d} local" if g.isdigit() else g) for g in gs]
        for r, (m, yl) in enumerate((("MAE", "MAE (mm / 6 h)"), ("bias", "bias (mm / 6 h)"), ("spatial_r", "mean spatial r"))):
            a = ax[r, c]
            for j, k in enumerate(models):
                b = a.bar(np.arange(len(gs)) + (j - .5) * .4, [M[k]["by"][kind][g][m] for g in gs], .37, color=COL[k], label=L[k])
                a.bar_label(b, fmt="%.2f", fontsize=7.5, padding=2)
            a.axhline(0, color="#999", lw=1)
            a.margins(y=.12)
            a.set_xticks(range(len(gs)), tick)
            a.set(ylabel=yl, title=t if r == 0 else "")
    ax[0, 0].legend(loc="upper left")
    finish(fig, "12_by_regime_hour_season.png", "Where the errors come from")

    # 13 -- density scatter and rain classes
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.7), constrained_layout=True)
    e = np.logspace(-1, np.log10(200), 90)
    for a, k in zip(ax, models):
        H = np.histogram2d(O[::2].ravel(), F[k][::2].ravel(), [e, e])[0].T
        im = a.pcolormesh(e, e, np.where(H > 0, H, np.nan), cmap=RAIN, norm=LogNorm(1, 1e5), rasterized=True)
        a.plot(e, e, color="#ec4647", lw=1)
        a.set(xscale="log", yscale="log", aspect="equal", xlabel="reanalysis (mm / 6 h)", ylabel=f"{L[k]} (mm / 6 h)",
              title=f"{L[k]}: r {M[k]['overall']['pearson_r']:.3f}, RMSE {M[k]['overall']['RMSE_mm']:.2f}")
    fig.colorbar(im, ax=ax[:2], label="pixel-steps", shrink=.85)
    for a, k in zip(ax[2:], models):
        cm = Z[k]["cm"] / Z[k]["cm"].sum(1, keepdims=True)
        a.imshow(cm, cmap=RAIN, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > .5 else INK)
        cl = ["very light", "light", "moderate", "heavy"]
        a.set_xticks(range(4), cl)
        a.set_yticks(range(4), cl)
        a.grid(False)
        a.set(xlabel="predicted class", ylabel="true class", title=f"{L[k]}: rain classes (8×11 grid)\neach row sums to 1")
    finish(fig, "13_scatter_and_classes.png", "Pixel-by-pixel agreement and rain classes")

    # 14 -- scoreboard
    rows = [("MAE_mm", "MAE (mm)", -1), ("RMSE_mm", "RMSE (mm)", -1), ("bias_mm", "Bias (mm)", 0), ("R2", "R²", 1),
            ("pearson_r", "Pearson r", 1), ("spatial_r_mean", "Spatial r (wet steps)", 1), ("temporal_r_mean", "Temporal r", 1),
            ("domain_mean_series_r", "Domain-mean series r", 1), ("FSS_1mm_9px", "FSS 1 mm, 9 px", 1), ("FSS_5mm_9px", "FSS 5 mm, 9 px", 1),
            ("FSS_10mm_9px", "FSS 10 mm, 9 px", 1), ("CSI_10mm", "CSI ≥ 10 mm", 1), ("CSI_25mm", "CSI ≥ 25 mm", 1), ("CSI_50mm", "CSI ≥ 50 mm", 1),
            ("class_accuracy", "Class accuracy", 1), ("class_balanced_accuracy", "Balanced accuracy", 1), ("class_macro_f1", "Macro F1", 1),
            ("class_heavy_POD", "Heavy-class POD", 1), ("class_heavy_FAR", "Heavy-class FAR", -1), ("class_heavy_CSI", "Heavy-class CSI", 1)]
    fig, ax = plt.subplots(figsize=(10, 7.6))
    ax.axis("off")
    cols = models + ["bilinear"]
    xs = [0, .52, .76, 1]
    for x_, h_ in zip(xs, ["Metric"] + [NAMES[k] for k in cols]):
        ax.text(x_, len(rows) + .1, h_, ha="left" if x_ == 0 else "right", fontweight="bold")
    for i, (m, t, s) in enumerate(rows):
        y = len(rows) - 1 - i
        v = [M[k]["overall"][m] for k in cols]
        g = [-abs(q) if s == 0 else s * q for q in v]
        ax.text(0, y, t + {1: "  ↑", -1: "  ↓", 0: "  → 0"}[s], va="center")
        for x_, q, gg in zip(xs[1:], v, g):
            ax.text(x_, y, f"{q:.3f}", va="center", ha="right", fontweight="bold" if gg == max(g) else "normal",
                    color=INK if gg == max(g) else MUTED)
        ax.axhline(y - .5, color="#e6e6e6", lw=.7)
    ax.set(xlim=(-.01, 1.01), ylim=(-.6, len(rows) + .8))
    finish(fig, "14_scoreboard.png", "Test-period scores (bold = best; ↑ higher is better, ↓ lower is better)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=os.path.join(LAB, "runs", "unet_convlstm", "bi_kt3"),
                    help="ConvLSTM run folder (default: bi_kt3, the lowest validation loss)")
    ap.add_argument("--plots-only", action="store_true", help="reuse the cached fields and metrics.json")
    args = ap.parse_args()
    if not args.plots_only:
        run = os.path.abspath(args.run)
        info = os.path.join(CACHE, "info.json")
        if not os.path.exists(info) or json.load(open(info))["run"] != os.path.relpath(run, ROOT):
            build_fields(run)
        all_metrics()
    with ProcessPoolExecutor(2) as ex:
        for p in ex.map(make_plots, ["mlr", "mlr_saved"]):
            print("figures:", p)


if __name__ == "__main__":
    main()
