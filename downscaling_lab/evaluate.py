"""
Score one training run on the test period (2016-12-31T18 .. 2019-12-31T18), with the same metrics,
truth and baselines as model/evaluate.py, so every architecture is judged identically.

Results go inside the run folder:

    runs/<arch>/<run-name>/eval/
        metrics.json              all scores + run info (compare.py reads these)
        spatial_comparison.png    reforecast input | model | truth | model - truth maps
        correlation.png           temporal r map (timing at each pixel) + spatial r per step (pattern)
        by_time.png               mean rain and MAE per UTC hour and per monsoon season (model, baseline, truth)
        learning_curves.png       training vs validation rain loss per epoch, best epoch marked
        confusion_matrix.png      classes derived from the downscaled rain
        confusion_matrix_head.png only for models with a classification head
        downscaled_test.nc        (--save-netcdf) the downscaled test rain in mm/6h on the 96x132 grid

Classification is scored two ways:
  classification_from_rain  the 96x132 rain is averaged back onto the 8x11 grid (each fine pixel goes
                            to its nearest coarse cell) and binned with the same class edges. Every
                            architecture gets this score, so it is the one to compare.
  classification_head       the softmax output, only for multi-task models.

Usage (from the repo root):
    python downscaling_lab/evaluate.py --run downscaling_lab/runs/unet3d/<run-name>
    python downscaling_lab/evaluate.py --run downscaling_lab/runs/unet3d/<run-name> --save-netcdf
    python downscaling_lab/evaluate.py --run downscaling_lab/runs/unet3d/<run-name> --device cpu

--device auto (default) runs the predictions of 2D architectures on the GPU when TensorFlow sees one and
of temporal/3D ones on the CPU (see device.py). The scoring itself is NumPy and stays on the CPU.
"""
import argparse
import importlib.util
import json
import os

import numpy as np

import architectures
import dataio
import learning_curves
from device import CHOICES as DEVICE_CHOICES, HELP as DEVICE_HELP, select_device

_spec = importlib.util.spec_from_file_location("srgan_eval", os.path.join(dataio.ROOT, "model", "evaluate.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)


def coarse_mean_operator(n_coarse, n_fine):
    """(n_coarse, n_fine) matrix averaging fine pixels onto their nearest coarse cell, with the same
    coordinate mapping as scipy.ndimage.zoom (coarse index i sits at fine position i*(nf-1)/(nc-1))."""
    nearest = np.rint(np.arange(n_fine) * (n_coarse - 1) / (n_fine - 1)).astype(int)
    A = np.zeros((n_coarse, n_fine))
    A[nearest, np.arange(n_fine)] = 1
    return A / A.sum(axis=1, keepdims=True)


def to_coarse(fine):
    """(N, 96, 132) -> (N, 8, 11)"""
    A = coarse_mean_operator(dataio.LR_HW[0], dataio.HR_HW[0])
    B = coarse_mean_operator(dataio.LR_HW[1], dataio.HR_HW[1])
    return np.einsum("iy,nyx,jx->nij", A, fine, B, optimize=True)


# ----------------------------------------------------------------------------- by hour / by season

HOURS_UTC = (0, 6, 12, 18)
LOCAL_OFFSET_H = 8                                   # the domain (Johor / Singapore) is UTC+8
# Malaysian monsoon calendar: northeast monsoon, the two inter-monsoons, southwest monsoon
SEASONS = {"NE_monsoon_NDJFM": (11, 12, 1, 2, 3), "inter_monsoon_AM": (4, 5),
           "SW_monsoon_JJAS": (6, 7, 8, 9), "inter_monsoon_O": (10,)}


def time_groups(times):
    """{"hour_utc": {"00": mask, ...}, "season": {name: mask, ...}} boolean masks over the test steps."""
    t = np.asarray(times)
    hour = t.astype("datetime64[h]").astype(np.int64) % 24
    month = t.astype("datetime64[M]").astype(np.int64) % 12 + 1
    return {"hour_utc": {f"{h:02d}": hour == h for h in HOURS_UTC},
            "season": {name: np.isin(month, months) for name, months in SEASONS.items()}}


def _group_scores(fcst, obs):
    d = fcst.astype(np.float64) - obs
    return {"mean_mm": float(fcst.mean()), "bias_mm": float(d.mean()), "MAE_mm": float(np.abs(d).mean()),
            "RMSE_mm": float(np.sqrt((d ** 2).mean())),
            "pearson_r": float(np.corrcoef(fcst.ravel(), obs.ravel())[0, 1]),
            "FSS_5mm_9px": ref.fss(fcst, obs, 5.0, 9)}


def time_breakdown(pred, base, truth, times):
    """Scores of the model and the bilinear baseline on each UTC hour and each monsoon season.
    Shows where the errors depend on the time of day / of year (what calendar inputs could fix)."""
    out = {}
    for kind, groups in time_groups(times).items():
        out[kind] = {}
        for name, m in groups.items():
            if not m.any():
                continue
            o = truth[m]
            out[kind][name] = {"n_steps": int(m.sum()), "truth_mean_mm": float(o.mean()),
                               "model": _group_scores(pred[m], o),
                               "baseline_bilinear_ensemble_mean": _group_scores(base[m], o)}
    return out


def plot_by_time(bt, label, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    for col, kind in enumerate(("hour_utc", "season")):
        g = bt[kind]
        names = list(g)
        x = np.arange(len(names))
        ticks = ([f"{n} UTC\n{(int(n) + LOCAL_OFFSET_H) % 24:02d} LT" for n in names] if kind == "hour_utc"
                 else [n.replace("_", "\n", 1).replace("_", " ") for n in names])
        get = lambda who, k: [g[n][who][k] for n in names]  # noqa: E731
        a = ax[0, col]
        a.plot(x, [g[n]["truth_mean_mm"] for n in names], "k-o", label="truth")
        a.plot(x, get("model", "mean_mm"), "-o", color="tab:blue", label=label)
        a.plot(x, get("baseline_bilinear_ensemble_mean", "mean_mm"), "--o", color="tab:gray", label="bilinear ens-mean")
        a.set_ylabel("mean rain (mm / 6 h)")
        a.set_title("Mean rain by " + ("time of day" if kind == "hour_utc" else "monsoon season"))
        a.legend(fontsize=8)
        a = ax[1, col]
        w = 0.38
        a.bar(x - w / 2, get("model", "MAE_mm"), w, color="tab:blue", label=label)
        a.bar(x + w / 2, get("baseline_bilinear_ensemble_mean", "MAE_mm"), w, color="tab:gray", label="bilinear ens-mean")
        a.set_ylabel("MAE (mm / 6 h)")
        a.set_title("Error by " + ("time of day" if kind == "hour_utc" else "monsoon season"))
        a.legend(fontsize=8)
        for a in ax[:, col]:
            a.set_xticks(x, ticks, fontsize=8)
            a.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- correlations

def spatial_corr_per_step(P, O, chunk=500):
    """Pearson r between the predicted and the true MAP at each time step (over all 96x132 pixels).
    Measures whether the rain pattern is in the right place at that moment. NaN where either map is
    the truth map is constant (completely dry); 0 where only the prediction is constant (no skill)."""
    r = np.full(len(P), np.nan)
    for s in range(0, len(P), chunk):
        p = P[s:s + chunk].reshape(-1, P[0].size).astype(np.float64)
        o = O[s:s + chunk].reshape(-1, O[0].size).astype(np.float64)
        p -= p.mean(1, keepdims=True)
        o -= o.mean(1, keepdims=True)
        vp, vo = (p ** 2).sum(1), (o ** 2).sum(1)
        out = np.where(vo > 1e-12, 0.0, np.nan)               # constant prediction, varying truth -> 0 (no skill)
        ok = (vp > 1e-12) & (vo > 1e-12)
        out[ok] = (p * o).sum(1)[ok] / np.sqrt(vp[ok] * vo[ok])
        r[s:s + chunk] = out
    return r


def temporal_corr_map(P, O, chunk=500):
    """Pearson r between the predicted and the true TIME SERIES at each pixel (over all test steps).
    Measures whether the model gets the timing (when it rains) right at that location."""
    pm, om = P.mean(0, dtype=np.float64), O.mean(0, dtype=np.float64)
    spo = np.zeros(P.shape[1:]); spp = np.zeros(P.shape[1:]); soo = np.zeros(P.shape[1:])
    for s in range(0, len(P), chunk):
        p = P[s:s + chunk] - pm
        o = O[s:s + chunk] - om
        spo += (p * o).sum(0); spp += (p * p).sum(0); soo += (o * o).sum(0)
    ok = (spp > 1e-12) & (soo > 1e-12)
    r = np.where(soo > 1e-12, 0.0, np.nan)                     # constant prediction, varying truth -> 0
    r[ok] = spo[ok] / np.sqrt(spp[ok] * soo[ok])
    return r


def correlation_scores(P, O, wet):
    rs = spatial_corr_per_step(P, O)
    rt = temporal_corr_map(P, O)
    dm_r = np.corrcoef(P.mean(axis=(1, 2)), O.mean(axis=(1, 2)))[0, 1]
    return {
        "spatial_r_mean": float(np.nanmean(rs[wet])),          # wet steps (domain-mean truth > 0.1 mm)
        "spatial_r_median": float(np.nanmedian(rs[wet])),
        "spatial_r_mean_all_steps": float(np.nanmean(rs)),
        "temporal_r_mean": float(np.nanmean(rt)),              # mean over pixels
        "temporal_r_min": float(np.nanmin(rt)),
        "temporal_r_p10": float(np.nanpercentile(rt, 10)),
        "domain_mean_series_r": float(dm_r),                   # timing of the area-average rain
    }, rs, rt


def plot_correlations(rs_m, rs_b, rt_m, rt_b, wet, label, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    lo = float(np.nanpercentile(np.concatenate([rt_m.ravel(), rt_b.ravel()]), 1))
    kw = dict(cmap="Blues", vmin=lo, vmax=1.0, shading="nearest")
    ax[0, 0].pcolormesh(ref.FINE_LON, ref.FINE_LAT, rt_b, **kw)
    im = ax[0, 1].pcolormesh(ref.FINE_LON, ref.FINE_LAT, rt_m, **kw)
    ax[0, 0].set_title(f"Temporal r · bilinear baseline\nmean {np.nanmean(rt_b):.3f}")
    ax[0, 1].set_title(f"Temporal r · {label}\nmean {np.nanmean(rt_m):.3f}")
    fig.colorbar(im, ax=ax[0, :], label="Pearson r of the 6-hourly series at each pixel", shrink=0.9)
    d = rt_m - rt_b
    lim = float(max(np.nanmax(np.abs(d)), 0.01))
    im_d = ax[1, 0].pcolormesh(ref.FINE_LON, ref.FINE_LAT, d, cmap="RdBu", vmin=-lim, vmax=lim, shading="nearest")
    ax[1, 0].set_title(f"Temporal r: {label} − baseline\n(blue = model times rain better)")
    fig.colorbar(im_d, ax=ax[1, 0], label="Δr", shrink=0.9)
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.set_aspect("equal"); a.tick_params(labelsize=8)
    bins = np.linspace(-0.5, 1, 61)
    ax[1, 1].hist(rs_b[wet][~np.isnan(rs_b[wet])], bins=bins, color="#8a95a8", alpha=0.75, label=f"baseline (mean {np.nanmean(rs_b[wet]):.3f})")
    ax[1, 1].hist(rs_m[wet][~np.isnan(rs_m[wet])], bins=bins, color="#3a6fd8", alpha=0.65, label=f"{label} (mean {np.nanmean(rs_m[wet]):.3f})")
    ax[1, 1].set_xlabel("spatial Pearson r of each wet time step's map")
    ax[1, 1].set_ylabel("number of wet test steps")
    ax[1, 1].set_title("Spatial r per time step (pattern placement)")
    ax[1, 1].legend(frameon=False)
    fig.suptitle("Temporal correlation (timing at each place) and spatial correlation (pattern at each time)")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_netcdf(pred_hr, times, config, path):
    import xarray as xr
    ds = xr.Dataset(
        {"tp": (("time", "lat", "lon"), pred_hr, {"units": "mm per 6 h", "long_name": "downscaled precipitation"})},
        coords={"time": times, "lat": ref.FINE_LAT, "lon": ref.FINE_LON},
        attrs={"architecture": config["arch"], "hparams": json.dumps(config["hparams"]),
               "source": "GEFSv12 reforecast downscaled by downscaling_lab"})
    ds.to_netcdf(path, engine="h5netcdf", encoding={"tp": {"zlib": True, "complevel": 4}})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder written by train.py")
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", choices=DEVICE_CHOICES, default="auto", help=DEVICE_HELP)
    ap.add_argument("--map-times", nargs="+", metavar="YYYY-MM-DDTHH", help="test steps to map (default: auto)")
    ap.add_argument("--save-netcdf", action="store_true", help="also write the downscaled test rain (~0.2 GB)")
    ap.add_argument("--limit", type=int, help="score only the first N test steps (quick tests)")
    ap.add_argument("--no-clip", action="store_true",
                    help="do not cap the scaled prediction at 1.0 (the largest training target) before "
                         "un-scaling; uncapped, a value of 1.3 becomes ~1,500 mm")
    ap.add_argument("--temporal-agg", default="center", choices=["center", "mean"],
                    help="sequence-output models only: take each step from the window centred on it "
                         "(center) or average all windows containing it (mean)")
    args = ap.parse_args()

    config = json.load(open(os.path.join(args.run, "config.json")))
    if config.get("task", "rain") != "rain":
        raise ValueError(f"{args.run} is a {config['task']} run; use evaluate_{config['task']}.py")
    spec = architectures.get(config["arch"])
    # the run's own record: an architecture may have changed since (cnn_dense took one step, now a window)
    temporal = bool(config.get("temporal", spec.temporal))
    device = select_device(args.device, temporal)        # before the model is loaded
    time_window = int(config["hparams"].get("time_window", 1))
    seq = bool(config.get("sequence_output", False))
    out_dir = os.path.join(args.run, "eval" + ("" if args.checkpoint == "best" else "_last")
                           + ("_mean" if seq and args.temporal_agg == "mean" else ""))
    os.makedirs(out_dir, exist_ok=True)

    # --- truth in mm from raw data (identical to model/evaluate.py)
    tp = ref.load_reanalysis()
    tp_train = tp.sel(time=slice(*ref.TRAIN)).values
    tp_test = tp.sel(time=slice(*ref.TEST))
    times = tp_test.time.values
    truth_coarse = tp_test.values
    log_min, log_max = ref.train_log_range(tp_train)
    q = np.quantile(tp_train, [0.5, 0.75, 0.95])
    y_class = np.load(os.path.join(dataio.POST, "y_class_test.npy"))[..., 0].astype(int)

    X = np.load(os.path.join(dataio.POST, "X_test_ensemble.npy"))
    if len(X) != len(times):
        raise ValueError(f"X_test has {len(X)} steps but the test period has {len(times)}")
    if args.limit:   # windows are built after slicing, exactly as for a shorter test period
        X, times, truth_coarse, y_class = X[:args.limit], times[:args.limit], truth_coarse[:args.limit], y_class[:args.limit]
    truth_hr = ref.upsample(truth_coarse)

    # --- predictions
    import keras
    import tensorflow as tf
    with tf.device(device):
        model = keras.models.load_model(os.path.join(args.run, f"{args.checkpoint}.keras"), compile=False)
        cal = dataio.calendar_features(times) if dataio.uses_calendar(model) else None
        pred = dataio.predict(model, X, temporal, time_window, args.batch_size,
                              sequence_output=seq, temporal_agg=args.temporal_agg, cal=cal)
    p_scaled = pred["rain"][..., 0]
    n_over = int((p_scaled > 1.0).sum())
    max_scaled = float(p_scaled.max())
    if not args.no_clip:
        # the targets were MinMax-scaled to [0, 1] on the training years, so 1.0 is the wettest value the
        # model was ever shown (~279 mm/6h); beyond it, 10**(2.447 p) explodes and dominates RMSE
        p_scaled = np.minimum(p_scaled, 1.0)
    pred_hr = ref.to_mm(p_scaled, log_min, log_max)
    pred_class = ref.classify(to_coarse(pred_hr), q)

    # --- baselines
    ens_mean = ref.load_forecast_ensemble_mean(times)
    base_hr = np.clip(ref.upsample(ens_mean), 0, None)
    base_class = ref.classify(ens_mean, q)

    results = {
        "arch": config["arch"], "run": os.path.basename(os.path.normpath(args.run)),
        "checkpoint": args.checkpoint, "device": device, "hparams": config["hparams"], "n_params": config["n_params"],
        "temporal_aggregation": args.temporal_agg if seq else None,
        "prediction_clip": {"scaled_max": None if args.no_clip else 1.0, "n_values_above_1": n_over,
                            "max_scaled_before_clip": max_scaled},
        "epochs_completed": config.get("epochs_completed"), "best_val_loss": config.get("best_val_loss"),
        "n_test_steps": int(len(times)),
        "downscaling": {"model": ref.regression_scores(pred_hr, truth_hr),
                        "baseline_bilinear_ensemble_mean": ref.regression_scores(base_hr, truth_hr)},
        "classification_from_rain": {"model": ref.class_scores(y_class, pred_class),
                                     "baseline_always_class0": ref.class_scores(y_class, np.zeros_like(y_class)),
                                     "baseline_ensemble_mean_binned": ref.class_scores(y_class, base_class)},
        "rain_mm_mean": {"truth": float(truth_hr.mean()), "model": float(pred_hr.mean()),
                         "baseline": float(base_hr.mean())},
    }
    wet = truth_hr.mean(axis=(1, 2)) > 0.1
    corr_m, rs_m, rt_m = correlation_scores(pred_hr, truth_hr, wet)
    corr_b, rs_b, rt_b = correlation_scores(base_hr, truth_hr, wet)
    results["correlation"] = {"model": corr_m, "baseline_bilinear_ensemble_mean": corr_b, "n_wet_steps": int(wet.sum())}
    for k in ("spatial_r_mean", "temporal_r_mean"):        # also in the main table for compare.py
        results["downscaling"]["model"][k] = corr_m[k]
        results["downscaling"]["baseline_bilinear_ensemble_mean"][k] = corr_b[k]
    plot_correlations(rs_m, rs_b, rt_m, rt_b, wet, config["arch"], os.path.join(out_dir, "correlation.png"))
    results["by_time"] = time_breakdown(pred_hr, base_hr, truth_hr, times)
    plot_by_time(results["by_time"], config["arch"], os.path.join(out_dir, "by_time.png"))
    if os.path.exists(os.path.join(args.run, "history.csv")):        # how the model learned
        results["training_curve"] = learning_curves.plot_run(args.run, os.path.join(out_dir, "learning_curves.png"))

    from sklearn.metrics import confusion_matrix
    ref.plot_confusion(confusion_matrix(y_class.ravel(), pred_class.ravel(), labels=[0, 1, 2, 3]),
                       os.path.join(out_dir, "confusion_matrix.png"))
    if "class" in pred:
        head_class = pred["class"].argmax(-1)
        results["classification_head"] = {"model": ref.class_scores(y_class, head_class)}
        ref.plot_confusion(confusion_matrix(y_class.ravel(), head_class.ravel(), labels=[0, 1, 2, 3]),
                           os.path.join(out_dir, "confusion_matrix_head.png"))

    json.dump(results, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    ref.plot_spatial_comparison(ens_mean, pred_hr, truth_hr, times, ref.pick_cases(truth_hr, times, args.map_times),
                                os.path.join(out_dir, "spatial_comparison.png"), model_label=config["arch"])
    if args.save_netcdf:
        save_netcdf(pred_hr, times, config, os.path.join(out_dir, "downscaled_test.nc"))

    # --- report
    agg = f", temporal_agg={args.temporal_agg}" if seq else ""
    print(f"\n=== {config['arch']} / {results['run']} ({args.checkpoint}{agg}) on {len(times)} test steps ===")
    d = results["downscaling"]
    print(f"{'downscaling (mm/6h)':28s}{'model':>10s}{'bilinear':>10s}")
    for k in d["model"]:
        print(f"{k:28s}{d['model'][k]:10.3f}{d['baseline_bilinear_ensemble_mean'][k]:10.3f}")
    c = results["classification_from_rain"]
    print(f"\n{'classes from rain (8x11)':28s}{'model':>10s}{'always-0':>10s}{'ens-mean':>10s}")
    for k in c["model"]:
        print(f"{k:28s}{c['model'][k]:10.3f}{c['baseline_always_class0'][k]:10.3f}{c['baseline_ensemble_mean_binned'][k]:10.3f}")
    if "classification_head" in results:
        h = results["classification_head"]["model"]
        print("\nclassification head: " + ", ".join(f"{k} {v:.3f}" for k, v in h.items()))
    cm_, cb_ = results["correlation"]["model"], results["correlation"]["baseline_bilinear_ensemble_mean"]
    print(f"\n{'correlation':28s}{'model':>10s}{'bilinear':>10s}")
    for k in cm_:
        print(f"{k:28s}{cm_[k]:10.3f}{cb_[k]:10.3f}")
    print(f"\n{'by time (mm/6h)':28s}{'n':>6s}{'truth':>8s}{'model':>8s}{'bias':>8s}{'MAE':>8s}{'b.MAE':>8s}{'r':>8s}")
    for kind, groups in results["by_time"].items():
        for name, v in groups.items():
            mo, bl = v["model"], v["baseline_bilinear_ensemble_mean"]
            lbl = f"{name} UTC ({(int(name) + LOCAL_OFFSET_H) % 24:02d} LT)" if kind == "hour_utc" else name
            print(f"{lbl:28s}{v['n_steps']:6d}{v['truth_mean_mm']:8.3f}{mo['mean_mm']:8.3f}{mo['bias_mm']:8.3f}"
                  f"{mo['MAE_mm']:8.3f}{bl['MAE_mm']:8.3f}{mo['pearson_r']:8.3f}")
    m = results["rain_mm_mean"]
    pc = results["prediction_clip"]
    print(f"\nscaled predictions above 1.0: {pc['n_values_above_1']} (max {pc['max_scaled_before_clip']:.3f}); "
          f"{'not capped' if args.no_clip else 'capped at 1.0'}")
    print(f"\nmean rain mm/6h  truth {m['truth']:.3f} | model {m['model']:.3f} | baseline {m['baseline']:.3f}")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
