"""
Evaluate a trained multi-task generator (.h5) on the test period (2016-12-31T18 .. 2019-12-31T18).

What it scores
--------------
Head 1  classification (8x11, 4 rain classes)  vs  postprocessed_data/y_class_test.npy
        accuracy, balanced accuracy, per-class precision/recall/F1, confusion matrix,
        heavy-rain POD / FAR / CSI.
Head 2  downscaled rain (96x132, mm per 6 h)    vs  reanalysis rebuilt from raw_data/ (see below)
        RMSE, MAE, bias, Pearson r, Fractions Skill Score (FSS) at several thresholds/windows.

Every score is also computed for simple baselines, so you can see whether the network adds value:
  - classification: "always predict class 0" and the GEFS ensemble-mean forecast binned into classes
  - downscaling:    the GEFS ensemble-mean forecast, bilinearly interpolated 12x

Why truth is rebuilt from raw NetCDF instead of loading y_hr_test.npy
---------------------------------------------------------------------
The .npy targets are only as good as the notebook run that made them. Working in millimetres from the
raw file avoids depending on that, and gives scores in physical units.

The model predicts *scaled* rain, so predictions are converted back to mm with the same transform used
for training targets: log10(mm + 1) then MinMax fitted on the training years. The MinMax range is
recomputed from raw data here, so no saved scaler is needed.

--target-passes N  says how many times that transform was stacked on y_hr_train.npy. Models trained on
targets from the fixed notebook (Nov 21 2026 onwards) use the default, 1. The old gen_model5.h5 was
trained on targets that had been scaled 4 times, so it needs --target-passes 4.

Usage (from the repo root)
--------------------------
    python model/evaluate.py --model model/checkpoints/gen_best.keras
    python model/evaluate.py --model gen_model5.h5 --target-passes 4 --out model/results_gen_model5
"""
import argparse
import json
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as nd
import xarray as xr
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "raw_data")
POST = os.path.join(ROOT, "postprocessed_data")

LAT = [2.5, 2.25, 2.0, 1.75, 1.5, 1.25, 1.0, 0.75]
LON = (102.5, 105.0)
TRAIN = ("2000-01-01T06", "2014-01-01T06")
TEST = ("2016-12-31T18", "2019-12-31T18")
ZOOM = 12
CLASS_NAMES = ["0 none/very light", "1 light", "2 moderate", "3 heavy"]
FSS_THRESHOLDS_MM = [1.0, 5.0, 10.0]
FSS_WINDOWS_PX = [1, 3, 9, 25]  # 1 px ~ 2 km on the 96x132 grid


# ----------------------------------------------------------------------------- data

def load_reanalysis():
    ds = xr.open_dataset(os.path.join(RAW, "GEFSv12-Reanalysis_tp_2000_2019.nc"))
    ds = ds.sel(lon=slice(*LON), lat=LAT).isel(time=slice(1, None))
    return ds.tp


def upsample(coarse):
    """Bilinear 12x upsampling, identical to downscaling_GEFS_reanalysis.ipynb."""
    return nd.zoom(coarse, (1, ZOOM, ZOOM), order=1)


def train_log_range(tp_train, chunk=2000):
    """Min/max of log10(mm+1) over the upsampled training targets (what MinMaxScaler learned)."""
    lo, hi = np.inf, -np.inf
    for i in range(0, len(tp_train), chunk):
        z = np.log10(upsample(tp_train[i:i + chunk]) + 1)
        lo, hi = min(lo, z.min()), max(hi, z.max())
    return float(lo), float(hi)


def to_mm(pred_scaled, log_min, log_max, passes=1):
    """Invert `passes` stacked applications of log10(x+1) + MinMax fitted on train.
    Pass 1 maps mm -> [0, 1] using [log_min, log_max]; every extra pass re-fits on data already in
    [0, 1], i.e. maps log10(s+1) from [0, log10 2] to [0, 1], whose inverse is 2**p - 1."""
    p = np.clip(pred_scaled.astype(np.float64), 0, None)
    for _ in range(passes - 1):
        p = 2.0 ** p - 1.0
    mm = 10.0 ** (p * (log_max - log_min) + log_min) - 1.0
    return np.clip(mm, 0, None).astype(np.float32)


def load_forecast_ensemble_mean(times):
    """Mean of the 5 GEFS reforecast apcp members on the 8x11 grid, at the given times."""
    members = []
    for m in ["c00", "p01", "p02", "p03", "p04"]:
        with h5py.File(os.path.join(RAW, f"GEFSv12-Reforecast_apcp_{m}.nc"), "r") as f:
            t = np.datetime64("2000-01-01T06") + f["time"][:].astype("timedelta64[h]")
            lat, lon = f["latitude"][:], f["longitude"][:]
            iy = np.where(np.isin(lat, LAT))[0]
            ix = np.where((lon >= LON[0]) & (lon <= LON[1]))[0]
            it = np.searchsorted(t, times.astype("datetime64[h]"))
            if not np.array_equal(t[it], times.astype("datetime64[h]")):
                raise ValueError(f"reforecast {m} is missing test timesteps")
            data = f["tp"][it[0]:it[-1] + 1, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]
            members.append(data[it - it[0]])
    return np.mean(members, axis=0)


def load_generator(path, input_shape):
    """Load the full saved model; if it was saved by an incompatible Keras version, rebuild the
    architecture from Network.py and load just the weights."""
    from tensorflow.keras.models import load_model   # imported late: TF start-up is slow
    try:
        return load_model(path, compile=False)
    except (TypeError, ValueError) as err:
        print(f"load_model failed ({type(err).__name__}); rebuilding from Network.py and loading weights")
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from Network import Generator
        model = Generator(tuple(input_shape)).generator()
        model.load_weights(path)
        return model


# ----------------------------------------------------------------------------- metrics

def classify(mm, thresholds):
    """Same binning as pd.cut(bins=[-, q50, q75, q95, +]) in classifying_GEFS_reanalysis.ipynb."""
    return np.searchsorted(thresholds, mm, side="left")


def class_scores(y_true, y_pred):
    yt, yp = y_true.ravel(), y_pred.ravel()
    heavy_t, heavy_p = yt == 3, yp == 3
    hits = np.sum(heavy_t & heavy_p)
    misses = np.sum(heavy_t & ~heavy_p)
    false_alarms = np.sum(~heavy_t & heavy_p)
    return {
        "accuracy": float(np.mean(yt == yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
        "heavy_POD": float(hits / max(hits + misses, 1)),
        "heavy_FAR": float(false_alarms / max(hits + false_alarms, 1)),
        "heavy_CSI": float(hits / max(hits + misses + false_alarms, 1)),
    }


def fss(fcst, obs, threshold, window):
    """Fractions Skill Score pooled over all timesteps (Roberts & Lean 2008). 1 = perfect."""
    f = (fcst >= threshold).astype(np.float32)
    o = (obs >= threshold).astype(np.float32)
    if window > 1:
        f = nd.uniform_filter(f, size=(1, window, window), mode="constant")
        o = nd.uniform_filter(o, size=(1, window, window), mode="constant")
    ref = np.sum(f ** 2) + np.sum(o ** 2)
    return float("nan") if ref == 0 else float(1 - np.sum((f - o) ** 2) / ref)


def regression_scores(fcst, obs):
    d = fcst.astype(np.float64) - obs
    out = {
        "RMSE_mm": float(np.sqrt(np.mean(d ** 2))),
        "MAE_mm": float(np.mean(np.abs(d))),
        "bias_mm": float(np.mean(d)),
        "pearson_r": float(np.corrcoef(fcst.ravel(), obs.ravel())[0, 1]),
    }
    for thr in FSS_THRESHOLDS_MM:
        for w in FSS_WINDOWS_PX:
            out[f"FSS_{thr:g}mm_{w}px"] = fss(fcst, obs, thr, w)
    return out


# ----------------------------------------------------------------------------- plots

def plot_confusion(cm, path):
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(4), [c.split()[0] for c in CLASS_NAMES])
    ax.set_yticks(range(4), CLASS_NAMES)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title("Test confusion matrix (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


COARSE_LAT = np.array(LAT)
COARSE_LON = np.arange(LON[0], LON[1] + 0.01, 0.25)
FINE_LAT = nd.zoom(COARSE_LAT, ZOOM, order=1)   # same 96x132 grid as the notebook
FINE_LON = nd.zoom(COARSE_LON, ZOOM, order=1)


def pick_cases(truth_hr, times, requested=None):
    """
    Timesteps to map. With `requested` (ISO strings), use those. Otherwise pick, among wet steps
    (domain-mean rain > 0.1 mm), the wettest one plus the 95th- and 75th-percentile ones, so the
    figure shows an extreme, a heavy and a typical rainy situation.
    """
    if requested:
        hours = times.astype("datetime64[h]")
        cases = []
        for s in requested:
            k = np.where(hours == np.datetime64(s, "h"))[0]
            if len(k) == 0:
                raise ValueError(f"{s} is not a test timestep ({TEST[0]} .. {TEST[1]}, every 6 h)")
            cases.append((int(k[0]), "requested"))
        return cases
    dm = truth_hr.mean(axis=(1, 2))
    wet = np.where(dm > 0.1)[0]
    order = wet[np.argsort(dm[wet])]
    n = len(order) - 1
    return [(int(order[-1]), "wettest"), (int(order[int(0.95 * n)]), "heavy (95th pct)"),
            (int(order[int(0.75 * n)]), "typical wet (75th pct)")]


def _corr(a, b):
    a, b = a.ravel(), b.ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def plot_spatial_comparison(coarse, model, truth, times, cases, path, model_label="Model"):
    """
    One row per case (plus a final row with the test-period mean), four maps per row:
      1. GEFS reforecast ensemble mean on its coarse 8x11 grid (what the model is given)
      2. model output on the 96x132 grid
      3. reanalysis truth on the 96x132 grid
      4. model - truth (green = too wet, brown = too dry)
    Panels 1-3 share one colour scale per row, so intensities are directly comparable.
    Titles give the spatial correlation r with the truth: the closer to 1, the better the pattern.
    """
    rows = cases + [(None, "test-period mean")]
    fig, axes = plt.subplots(len(rows), 4, figsize=(18, 3.5 * len(rows)), constrained_layout=True)
    for r, (k, label) in enumerate(rows):
        pick = (lambda a: a.mean(axis=0)) if k is None else (lambda a: a[k])
        c, m, t = pick(coarse), pick(model), pick(truth)
        when = "2016-12-31 .. 2019-12-31" if k is None else np.datetime_as_string(times[k], unit="h")

        vmax = float(max(np.percentile(t, 99.5), c.max(), 0.5))
        rain = dict(cmap="Blues", vmin=0, vmax=vmax, shading="nearest")
        axes[r, 0].pcolormesh(COARSE_LON, COARSE_LAT, c, **rain)
        axes[r, 1].pcolormesh(FINE_LON, FINE_LAT, m, **rain)
        im = axes[r, 2].pcolormesh(FINE_LON, FINE_LAT, t, **rain)

        d = m - t
        lim = float(max(np.percentile(np.abs(d), 99), 0.1))
        im_d = axes[r, 3].pcolormesh(FINE_LON, FINE_LAT, d, cmap="BrBG", vmin=-lim, vmax=lim, shading="nearest")

        r_coarse = _corr(upsample(c[None])[0], t)
        axes[r, 0].set_title(f"Reforecast ens. mean (input, 8×11)\nr vs truth {r_coarse:.2f}", fontsize=10)
        axes[r, 1].set_title(f"{model_label} (96×132)\nr {_corr(m, t):.2f} · MAE {np.abs(d).mean():.2f} mm", fontsize=10)
        axes[r, 2].set_title(f"Reanalysis truth (96×132)\nmean {t.mean():.2f} mm", fontsize=10)
        axes[r, 3].set_title(f"{model_label} − truth\nbias {d.mean():+.2f} mm", fontsize=10)
        axes[r, 0].set_ylabel(f"{label}\n{when}\n\nlatitude", fontsize=10)
        for ax in axes[r]:
            ax.set_aspect("equal")
            ax.tick_params(labelsize=8)
            ax.grid(color="0.5", lw=0.3, alpha=0.4)
        fig.colorbar(im, ax=axes[r, :3], label="mm / 6 h", extend="max", shrink=0.9)
        fig.colorbar(im_d, ax=axes[r, 3], label="mm / 6 h", extend="both", shrink=0.9)
    for ax in axes[-1]:
        ax.set_xlabel("longitude", fontsize=10)
    fig.suptitle("Spatial patterns: coarse input → model downscaling vs reanalysis truth\n"
                 "(truth is the 8×11 reanalysis bilinearly interpolated to 96×132)", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to the trained .h5 generator")
    ap.add_argument("--target-passes", type=int, default=1,
                    help="how many times log+MinMax was stacked on y_hr_train (see module docstring)")
    ap.add_argument("--out", default=os.path.join(ROOT, "model", "results"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--map-times", nargs="+", metavar="YYYY-MM-DDTHH",
                    help="test timesteps to map in spatial_comparison.png (default: wettest, 95th and "
                         "75th percentile wet steps)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # --- truth in mm, from raw data
    tp = load_reanalysis()
    tp_train = tp.sel(time=slice(*TRAIN)).values
    tp_test = tp.sel(time=slice(*TEST))
    times = tp_test.time.values
    truth_coarse = tp_test.values                       # (N, 8, 11) mm
    truth_hr = upsample(truth_coarse)                   # (N, 96, 132) mm
    log_min, log_max = train_log_range(tp_train)
    q = np.quantile(tp_train, [0.5, 0.75, 0.95])        # class edges in mm (quantiles survive monotonic scaling)

    y_class = np.load(os.path.join(POST, "y_class_test.npy"))[..., 0].astype(int)
    agree = np.mean(classify(truth_coarse, q) == y_class)
    print(f"test steps: {len(times)} | class edges (mm/6h): {np.round(q, 3).tolist()} "
          f"| class labels rebuilt from raw match y_class_test.npy on {agree:.2%} of cells")

    # --- model predictions
    X = np.load(os.path.join(POST, "X_test_ensemble.npy"))
    model = load_generator(args.model, X.shape[1:])
    if len(X) != len(times):
        raise ValueError(f"X_test has {len(X)} steps but the test period has {len(times)}")
    probs, rain_scaled = model.predict(X, batch_size=args.batch_size, verbose=1)
    pred_class = probs.argmax(-1)
    pred_hr = to_mm(rain_scaled[..., 0], log_min, log_max, args.target_passes)

    # --- baselines
    ens_mean = load_forecast_ensemble_mean(times)       # (N, 8, 11) mm
    base_hr = np.clip(upsample(ens_mean), 0, None)
    base_class = classify(ens_mean, q)

    # --- scores
    results = {
        "model_file": os.path.abspath(args.model),
        "target_passes": args.target_passes,
        "n_test_steps": int(len(times)),
        "classification": {
            "model": class_scores(y_class, pred_class),
            "baseline_always_class0": class_scores(y_class, np.zeros_like(y_class)),
            "baseline_ensemble_mean_binned": class_scores(y_class, base_class),
        },
        "downscaling": {
            "model": regression_scores(pred_hr, truth_hr),
            "baseline_bilinear_ensemble_mean": regression_scores(base_hr, truth_hr),
        },
        "rain_mm_mean": {"truth": float(truth_hr.mean()), "model": float(pred_hr.mean()),
                         "baseline": float(base_hr.mean())},
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    cm = confusion_matrix(y_class.ravel(), pred_class.ravel(), labels=[0, 1, 2, 3])
    plot_confusion(cm, os.path.join(args.out, "confusion_matrix.png"))
    plot_spatial_comparison(ens_mean, pred_hr, truth_hr, times, pick_cases(truth_hr, times, args.map_times),
                            os.path.join(args.out, "spatial_comparison.png"))

    # --- report
    print("\n=== Classification head (8x11, 4 classes) ===")
    print(classification_report(y_class.ravel(), pred_class.ravel(), labels=[0, 1, 2, 3],
                                target_names=CLASS_NAMES, digits=3, zero_division=0))
    c = results["classification"]
    print(f"{'':34s}{'model':>10s}{'always-0':>10s}{'ens-mean':>10s}")
    for key in c["model"]:
        print(f"{key:34s}{c['model'][key]:10.3f}{c['baseline_always_class0'][key]:10.3f}"
              f"{c['baseline_ensemble_mean_binned'][key]:10.3f}")

    print("\n=== Downscaling head (96x132, mm per 6 h) ===")
    d = results["downscaling"]
    print(f"{'':34s}{'model':>10s}{'bilinear':>10s}")
    for key in d["model"]:
        print(f"{key:34s}{d['model'][key]:10.3f}{d['baseline_bilinear_ensemble_mean'][key]:10.3f}")
    m = results["rain_mm_mean"]
    print(f"\nmean rain mm/6h  truth {m['truth']:.3f} | model {m['model']:.3f} | baseline {m['baseline']:.3f}")
    print(f"\nsaved: {args.out}/metrics.json, confusion_matrix.png, spatial_comparison.png")


if __name__ == "__main__":
    main()
