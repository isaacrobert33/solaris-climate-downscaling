"""
Wind task: downscale MIROC-ES2H daily-mean near-surface wind speed (sfcWind, ~1.4 deg) to the ERA5 0.25 deg
grid over Africa (293 x 281), with MIROC tas and hurs as supporting inputs.

This module holds everything specific to wind. None of the precipitation processing is used: no log10, no
MinMax range, no rain classes, no FSS loss, no cap at the training maximum, no interpolated "truth".

Why the model is not trained on same-date MIROC -> ERA5 pairs
    MIROC-ES2H historical is a free-running climate simulation. Its weather on a date is unrelated to the real
    weather on that date: with the seasonal cycle removed, daily MIROC and ERA5 wind correlate at r = 0.005
    (1990-2009), the same as when one is shifted by a year. Trained on such pairs a model can only learn a
    smooth seasonal climatology. So the lab uses "perfect prognosis", the usual set-up for climate models:
        train   ERA5 wind averaged to the coarse grid  -> ERA5 wind at 0.25 deg   (same real day)
        apply   MIROC wind, bias-corrected to look like the coarse ERA5 wind -> 0.25 deg
    tas and hurs exist only for MIROC, so they enter as 31-day running means in training and application alike:
    their slowly varying seasonal state is shared with ERA5, their day-to-day weather is not.

What the networks predict (residual learning)
    wind is normalised per grid cell, z = (wind - mean) / std, at both resolutions. The target is the part of the
    fine z that bilinear interpolation of the coarse z misses, divided by its typical size (resid_scale):
        wind_fine = mean_fine + std_fine * (bilinear(z_coarse) + resid_scale * network output)
    The fine mean and std carry the fixed effects of mountains and coasts; the network adds the daily detail.
    A loss of 1 is what interpolation alone (output 0) scores on the training years; below 1 beats it.

Grids
    fine canvas  300 x 288 = the 293 x 281 ERA5 grid + a few padding pixels (zero weight in the loss, cropped
                 from every output), so that it divides by the pooling factors 2, 2, 3 of the architectures
    coarse grid  50 x 48 nodes, corner-aligned with the canvas (as FixedBilinear expects), 1.53 deg apart

Prepare the data once (from the repo root):
    python downscaling_lab/wind.py
    python downscaling_lab/wind.py --fold 3        # data of one cross-validation fold; cross_validate_wind.py does this
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import dataio

RAW = os.path.join(dataio.ROOT, "raw_data")
ERA5 = os.path.join(RAW, "era5", "era5_sfcWind_daily_af.nc")
MIROC = os.path.join(RAW, "miroc-es2h", "{}_historical_Africa.nc")
POST = os.path.join(dataio.POST, "wind")                         # use_fold() points this and SPLITS at a fold

# whole calendar years; training starts in 1979, when satellite data make ERA5 more reliable
SPLITS = {"train": ("1979-01-01", "2004-12-31"), "val": ("2005-01-01", "2009-12-31"),
          "test": ("2010-01-01", "2014-12-31")}
# cross-validation: six blocks of six whole years. Fold k is tested on block k and trained on the other 30 years,
# "all" trains on the 36 years. Neither has validation years: the number of epochs is fixed beforehand.
CV_YEARS, CV_BLOCK = (1979, 2014), 6
FOLDS = [str(k) for k in range(1, 7)]
FOLD = None                                                      # None = the single split above
ERA5_HW, HR_HW, LR_HW = (293, 281), (300, 288), (50, 48)
PAD = (3, 3)                                                     # canvas pixels before the first ERA5 row / column
CROP = (slice(PAD[0], PAD[0] + ERA5_HW[0]), slice(PAD[1], PAD[1] + ERA5_HW[1]))
CHANNELS = ["sfcWind", "tas", "hurs", "lat", "lon"]
SUPPORT_DAYS = 31                                                # running mean of tas and hurs
QUANTILES = np.concatenate([[0.002, 0.005], np.linspace(0.01, 0.99, 99), [0.995, 0.998]])

# architecture settings whose rain defaults do not fit this grid
HP = {"unet3d_coarse": {"work_factor": 6}}
UNSUPPORTED = {"srresnet_multitask": "Network.py is hard-wired to x12 upsampling and a rain-class head"}


# ----------------------------------------------------------------------------------------------- folds

def fold_splits(fold):
    """{"train": [(first day, last day), ...], "test": [...]} of a fold ("1".."6"), or of "all" (no test)."""
    days = lambda a, b: (f"{a}-01-01", f"{b}-12-31")  # noqa: E731
    y0, y1 = CV_YEARS
    if fold == "all":
        return {"train": [days(y0, y1)]}
    a = y0 + (FOLDS.index(fold)) * CV_BLOCK
    b = a + CV_BLOCK - 1
    return {"train": [days(p, q) for p, q in ((y0, a - 1), (b + 1, y1)) if p <= q], "test": [days(a, b)]}


def fold_dir(fold):
    return os.path.join(dataio.POST, "wind_cv", "all" if fold == "all" else f"fold{fold}")


def use_fold(fold):
    """Make every function here read and write the data of this fold; None = the single split."""
    global FOLD, POST, SPLITS
    if fold == FOLD:
        return
    if fold is None:
        raise ValueError("the single split cannot be selected after a fold in the same process")
    if fold not in (*FOLDS, "all"):
        raise ValueError(f"unknown fold {fold!r}; choose from {FOLDS} or 'all'")
    FOLD, POST, SPLITS = fold, fold_dir(fold), fold_splits(fold)


def progress(it, desc):
    """Progress bar on a terminal, silent when the output goes to a file."""
    from tqdm import tqdm
    return tqdm(it, desc=desc, disable=not sys.stderr.isatty(), dynamic_ncols=True)


# ----------------------------------------------------------------------------------------------- grids

def _axis(n_lr, n_canvas, n_real, pad):
    """Coarse node positions in ERA5 pixel units, clipped to the ERA5 domain, and the node spacing."""
    step = (n_canvas - 1) / (n_lr - 1)
    return np.clip(np.arange(n_lr) * step - pad, 0, n_real - 1), step


def coarsen_matrix(axis, cell_weight=None):
    """(n_lr, n_real) box-average weights: each node averages the ERA5 pixels within half a node spacing,
    by overlap (x cos(lat) for rows, i.e. by area)."""
    pos, step = _axis(LR_HW[axis], HR_HW[axis], ERA5_HW[axis], PAD[axis])
    k = np.arange(ERA5_HW[axis])
    overlap = np.minimum(pos[:, None] + step / 2, k + 0.5) - np.maximum(pos[:, None] - step / 2, k - 0.5)
    M = np.clip(overlap, 0, None)
    if cell_weight is not None:
        M = M * cell_weight
    return (M / M.sum(1, keepdims=True)).astype(np.float32)


def interp_matrix(src, dst):
    """(len(dst), len(src)) linear interpolation weights; src ascending and covering dst."""
    if dst.min() < src[0] or dst.max() > src[-1]:
        raise ValueError("target coordinates lie outside the source grid")
    i = np.clip(np.searchsorted(src, dst, side="right") - 1, 0, len(src) - 2)
    w = (dst - src[i]) / (src[i + 1] - src[i])
    M = np.zeros((len(dst), len(src)), np.float32)
    M[np.arange(len(dst)), i] = 1 - w
    M[np.arange(len(dst)), i + 1] += w
    return M


def regrid(x, A, B):
    """rows A, columns B applied to (N, h, w)."""
    with np.errstate(all="ignore"):       # numpy + Accelerate on macOS raises spurious floating-point warnings here
        out = np.matmul(np.matmul(A, x), B.T)
    if not np.isfinite(out).all():
        raise ValueError("regridding produced non-finite values")
    return out


def bilinear_to_canvas(x):
    """(N, 50, 48) -> (N, 300, 288), the same interpolation as the models' FixedBilinear layer."""
    from architectures.unet3d import FixedBilinear
    m = FixedBilinear._matrix
    return regrid(x.astype(np.float32), m(HR_HW[0], LR_HW[0]), m(HR_HW[1], LR_HW[1]))


# ------------------------------------------------------------------------------------- bias correction

def months(times):
    return times.astype("datetime64[M]").astype(int) % 12 + 1


def fit_quantiles(x, times):
    """(12, Q, h, w) quantiles per calendar month, from that month and its two neighbours."""
    mon = months(times)
    return np.stack([np.quantile(x[np.isin(mon, [(m - 2) % 12 + 1, m, m % 12 + 1])], QUANTILES, axis=0)
                     for m in range(1, 13)]).astype(np.float32)


def quantile_map(x, times, q_model, q_obs):
    """Empirical quantile mapping of x (N, h, w) per grid cell and month. Beyond the outer quantiles the
    correction of the outermost quantile is added, so new extremes stay extremes. Result is >= 0 m/s."""
    out, mon = np.empty_like(x), months(times)
    for m in range(1, 13):
        sel = np.flatnonzero(mon == m)
        for i, j in np.ndindex(x.shape[1:]):
            qm = q_model[m - 1, :, i, j]
            v = x[sel, i, j]
            out[sel, i, j] = v + np.interp(v, qm, q_obs[m - 1, :, i, j] - qm)
    return np.maximum(out, 0)


# ----------------------------------------------------------------------------------------- preparation

def _open(path, var, units):
    import xarray as xr
    da = xr.open_dataset(path)[var]
    if da.attrs.get("units") not in units:
        raise ValueError(f"{path}: {var} is in {da.attrs.get('units')!r}, expected one of {units}")
    step = np.diff(da.time.values.astype("datetime64[D]")).astype(int)
    if (step != 1).any():
        raise ValueError(f"{path}: the daily time axis has gaps or duplicates")
    return da


def _chunks(n, size=512):
    return [slice(s, min(s + size, n)) for s in range(0, n, size)]


def _checked(x, lo, hi, what):
    if not np.isfinite(x).all() or x.min() < lo or x.max() > hi:
        raise ValueError(f"{what}: missing values or values outside the plausible range [{lo}, {hi}]")
    return x


def _mask(times, split):
    ranges = SPLITS[split] if isinstance(SPLITS[split], list) else [SPLITS[split]]
    return np.any([(times >= np.datetime64(a)) & (times <= np.datetime64(b)) for a, b in ranges], axis=0)


def running_mean(x, n):
    """Centred n-step mean along time; shorter windows at the two ends."""
    c = np.concatenate([np.zeros((1, *x.shape[1:])), np.cumsum(x, axis=0, dtype=np.float64)])
    i = np.arange(len(x))
    a, b = np.maximum(i - n // 2, 0), np.minimum(i + n // 2 + 1, len(x))
    return ((c[b] - c[a]) / (b - a)[:, None, None]).astype(np.float32)


def prepare():
    """Raw NetCDF -> postprocessed_data/wind/ (or wind_cv/<fold>/): normalised inputs and targets. All statistics
    (bias correction, means, standard deviations) come from the training years only."""
    os.makedirs(POST, exist_ok=True)
    meta = os.path.join(POST, "meta.json")                       # written last: its presence means "complete"
    if os.path.exists(meta):
        os.remove(meta)
    t0 = time.time()
    say = lambda s: print(f"[{time.time() - t0:5.0f} s] {s}", flush=True)  # noqa: E731

    era = _open(ERA5, "sfcWind", ("m/s", "m s-1"))
    used = np.any([_mask(era.time.values.astype("datetime64[D]"), s) for s in SPLITS], axis=0)
    era = era.isel(time=slice(int(np.argmax(used)), len(used) - int(np.argmax(used[::-1]))))
    lat, lon = era.lat.values, era.lon.values
    if era.shape[1:] != ERA5_HW or lat[0] < lat[-1]:
        raise ValueError("unexpected ERA5 grid")
    t_era = era.time.values.astype("datetime64[D]")
    A, B = coarsen_matrix(0, np.cos(np.deg2rad(lat))), coarsen_matrix(1)

    # pass 1: coarse ERA5 wind, and per-pixel mean / standard deviation of the target over the training years
    lr = np.empty((len(t_era), *LR_HW), np.float32)
    tr = _mask(t_era, "train")
    s1, s2 = np.zeros(ERA5_HW), np.zeros(ERA5_HW)
    for c in progress(_chunks(len(t_era)), "ERA5: coarse grid and statistics"):
        y = _checked(era[c].values, 0, 80, "ERA5 sfcWind")
        lr[c] = regrid(y, A, B)
        yt = y[tr[c]].astype(np.float64)
        s1 += yt.sum(0)
        s2 += (yt ** 2).sum(0)
    mu = s1 / tr.sum()
    sd = np.sqrt(s2 / tr.sum() - mu ** 2)
    say(f"ERA5 {t_era[0]}..{t_era[-1]} averaged to {LR_HW}; target statistics from {tr.sum()} training days")

    # pass 2: normalised residual targets on the padded canvas (float16: rounding error < 0.01 m/s)
    lr_mu, lr_sd = lr[tr].mean(0), lr[tr].std(0)

    def residual(i):
        base = bilinear_to_canvas((lr[i] - lr_mu) / lr_sd)[:, CROP[0], CROP[1]]
        return (era[i].values - mu) / sd - base
    w = np.cos(np.deg2rad(lat))[:, None] * sd ** 2
    sample = residual(np.flatnonzero(tr)[::20])
    resid_scale = float(np.sqrt((w * (sample ** 2).mean(0)).sum() / w.sum()))
    pad = [(PAD[k], HR_HW[k] - ERA5_HW[k] - PAD[k]) for k in (0, 1)]
    files = {s: np.lib.format.open_memmap(os.path.join(POST, f"y_{s}.npy"), "w+", np.float16,
                                         (int(_mask(t_era, s).sum()), *HR_HW, 1)) for s in SPLITS}
    for s, f in files.items():
        days = np.flatnonzero(_mask(t_era, s))                   # training years may have a gap
        for c in progress(_chunks(len(f)), f"targets: {s} years"):
            y = residual(days[c]) / resid_scale
            f[c] = np.pad(y, [(0, 0), *pad], mode="edge")[..., None]
        f.flush()
        np.save(os.path.join(POST, f"time_{s}.npy"), t_era[_mask(t_era, s)])
    say(f"residual 0.25 deg targets written (scale {resid_scale:.3f})")

    # MIROC, every year of the file, on the coarse nodes
    node_lat = np.interp(_axis(LR_HW[0], HR_HW[0], ERA5_HW[0], PAD[0])[0], np.arange(ERA5_HW[0]), lat)
    node_lon = np.interp(_axis(LR_HW[1], HR_HW[1], ERA5_HW[1], PAD[1])[0], np.arange(ERA5_HW[1]), lon)
    spec = {"sfcWind": (("m s-1", "m/s"), 0, 80), "tas": (("K",), 180, 340), "hurs": (("%",), 0, 200)}
    gcm = {}
    for v, (units, lo, hi) in spec.items():
        da = _open(MIROC.format(v), v, units)
        t_gcm = da.time.values.astype("datetime64[D]")
        Ai, Bi = interp_matrix(da.lat.values, node_lat), interp_matrix(da.lon.values, node_lon)
        x = np.concatenate([regrid(_checked(da[c].values, lo, hi, f"MIROC {v}"), Ai, Bi)
                            for c in _chunks(len(t_gcm), 4096)])
        if gcm and len(x) != len(gcm["sfcWind"]):
            raise ValueError("the MIROC files cover different periods")
        gcm[v] = np.clip(x, 0, 100) if v == "hurs" else x       # hurs is slightly supersaturated on some days
    say(f"MIROC {t_gcm[0]}..{t_gcm[-1]} interpolated to the coarse nodes")

    gtr = _mask(t_gcm, "train")
    raw_wind = gcm["sfcWind"]
    q_gcm, q_era = fit_quantiles(raw_wind[gtr], t_gcm[gtr]), fit_quantiles(lr[tr], t_era[tr])
    # running means and quantiles above used the whole series; a fold only needs MIROC for its own years
    keep = _mask(t_gcm, "test") if "test" in SPLITS and FOLD else np.ones(len(t_gcm), bool)
    wind = quantile_map(raw_wind[keep], t_gcm[keep], q_gcm, q_era)
    say("MIROC wind bias-corrected (quantile mapping per cell and month, fitted on the training years)")

    static = np.stack(np.meshgrid(node_lat / 40, (node_lon - 17) / 40, indexing="ij"), -1).astype(np.float32)
    support = []
    for v in ("tas", "hurs"):
        x = running_mean(gcm[v], SUPPORT_DAYS)
        support.append((x - x[gtr].mean(0)) / x[gtr].std(0))

    def stack(w, sup):
        return np.concatenate([np.stack([(w - lr_mu) / lr_sd, *sup], -1),
                               np.broadcast_to(static, (len(w), *static.shape))], -1).astype(np.float32)
    for s in SPLITS:
        m = _mask(t_gcm, s)
        if not np.array_equal(t_gcm[m], t_era[_mask(t_era, s)]):
            raise ValueError(f"{s}: MIROC and ERA5 dates differ")
        np.save(os.path.join(POST, f"X_{s}.npy"), stack(lr[_mask(t_era, s)], [x[m] for x in support]))
    # 165 years: only the channels that vary in time, as float16; load_miroc adds lat and lon back
    np.save(os.path.join(POST, "X_miroc.npy"),
            np.stack([(wind - lr_mu) / lr_sd, *[x[keep] for x in support]], -1).astype(np.float16))
    np.save(os.path.join(POST, "miroc_raw_wind.npy"), raw_wind[keep].astype(np.float16))
    np.save(os.path.join(POST, "time_miroc.npy"), t_gcm[keep])
    np.savez(os.path.join(POST, "stats.npz"), mu=mu, sd=sd, lat=lat, lon=lon, lr_mu=lr_mu, lr_sd=lr_sd, static=static,
             resid_scale=resid_scale)
    with open(meta, "w") as f:
        json.dump({"splits": SPLITS, "channels": CHANNELS, "support_days": SUPPORT_DAYS}, f, indent=2)
    say(f"done -> {POST}")


# --------------------------------------------------------------------------------------------- loading

def _load(name, **kw):
    path = os.path.join(POST, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing; run: python downscaling_lab/wind.py"
                                + (f" --fold {FOLD}" if FOLD else ""))
    return np.load(path, **kw)


def stats():
    return dict(_load("stats.npz"))


def load_split(split, limit=None):
    """Same layout as dataio.load_split, plus the calendar features. The target is stored under "rain" only
    because that is the output name shared by every architecture; it holds the normalised wind residual (module docstring)."""
    d = {"X": _load(f"X_{split}.npy"), "rain": _load(f"y_{split}.npy", mmap_mode="r"),
         "cal": calendar(_load(f"time_{split}.npy"))}
    if not len(d["X"]) == len(d["rain"]) == len(d["cal"]):
        raise ValueError(f"{split}: inputs, targets and dates have different lengths")
    return {k: v[:limit] for k, v in d.items()} if limit else d


def load_miroc(start, end):
    """Bias-corrected model inputs X, raw coarse wind (m/s) and dates of MIROC between two dates (inclusive)."""
    t = _load("time_miroc.npy")
    i = np.flatnonzero((t >= np.datetime64(start, "D")) & (t <= np.datetime64(end, "D")))
    if not len(i):
        raise ValueError(f"no MIROC days between {start} and {end} (available: {t[0]}..{t[-1]})")
    sel = slice(i[0], i[-1] + 1)
    x = np.asarray(_load("X_miroc.npy", mmap_mode="r")[sel], np.float32)
    static = stats()["static"]
    X = np.concatenate([x, np.broadcast_to(static, (len(x), *static.shape))], -1)
    return X, np.asarray(_load("miroc_raw_wind.npy", mmap_mode="r")[sel], np.float32), t[sel]


def calendar(times):
    return dataio.calendar_features(times.astype("datetime64[s]") + np.timedelta64(12, "h"))   # daily means, 12 UTC


def to_ms(resid, z_coarse, st):
    """Network output (N, 300, 288) + normalised coarse wind (N, 50, 48) -> m/s on the ERA5 grid, never negative."""
    z = bilinear_to_canvas(z_coarse) + np.float32(st["resid_scale"]) * resid
    return np.maximum(z[:, CROP[0], CROP[1]] * st["sd"].astype(np.float32) + st["mu"].astype(np.float32), 0)


# ------------------------------------------------------------------------------------------------ loss

def wind_loss(kind="mse"):
    """Mean squared (or absolute) error, area-weighted, on the ERA5 domain only. Targets are normalised per
    pixel, so errors are weighted by the pixel's variance (std for mae): the loss is the error in m/s up to a
    constant, and calm regions do not dominate it. mse = 1 is the score of plain interpolation."""
    import tensorflow as tf
    st = stats()
    w = np.zeros(HR_HW, np.float32)
    w[CROP] = np.cos(np.deg2rad(st["lat"]))[:, None] * st["sd"] ** (2 if kind == "mse" else 1)
    w = tf.constant((w / w.mean())[..., None])

    def loss(y_true, y_pred):
        err = tf.cast(y_true, y_pred.dtype) - y_pred
        return tf.reduce_mean(w * (tf.square(err) if kind == "mse" else tf.abs(err)))
    return loss


# ------------------------------------------------------------------------------------------ prediction

def default_checkpoint(run):
    """Runs without validation years (cross-validation) have no best epoch: their final weights are used."""
    fold = json.load(open(os.path.join(run, "config.json"))).get("training", {}).get("fold")
    return "last" if fold else "best"


def load_run(run, checkpoint="best", device="auto"):
    """-> (predictor, config, device). predictor(X, times, idx) gives m/s maps (len(idx), 293, 281).
    Also selects the data of the run's fold, so call it before stats(), load_split() or load_miroc()."""
    import architectures  # noqa: F401  (registers the custom layers)
    from device import select_device
    config = json.load(open(os.path.join(run, "config.json")))
    if config.get("task", "rain") != "wind":
        raise ValueError(f"{run} is a rain run; use evaluate.py for it")
    use_fold(config["training"].get("fold"))
    dev = select_device(device, config["temporal"])
    import keras
    import tensorflow as tf
    with tf.device(dev):
        model = keras.models.load_model(os.path.join(run, f"{checkpoint}.keras"), compile=False)
    st, T = stats(), int(config["hparams"].get("time_window", 1))
    use_cal = dataio.uses_calendar(model)

    def predictor(X, times, idx):
        with tf.device(dev):
            z = np.asarray(model.predict_on_batch(dataio.make_inputs(
                X, idx, config["temporal"], T, calendar(times) if use_cal else None))["rain"])
        if config["sequence_output"]:
            z = z[:, T // 2]                                     # the window centred on the day
        return to_ms(z[..., 0], X[idx, ..., 0], st)
    return predictor, config, dev


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", choices=[*FOLDS, "all"], help="prepare a cross-validation fold instead of the single split")
    use_fold(ap.parse_args().fold)
    prepare()
