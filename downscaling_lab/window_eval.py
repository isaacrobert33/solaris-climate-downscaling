"""
Is val_loss < train_eval_loss an effect of how many years are scored, or of which years?

Scores saved runs on every contiguous 2- and 3-calendar-year window of the training years (2000-2013),
exactly the way Keras scores validation: fixed weights, inference mode, unshuffled batches of consecutive
steps, the run's own rain loss, mean over batches. Validation (2014-2016) and test (2017-2019) are scored
the same way, whole and in 2-year windows.

Two references with nothing fitted to the training years show how hard each period is by itself:
    dry        always predicts zero rain (its MAE is the mean scaled rain)
    bilinear   raw GEFS ensemble-mean rain, bilinearly upsampled and scaled like the targets

Per-batch losses go to window_eval/batches_<name>.csv, window means to window_eval/windows.csv.

Usage (from the repo root):
    python downscaling_lab/window_eval.py --references
    python downscaling_lab/window_eval.py --run downscaling_lab/runs/unet_convlstm/bi_kt3     # one per process
    python downscaling_lab/window_eval.py --summary
"""
import argparse
import csv
import glob
import json
import os

import h5py
import numpy as np

import architectures
import dataio
from device import CHOICES as DEVICE_CHOICES, HELP as DEVICE_HELP, select_device
from evaluate import ref

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "window_eval")
SPLITS = ("train", "val", "test")
BATCH = 32


def windows(n_years):
    """[(split, first year, last year)]: every contiguous window of n_years calendar years inside a split.
    The splits change over within hours of 1 January (2014, 2017), so calendar years fit them."""
    spans = {"train": (2000, 2013), "val": (2014, 2016), "test": (2017, 2019)}
    return [(s, y, y + n_years - 1) for s, (a, b) in spans.items() for y in range(a, b - n_years + 2)]


def batch_years(split, bs):
    """Calendar year of the middle step of each consecutive batch."""
    t = dataio.split_times(split)
    mid = [t[(i + min(i + bs, len(t))) // 2] for i in range(0, len(t), bs)]
    return np.array(mid).astype("datetime64[Y]").astype(int) + 1970


def score_run(run, data, checkpoint, device_arg):
    """{split: (n_batches,) rain loss} for one run."""
    import tensorflow as tf
    import keras
    from losses import rain_loss
    cfg = json.load(open(os.path.join(run, "config.json")))
    spec = architectures.get(cfg["arch"])
    tr, temporal = cfg["training"], bool(cfg.get("temporal", spec.temporal))
    device = select_device(device_arg, temporal)
    loss = rain_loss(tr["fss_weight"], tr.get("fss_mask", 3), tr.get("fss_cutoff", 0.5), tr.get("heavy_weight", 0.0))
    out = {}
    with tf.device(device):
        model = keras.models.load_model(os.path.join(run, f"{checkpoint}.keras"), compile=False)
        step = tf.function(lambda x, y: loss(y, model(x, training=False)["rain"]), reduce_retracing=True)
        for s in SPLITS:
            d = dict(data[s])
            if dataio.uses_calendar(model):
                dataio.add_calendar(d, s)
            b = dataio.Batches(d, tr["batch_size"], temporal, int(cfg["hparams"].get("time_window", 1)), ("rain",),
                               False, sequence_output=bool(cfg.get("sequence_output", False)))
            out[s] = np.array([float(step(x, y["rain"])) for x, y in (b[i] for i in range(len(b)))])
    return out, cfg


def forecast_ensemble_mean(times):
    """ref.load_forecast_ensemble_mean, but tolerant of the 3 days that some members lack in the training
    years (2004-10-17, 2006-09-15, 2012-05-17): those steps are interpolated linearly in time."""
    want = times.astype("datetime64[h]").astype(np.int64)
    members = []
    for m in ["c00", "p01", "p02", "p03", "p04"]:
        with h5py.File(os.path.join(ref.RAW, f"GEFSv12-Reforecast_apcp_{m}.nc"), "r") as f:
            t = (np.datetime64("2000-01-01T06") + f["time"][:].astype("timedelta64[h]")).astype(np.int64)
            lat, lon = f["latitude"][:], f["longitude"][:]
            iy = np.where(np.isin(lat, ref.LAT))[0]
            ix = np.where((lon >= ref.LON[0]) & (lon <= ref.LON[1]))[0]
            tp = f["tp"][:, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]
        hi = np.clip(np.searchsorted(t, want), 1, len(t) - 1)
        w = ((want - t[hi - 1]) / (t[hi] - t[hi - 1]))[:, None, None]
        members.append((1 - w) * tp[hi - 1] + w * tp[hi])
    return np.mean(members, axis=0)


def score_references(data, bs):
    import tensorflow as tf
    select_device("cpu")
    from losses import rain_loss
    loss = rain_loss()
    tp_train = ref.load_reanalysis().sel(time=slice(*ref.TRAIN)).values
    lo, hi = ref.train_log_range(tp_train)
    out = {"dry": {}, "bilinear": {}}
    for s in SPLITS:
        coarse = forecast_ensemble_mean(dataio.split_times(s))
        dry, bil = [], []
        for i in range(0, len(coarse), bs):
            y = np.asarray(data[s]["rain"][i:i + bs], np.float32)
            mm = np.clip(ref.upsample(coarse[i:i + bs]), 0, None)
            p = ((np.log10(mm + 1) - lo) / (hi - lo)).astype(np.float32)[..., None]
            dry.append(float(loss(tf.constant(y), tf.zeros_like(y))))
            bil.append(float(loss(tf.constant(y), tf.constant(p))))
        out["dry"][s], out["bilinear"][s] = np.array(dry), np.array(bil)
    return out


def save_batches(name, sc, years):
    with open(os.path.join(OUT, f"batches_{name.replace('/', '__')}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "batch", "year", "rain_loss"])
        w.writerows((s, i, years[s][i], v) for s in SPLITS for i, v in enumerate(sc[s]))


def summarise():
    """Average the saved per-batch losses over every window -> windows.csv, and print the comparison."""
    scores, years = {}, {}
    for path in sorted(glob.glob(os.path.join(OUT, "batches_*.csv"))):
        name = os.path.basename(path)[len("batches_"):-len(".csv")].replace("__", "/")
        rows = list(csv.DictReader(open(path)))
        scores[name] = {s: np.array([float(r["rain_loss"]) for r in rows if r["split"] == s]) for s in SPLITS}
        years = {s: np.array([int(r["year"]) for r in rows if r["split"] == s]) for s in SPLITS}
    rows = []
    for n in (1, 2, 3, 14):
        for s, a, b in windows(n):
            m = (years[s] >= a) & (years[s] <= b)
            rows.append({"years": n, "split": s, "window": f"{a}-{b}", "batches": int(m.sum()),
                         **{k: round(float(v[s][m].mean()), 5) for k, v in scores.items()}})
    with open(os.path.join(OUT, "windows.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for n in (2, 3):
        print(f"\n{n}-year windows: training windows vs validation and test")
        for k in scores:
            tr, va, te = (np.array([r[k] for r in rows if r["years"] == n and r["split"] == s]) for s in SPLITS)
            show = lambda x: ", ".join(f"{v:.4f} (below {np.sum(tr > v)}/{len(tr)})" for v in x)  # noqa: E731
            print(f"  {k:36s} train mean {tr.mean():.4f}  range {tr.min():.4f}-{tr.max():.4f}  | val {show(va)}"
                  f"  | test {show(te)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--run", help="score one run folder (one per process: the device is fixed at start-up)")
    what.add_argument("--references", action="store_true", help="score the dry and bilinear references")
    what.add_argument("--summary", action="store_true", help="average everything scored so far over the windows")
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--device", choices=DEVICE_CHOICES, default="auto", help=DEVICE_HELP)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.summary:
        return summarise()

    data = {s: dataio.load_split(s) for s in SPLITS}
    years = {s: batch_years(s, BATCH) for s in SPLITS}
    if args.references:
        for name, sc in score_references(data, BATCH).items():
            save_batches(name, sc, years)
        return
    run = os.path.normpath(args.run)
    name = "/".join(run.split(os.sep)[-2:])
    sc, cfg = score_run(run, data, args.checkpoint, args.device)
    if cfg["training"]["batch_size"] != BATCH:
        raise ValueError(f"{name}: windows assume batch size {BATCH}")
    save_batches(name, sc, years)
    # agreement with the logged best val_loss shows this scoring is the one used in training
    # (multi-task runs log rain + class loss there; compare those with val_rain_loss in history.csv)
    print(f"{name}: val {sc['val'].mean():.5f}, logged best val_loss {cfg.get('best_val_loss')}")


if __name__ == "__main__":
    main()
