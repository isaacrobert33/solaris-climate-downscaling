"""
Score a wind run on its test years: 2010-2014, or the held-out block of a cross-validation fold (never used for training, bias correction or normalisation).

    paired        coarse ERA5 wind -> 0.25 deg, against the real ERA5 maps of the same days: RMSE, MAE, bias, r.
                  This measures the downscaling skill itself.
    climate       MIROC -> 0.25 deg, against the ERA5 climate of the same years: mean, standard deviation, P95, P99 at
                  every pixel. MIROC days are not real days, so day-by-day errors would be meaningless here.
    support       the paired RMSE again with tas and hurs replaced by their averages: what those two add.

Baselines: "bilinear" interpolates the coarse wind. "bilinear_clim" interpolates its normalised anomaly and adds
the fine-scale training climatology back: the simple method that a network has to beat.

Writes metrics.json, maps.png and learning_curves.png to <run>/eval/; for a fold also paired_sums.npz, from which
cross_validate_wind.py computes the scores over all folds together.

Usage (from the repo root):
    python downscaling_lab/evaluate_wind.py --run downscaling_lab/runs_wind/unet2d_calendar/<run>
"""
import argparse
import json
import os

import numpy as np

import learning_curves
import wind
from device import CHOICES as DEVICE_CHOICES, HELP as DEVICE_HELP


class Paired:
    """Running sums of day-by-day scores; every average is weighted by cos(latitude)."""

    def __init__(self, lat):
        self.w = np.repeat(np.cos(np.deg2rad(lat))[:, None], wind.ERA5_HW[1], 1)
        self.w /= self.w.sum()
        self.n, self.s = 0, np.zeros((7, *wind.ERA5_HW))

    def add(self, p, o):
        p, o = p.astype(np.float64), o.astype(np.float64)
        d = p - o
        self.s += np.stack([v.sum(0) for v in (d, np.abs(d), d * d, p, o, p * p, o * o)])
        self.po = getattr(self, "po", 0) + (p * o).sum(0)
        self.n += len(p)

    def scores(self):
        d, a, d2, p, o, p2, o2 = self.s / self.n
        vp, vo = p2 - p ** 2, o2 - o ** 2
        r = (self.po / self.n - p * o) / np.sqrt(np.maximum(vp * vo, 1e-12))
        avg = lambda m: float((self.w * m).sum())  # noqa: E731
        return {"RMSE_ms": avg(d2) ** 0.5, "MAE_ms": avg(a), "bias_ms": avg(d), "temporal_r_mean": avg(r),
                "std_ratio_mean": avg(np.sqrt(np.maximum(vp, 0) / vo))}


def pooled(paths):
    """Paired scores over several folds together, from their paired_sums.npz: exactly what one evaluation of all
    their days would give (not an average of the fold scores)."""
    files = [np.load(p) for p in paths]
    out = {}
    for k in [n[2:] for n in files[0].files if n.startswith("s_")]:
        t = Paired(files[0]["lat"])
        t.n, t.s, t.po = (sum(f[a] for f in files) for a in ("n", f"s_{k}", f"po_{k}"))
        out[k] = t.scores()
    return out, int(sum(f["n"] for f in files))


def climate_scores(sim, obs, w):
    """Area-mean bias and area-mean absolute error of each pixel statistic, m/s."""
    out = {}
    for k in obs:
        d = sim[k] - obs[k]
        out[k] = {"bias_ms": float((w * d).sum()), "abs_error_ms": float((w * np.abs(d)).sum())}
    return out


def climate(x):
    q = np.quantile(x, [0.95, 0.99], axis=0)
    return {"mean": x.mean(0), "std": x.std(0), "p95": q[0], "p99": q[1]}


def plot_maps(st, obs, raw, sim, day, period, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(17, 9), constrained_layout=True)

    def panel(a, m, title, **kw):
        im = a.pcolormesh(st["lon"], st["lat"], m, shading="nearest", rasterized=True, **kw)
        a.set_title(title, fontsize=10)
        a.set_aspect("equal")
        a.tick_params(labelsize=8)
        return im
    top = dict(cmap="viridis", vmin=0, vmax=float(np.quantile(obs["mean"], 0.995)))
    for a, m, t in zip(ax[0], (raw["mean"], sim["mean"], obs["mean"]),
                       ("MIROC raw, bilinear", "MIROC downscaled", "ERA5")):
        im = panel(a, m, f"Mean wind {period}: {t}", **top)
    fig.colorbar(im, ax=ax[0, :3], label="m/s", shrink=0.8)
    lim = dict(cmap="RdBu_r", vmin=-2, vmax=2)
    im = panel(ax[0, 3], sim["mean"] - obs["mean"], "Mean: downscaled - ERA5", **lim)
    fig.colorbar(im, ax=ax[0, 3], label="m/s", shrink=0.8)
    date, coarse, model, truth = day
    v = dict(cmap="viridis", vmin=0, vmax=float(np.quantile(truth, 0.995)))
    for a, m, t in zip(ax[1], (coarse, model, truth), ("coarse ERA5 input", "model output", "ERA5 0.25 deg")):
        im = panel(a, m, f"One test day, {date}: {t}", **v)
    fig.colorbar(im, ax=ax[1, :3], label="m/s", shrink=0.8)
    im = panel(ax[1, 3], model - truth, "Test day: model - ERA5", **lim)
    fig.colorbar(im, ax=ax[1, 3], label="m/s", shrink=0.8)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", choices=["best", "last"], help="default: best; last for cross-validation folds")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", choices=DEVICE_CHOICES, default="auto", help=DEVICE_HELP)
    ap.add_argument("--limit", type=int, help="score only the first N test days (quick tests)")
    args = ap.parse_args()

    default = wind.default_checkpoint(args.run)
    args.checkpoint = args.checkpoint or default
    predict, config, device = wind.load_run(args.run, args.checkpoint, args.device)
    if "test" not in wind.SPLITS:
        raise ValueError("this run was trained on all years, so there are none left to test it on")
    st = wind.stats()
    test, times = wind.load_split("test", args.limit), wind._load("time_test.npy")[:args.limit]
    Xm, raw_wind, t_gcm = wind.load_miroc(times[0], times[-1])
    if not np.array_equal(t_gcm, times):
        raise ValueError("MIROC and ERA5 test dates differ")
    X = test["X"]
    X_no_support = X.copy()
    X_no_support[..., 1:3] = 0                                   # normalised, so 0 is the training mean
    n = len(X)

    paired = {k: Paired(st["lat"]) for k in ("model", "model_without_tas_hurs", "bilinear", "bilinear_clim")}
    truth, sim, raw, corr = (np.empty((n, *wind.ERA5_HW), np.float32) for _ in range(4))
    zero = np.zeros((1, *wind.HR_HW), np.float32)                # no network: interpolation + fine-scale climatology
    crop = lambda x: wind.bilinear_to_canvas(x)[:, wind.CROP[0], wind.CROP[1]]  # noqa: E731
    example = n // 2
    for s in wind.progress(range(0, n, args.batch_size), "testing"):
        idx = np.arange(s, min(s + args.batch_size, n))
        truth[idx] = o = wind.to_ms(np.asarray(test["rain"][idx, ..., 0], np.float32), X[idx, ..., 0], st)
        z = X[idx, ..., 0]
        maps = {"model": predict(X, times, idx), "model_without_tas_hurs": predict(X_no_support, times, idx),
                "bilinear": crop(z * st["lr_sd"] + st["lr_mu"]), "bilinear_clim": wind.to_ms(zero, z, st)}
        for k, p in maps.items():
            paired[k].add(p, o)
        if example in idx:
            j = example - s
            day = (str(times[example]), maps["bilinear"][j], maps["model"][j], o[j])
        sim[idx] = predict(Xm, times, idx)
        raw[idx] = crop(raw_wind[idx])
        corr[idx] = wind.to_ms(zero, Xm[idx, ..., 0], st)

    w = paired["model"].w
    c_obs, c_sim, c_raw, c_corr = (climate(x) for x in (truth, sim, raw, corr))
    period = f"{str(times[0])[:4]}-{str(times[-1])[:4]}"
    results = {
        "task": "wind", "arch": config["arch"], "run": os.path.basename(os.path.normpath(args.run)),
        "fold": wind.FOLD, "checkpoint": args.checkpoint, "device": device, "hparams": config["hparams"], "n_params": config["n_params"],
        "n_test_days": n, "test_period": [str(times[0]), str(times[-1])],
        "paired_era5": {k: v.scores() for k, v in paired.items()},
        "miroc_climate_vs_era5": {"downscaled": climate_scores(c_sim, c_obs, w),
                                  "bias_corrected_no_network": climate_scores(c_corr, c_obs, w),
                                  "raw_bilinear": climate_scores(c_raw, c_obs, w)},
    }
    out = os.path.join(args.run, "eval" + ("" if args.checkpoint == default else f"_{args.checkpoint}"))
    os.makedirs(out, exist_ok=True)
    if wind.FOLD:
        np.savez(os.path.join(out, "paired_sums.npz"), n=n, lat=st["lat"], **{f"s_{k}": v.s for k, v in paired.items()},
                 **{f"po_{k}": v.po for k, v in paired.items()})
    plot_maps(st, c_obs, c_raw, c_sim, day, period, os.path.join(out, "maps.png"))
    learning_curves.plot_run(args.run, os.path.join(out, "learning_curves.png"),
                             ylabel=f"area-weighted {config['training']['wind_loss'].upper()} of the wind residual (mse: 1 = interpolation)")

    with open(os.path.join(out, "metrics.json"), "w") as f:      # last: its presence means the evaluation is complete
        json.dump(results, f, indent=2)

    print(f"\n=== {config['arch']} / {results['run']} on {n} test days ===\nday by day, coarse ERA5 -> ERA5")
    for k, v in results["paired_era5"].items():
        print(f"  {k:27s}" + "  ".join(f"{m} {x:6.3f}" for m, x in v.items()))
    print("climate of the test years, MIROC against ERA5 (area-mean absolute error / bias, m/s)")
    for k, v in results["miroc_climate_vs_era5"].items():
        print(f"  {k:27s}" + "  ".join(f"{m} {x['abs_error_ms']:.3f} / {x['bias_ms']:+.3f}" for m, x in v.items()))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
