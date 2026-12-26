#!/usr/bin/env python3
"""
Evaluate pixel-wise Multiple Linear Regression (MLR) precipitation downscaling.

Expected files in --data-dir:
    y_hr_validation.npy
    y_hr_test.npy
    MLR_validation_predictions.npy
    MLR_test_predictions.npy

Arrays may have shape (N, 96, 132) or (N, 96, 132, 1).
The target and prediction arrays must be in the same physical units (normally mm/6 h).

Example:
    python evaluate_mlr.py --data-dir ../postprocessed --split test
    python evaluate_mlr.py --data-dir ../postprocessed --split validation --clip-zero
    python evaluate_mlr.py --data-dir ../postprocessed --split test \
        --lat-npy fine_lat.npy --lon-npy fine_lon.npy --save-netcdf

This evaluator deliberately does not load neural-network checkpoints, Keras models,
classification labels, architecture configurations, or training curves.
"""

import argparse
import json
from pathlib import Path

import numpy as np


# GEFSv12-Reanalysis precipitation experiment: 6-hourly timestamps.
SPLIT_STARTS = {
    "train": "2000-01-01T06",
    "validation": "2014-01-01T12",
    "test": "2016-12-31T18",
}


def load_field(path, label):
    """Load a 3-D field, accepting an optional singleton channel dimension."""
    arr = np.load(path)
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(
            f"{label} must have shape (N, H, W) or (N, H, W, 1); got {arr.shape}"
        )
    return np.asarray(arr, dtype=np.float64)


def make_times(split, n_steps, start_override=None):
    """Build the known 6-hourly validation/test time coordinate."""
    start = start_override or SPLIT_STARTS[split]
    times = np.arange(
        np.datetime64(start),
        np.datetime64(start) + np.timedelta64(6 * n_steps, "h"),
        np.timedelta64(6, "h"),
    )
    if len(times) != n_steps:
        raise ValueError(f"Could not construct {n_steps} timestamps from {start}")
    return times


def safe_corr(a, b):
    """Pearson correlation; return NaN when either input is constant."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def regression_scores(pred, obs):
    """Standard continuous regression scores over all valid grid cells."""
    p = np.asarray(pred, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(o)
    if not valid.any():
        return {k: float("nan") for k in
                ("n", "mean_observed", "mean_predicted", "bias", "MAE", "RMSE", "R2", "pearson_r")}
    p, o = p[valid], o[valid]
    error = p - o
    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((o - o.mean()) ** 2))
    return {
        "n": int(valid.sum()),
        "mean_observed": float(o.mean()),
        "mean_predicted": float(p.mean()),
        "bias": float(error.mean()),
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "pearson_r": safe_corr(p, o),
    }


def spatial_corr_per_step(pred, obs):
    """Correlation of each predicted map with its observed map."""
    out = np.full(len(pred), np.nan, dtype=np.float64)
    for i in range(len(pred)):
        out[i] = safe_corr(pred[i], obs[i])
    return out


def temporal_corr_map(pred, obs):
    """Correlation through time at each grid cell."""
    h, w = obs.shape[1:]
    result = np.full((h, w), np.nan, dtype=np.float64)
    for iy in range(h):
        for ix in range(w):
            result[iy, ix] = safe_corr(pred[:, iy, ix], obs[:, iy, ix])
    return result


def correlation_scores(pred, obs):
    spatial = spatial_corr_per_step(pred, obs)
    temporal = temporal_corr_map(pred, obs)
    domain_pred = np.nanmean(pred, axis=(1, 2))
    domain_obs = np.nanmean(obs, axis=(1, 2))
    return {
        "spatial_r_mean": float(np.nanmean(spatial)),
        "spatial_r_median": float(np.nanmedian(spatial)),
        "temporal_r_mean": float(np.nanmean(temporal)),
        "temporal_r_median": float(np.nanmedian(temporal)),
        "domain_mean_series_r": safe_corr(domain_pred, domain_obs),
    }, spatial, temporal


def time_breakdown(pred, obs, times):
    """Scores grouped by UTC hour and broad Malaysian monsoon season."""
    hour = times.astype("datetime64[h]").astype(np.int64) % 24
    month = times.astype("datetime64[M]").astype(np.int64) % 12 + 1
    groups = {
        "hour_utc": {f"{h:02d}": hour == h for h in (0, 6, 12, 18)},
        "season": {
            "NE_monsoon_NDJFM": np.isin(month, (11, 12, 1, 2, 3)),
            "inter_monsoon_AM": np.isin(month, (4, 5)),
            "SW_monsoon_JJAS": np.isin(month, (6, 7, 8, 9)),
            "inter_monsoon_O": month == 10,
        },
    }
    result = {}
    for group_name, masks in groups.items():
        result[group_name] = {}
        for name, mask in masks.items():
            if mask.any():
                result[group_name][name] = {
                    "n_steps": int(mask.sum()),
                    "model": regression_scores(pred[mask], obs[mask]),
                }
    return result


def plot_evaluation(pred, obs, times, out_dir, lat=None, lon=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    # Domain-mean time series.
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(times, np.nanmean(obs, axis=(1, 2)),
            label="Observed", linewidth=1)
    ax.plot(times, np.nanmean(pred, axis=(1, 2)),
            label="MLR", linewidth=1)

    ax.set_ylabel("Precipitation (mm)")
    ax.set_title("Domain-mean precipitation time series")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_dir / "domain_mean_timeseries.png", dpi=140)
    plt.close(fig)

    # Mean spatial fields.
    extent = None
    if lat is not None and lon is not None:
        extent = [
            float(np.nanmin(lon)), float(np.nanmax(lon)),
            float(np.nanmin(lat)), float(np.nanmax(lat))
        ]

    obs_mean = np.nanmean(obs, axis=0)
    pred_mean = np.nanmean(pred, axis=0)
    bias_mean = np.nanmean(pred - obs, axis=0)

    # Common precipitation scale for observed and MLR.
    common_min = 0
    common_max = np.nanmax([np.nanmax(obs_mean), np.nanmax(pred_mean)])

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.5), constrained_layout=True
    )

    # Observed and MLR mean precipitation.
    fields = [
        (obs_mean, "Observed mean"),
        (pred_mean, "MLR mean")
    ]

    for ax, (field, title) in zip(axes[:2], fields):

        if extent is None:
            im = ax.imshow(
                field,
                origin="lower",
                aspect="auto",
                cmap="Blues",
                vmin=common_min,
                vmax=common_max
            )
            ax.set_xlabel("Grid-column index")
            ax.set_ylabel("Grid-row index")

        else:
            im = ax.imshow(
                field,
                origin="lower",
                extent=extent,
                aspect="auto",
                cmap="Blues",
                vmin=common_min,
                vmax=common_max
            )
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")

        ax.set_title(title)

    # Common color bar for observed and MLR mean precipitation.
    fig.colorbar(
        im,
        ax=axes[:2],
        shrink=0.8,
        label="Precipitation (mm)"
    )

    # Bias: Blue = positive, White = zero, Red = negative.
    bias_limit = np.nanmax(np.abs(bias_mean))

    if not np.isfinite(bias_limit) or bias_limit == 0:
        bias_limit = 1e-10

    bias_norm = TwoSlopeNorm(
        vmin=-bias_limit,
        vcenter=0,
        vmax=bias_limit
    )

    if extent is None:
        im_bias = axes[2].imshow(
            bias_mean,
            origin="lower",
            aspect="auto",
            cmap="RdBu",
            norm=bias_norm
        )
        axes[2].set_xlabel("Grid-column index")
        axes[2].set_ylabel("Grid-row index")

    else:
        im_bias = axes[2].imshow(
            bias_mean,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="RdBu",
            norm=bias_norm
        )
        axes[2].set_xlabel("Longitude")
        axes[2].set_ylabel("Latitude")

    axes[2].set_title("MLR bias (prediction − observation)")

    fig.colorbar(
        im_bias,
        ax=axes[2],
        shrink=0.8,
        label="Bias (mm)"
    )

    fig.savefig(out_dir / "mean_spatial_comparison.png", dpi=140)
    plt.close(fig)

    # Temporal correlation at each pixel.
    temporal = temporal_corr_map(pred, obs)

    fig, ax = plt.subplots(figsize=(7, 5))

    if extent is None:
        im = ax.imshow(
            temporal,
            origin="lower",
            aspect="auto",
            vmin=-1,
            vmax=1,
            cmap="RdBu_r"
        )
        ax.set_xlabel("Grid-column index")
        ax.set_ylabel("Grid-row index")

    else:
        im = ax.imshow(
            temporal,
            origin="lower",
            extent=extent,
            aspect="auto",
            vmin=-1,
            vmax=1,
            cmap="RdBu_r"
        )
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

    ax.set_title("Temporal Pearson correlation (MLR vs observation)")
    fig.colorbar(im, ax=ax, label="Pearson r")

    fig.tight_layout()
    fig.savefig(out_dir / "temporal_correlation_map.png", dpi=140)
    plt.close(fig)

    # Distribution of per-timestep spatial correlations.
    spatial = spatial_corr_per_step(pred, obs)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(spatial[np.isfinite(spatial)], bins=40)

    ax.set_xlabel("Spatial Pearson r")
    ax.set_ylabel("Number of 6-hourly time steps")
    ax.set_title("Spatial correlation across test/validation time steps")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "spatial_correlation_distribution.png", dpi=140)
    plt.close(fig)


def save_netcdf(pred, obs, times, lat, lon, path, split, units):
    import xarray as xr

    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError("Latitude and longitude coordinate files must each be 1-D.")
    if len(lat) != pred.shape[1] or len(lon) != pred.shape[2]:
        raise ValueError(
            f"Coordinate lengths ({len(lat)}, {len(lon)}) do not match "
            f"prediction grid {pred.shape[1:]}"
        )
    ds = xr.Dataset(
        {
            "mlr_prediction": (
                ("time", "lat", "lon"), pred,
                {"units": units, "long_name": "MLR downscaled precipitation"}
            ),
            "observation": (
                ("time", "lat", "lon"), obs,
                {"units": units, "long_name": "high-resolution precipitation target"}
            ),
        },
        coords={"time": times, "lat": lat, "lon": lon},
        attrs={"model": "pixel-wise Multiple Linear Regression", "evaluated_split": split},
    )
    ds.to_netcdf(path, engine="h5netcdf", encoding={
        name: {"zlib": True, "complevel": 4}
        for name in ("mlr_prediction", "observation")
    })

def inverse_precipitation_transform(values):
    import sklearn
    import joblib
    
    scaler_path = Path(__file__).resolve().parents[1] / "postprocessed_data" / "scaler_y_hr_tp.joblib"
    scaler = joblib.load(scaler_path)

    original_shape = values.shape

    values = values.reshape(-1, 1)

    values = scaler.inverse_transform(values)

    values = np.power(10, values) - 1

    return values.reshape(original_shape)

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Folder containing y_hr and MLR prediction .npy files")
    parser.add_argument("--split", choices=("train","validation", "test"), default="test")
    parser.add_argument("--prediction-file", type=str,
                        help="Optional explicit prediction filename")
    parser.add_argument("--target-file", type=str,
                        help="Optional explicit target filename")
    parser.add_argument("--time-start", type=str,
                        help="Override the known first timestamp for this split")
    parser.add_argument("--baseline-file", type=str,
                        help="Optional .npy baseline prediction with the same shape as y_hr")
    parser.add_argument("--units", type=str, default="same as y_hr arrays",
                        help="Units stored in the arrays; used as NetCDF metadata")
    parser.add_argument("--lat-npy", type=Path, help="Optional 1-D fine-grid latitude .npy")
    parser.add_argument("--lon-npy", type=Path, help="Optional 1-D fine-grid longitude .npy")
    parser.add_argument("--save-netcdf", action="store_true",
                        help="Save prediction, observation and error as NetCDF (requires lat/lon files)")
    parser.add_argument("--no-clip", action="store_true",
                        help="Keep negative MLR precipitation predictions; default clips them to zero")
    args = parser.parse_args()

    pred_name = args.prediction_file or f"MLR_{args.split}_predictions.npy"
    target_name = args.target_file or f"y_hr_{args.split}.npy"
    pred_path = args.data_dir / pred_name
    target_path = args.data_dir / target_name

    if not pred_path.exists():
        raise FileNotFoundError(f"Prediction file not found: {pred_path}")
    if not target_path.exists():
        raise FileNotFoundError(f"Target file not found: {target_path}")

    pre_pred = load_field(pred_path, "MLR predictions")
    pre_obs = load_field(target_path, "High-resolution targets")

    pred = inverse_precipitation_transform(pre_pred)
    obs = inverse_precipitation_transform(pre_obs)


        # TRYING TO CONVERT BACK TO NC DATASET
    import os
    import xarray as xr
    import scipy.ndimage
    import numpy as np

    # Original coarse-grid coordinates
    gefsdir = '/Users/macbook/code-intensive/srganMedium/raw_data/'

    reanalysis = xr.open_dataset(
        gefsdir + 'GEFSv12-Reanalysis_tp_2000_2019.nc'
    ).sel(
        lon=slice(102.5, 105.00),
        lat=[0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5]
    )

    reanalysis = reanalysis.isel(time=slice(1, None))

    re_lon = reanalysis.lon.values
    re_lat = reanalysis.lat.values

    # Reconstruct the original high-resolution coordinates
    bilinear_lon = scipy.ndimage.zoom(re_lon, 12, order=1)
    bilinear_lat = scipy.ndimage.zoom(re_lat, 12, order=1)

    # Original time coordinate
    time = np.arange(
        np.datetime64("2000-01-01T06"),
        np.datetime64("2020-01-01T00"),
        np.timedelta64(6, "h")
    )

    # Split timestamps using the original preprocessing periods
    time_train = time[
        (time >= np.datetime64('2000-01-01T06')) &
        (time <= np.datetime64('2014-01-01T06'))
    ]

    time_val = time[
        (time >= np.datetime64('2014-01-01T12')) &
        (time <= np.datetime64('2016-12-31T12'))
    ]

    time_test = time[
        (time >= np.datetime64('2016-12-31T18')) &
        (time <= np.datetime64('2019-12-31T18'))
    ]

    # Verify dimensions
    print("High-resolution latitude:", len(bilinear_lat))
    print("High-resolution longitude:", len(bilinear_lon))

    print("Training timestamps:", len(time_train))
    print("Validation timestamps:", len(time_val))
    print("Test timestamps:", len(time_test))

    assert len(bilinear_lat) == 96
    assert len(bilinear_lon) == 132

    assert len(time_val) == 4381
    assert len(time_test) == 4381

    reanalysis.close()

    if pred.shape != obs.shape:
        raise ValueError(f"Prediction shape {pred.shape} != target shape {obs.shape}")

    n, h, w = obs.shape
    if (h, w) != (96, 132):
        print(f"WARNING: expected fine grid (96, 132), received {(h, w)}")

    if not args.no_clip:
        n_negative = int(np.count_nonzero(pred < 0))
        pred = np.maximum(pred, 0)
    else:
        n_negative = int(np.count_nonzero(pred < 0))

    times = make_times(args.split, n, args.time_start)
    out_dir = args.data_dir / f"MLR_{args.split}_evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    scores = regression_scores(pred, obs)
    corr, spatial_r, temporal_r = correlation_scores(pred, obs)

    baseline_scores = None
    if args.baseline_file:
        baseline_path = args.data_dir / args.baseline_file
        baseline = load_field(baseline_path, "Baseline predictions")
        if baseline.shape != obs.shape:
            raise ValueError(f"Baseline shape {baseline.shape} != target shape {obs.shape}")
        if not args.no_clip:
            baseline = np.maximum(baseline, 0)
        baseline_scores = regression_scores(baseline, obs)

    results = {
        "model": "pixel-wise Multiple Linear Regression",
        "split": args.split,
        "n_time_steps": int(n),
        "grid_shape": [int(h), int(w)],
        "prediction_file": pred_name,
        "target_file": target_name,
        "negative_predictions_before_clipping": n_negative,
        "negative_predictions_clipped": not args.no_clip,
        "regression_metrics": scores,
        "baseline_regression_metrics": baseline_scores,
        "correlation_metrics": corr,
        "by_time": time_breakdown(pred, obs, times),
        "prediction_mean": float(np.nanmean(pred)),
        "observation_mean": float(np.nanmean(obs)),
    }

    lat = bilinear_lat
    lon = bilinear_lon
    if (lat is None) != (lon is None):
        raise ValueError("Provide both --lat-npy and --lon-npy, or neither.")

    plot_evaluation(pred, obs, times, out_dir, lat=lat, lon=lon)
    if args.save_netcdf:
        if lat is None or lon is None:
            raise ValueError("--save-netcdf requires both --lat-npy and --lon-npy.")
        save_netcdf(pred, obs, times, lat, lon,
                    out_dir / f"MLR_{args.split}_evaluation.nc", args.split, args.units)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2, allow_nan=True)

    print(f"\n=== MLR {args.split} evaluation ({n} time steps; grid {h}x{w}) ===")
    print(f"{'Metric':28s}{'MLR':>14s}")
    for key, value in scores.items():
        print(f"{key:28s}{value:14.4f}" if isinstance(value, (int, float)) else f"{key:28s}{value!s:>14s}")
    if baseline_scores is not None:
        print("\nBaseline comparison")
        print(f"{'Metric':28s}{'MLR':>14s}{'Baseline':>14s}")
        for key, value in scores.items():
            base_value = baseline_scores[key]
            if isinstance(value, (int, float)):
                print(f"{key:28s}{value:14.4f}{base_value:14.4f}")
    print("\nCorrelation")
    for key, value in corr.items():
        print(f"{key:28s}{value:14.4f}")
    print(f"\nNegative predictions before clipping: {n_negative}")
    print(f"Evaluation outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
