"""
Downscale MIROC-ES2H daily sfcWind to the ERA5 0.25 deg grid with a trained wind run, and save it as NetCDF.
Any period from 1850 to 2014 works; the file grows by roughly 0.1 GB per year.

Usage (from the repo root):
    python downscaling_lab/downscale_wind.py --run downscaling_lab/runs_wind/unet2d_calendar/<run> \\
        --start 2010-01-01 --end 2014-12-31
"""
import argparse
import os

import h5netcdf
import numpy as np

import wind
from device import CHOICES as DEVICE_CHOICES, HELP as DEVICE_HELP

SCALE, FILL = 0.002, -32768                                      # int16 packing: 0..130 m/s in steps of 0.002


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2014-12-31")
    ap.add_argument("--out", help="default: <run>/miroc_sfcWind_0p25_<start>_<end>.nc")
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", choices=DEVICE_CHOICES, default="auto", help=DEVICE_HELP)
    args = ap.parse_args()

    out = args.out or os.path.join(args.run, f"miroc_sfcWind_0p25_{args.start}_{args.end}.nc")
    predict, config, _ = wind.load_run(args.run, args.checkpoint, args.device)
    X, _, times = wind.load_miroc(args.start, args.end)
    st, n = wind.stats(), len(times)
    tmp = out + ".part"                                          # renamed when complete
    with h5netcdf.File(tmp, "w") as f:
        f.dimensions = {"time": n, "lat": wind.ERA5_HW[0], "lon": wind.ERA5_HW[1]}
        f.attrs.update(Conventions="CF-1.7", title="MIROC-ES2H historical r1i1p4f2 sfcWind downscaled to 0.25 deg",
                       method="quantile-mapped MIROC wind, network trained on coarsened ERA5 -> ERA5",
                       architecture=config["arch"], run=os.path.basename(os.path.normpath(args.run)))
        t = f.create_variable("time", ("time",), "f8")
        t[:] = (times - np.datetime64("1850-01-01", "D")).astype(int) + 0.5
        t.attrs.update(units="days since 1850-01-01", calendar="proleptic_gregorian", standard_name="time")
        for k, name, units in (("lat", "latitude", "degrees_north"), ("lon", "longitude", "degrees_east")):
            v = f.create_variable(k, (k,), "f8")
            v[:] = st[k]
            v.attrs.update(units=units, standard_name=name)
        v = f.create_variable("sfcWind", ("time", "lat", "lon"), "i2", fillvalue=np.int16(FILL),
                              chunks=(1, *wind.ERA5_HW), compression="gzip", compression_opts=4, shuffle=True)
        v.attrs.update(units="m s-1", standard_name="wind_speed", long_name="Daily-Mean Near-Surface Wind Speed",
                       cell_methods="time: mean", scale_factor=SCALE, add_offset=65.0)
        for s in range(0, n, args.batch_size):
            idx = np.arange(s, min(s + args.batch_size, n))
            y = predict(X, times, idx)
            if not np.isfinite(y).all() or y.max() > 130:
                raise ValueError(f"implausible prediction near {times[s]}")
            v[idx[0]:idx[-1] + 1] = np.rint((y - 65.0) / SCALE).astype(np.int16)
            if s // args.batch_size % 25 == 0:
                print(f"{idx[-1] + 1}/{n} days", flush=True)
    os.replace(tmp, out)
    print(f"saved {n} days to {out} ({os.path.getsize(out) / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
