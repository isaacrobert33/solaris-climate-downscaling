"""
Maps and time series of the downscaled MIROC wind for Africa and for West Africa, against raw MIROC and ERA5.

For each region, three figures in <run>/plots/:
    <region>_maps.png                   mean wind: coarse MIROC (native 1.4 deg cells), downscaled, ERA5, and the bias
                                        downscaled - ERA5. r = spatial (pattern) correlation of the mean map with ERA5.
    <region>_timeseries.png             area-mean wind: monthly series, average seasonal cycle, yearly means.
                                        r = temporal correlation of each series with ERA5.
    <region>_temporal_correlation.png   r at every grid cell between downscaled and ERA5.
and all numbers in scores.json. Every area mean and spatial correlation is weighted by cell area, land only.

MIROC is a free-running simulation: its individual days, months and years are not the real ones. A temporal correlation
with ERA5 therefore only shows a shared seasonal cycle. The correlation map also shows the cross-validated downscaling of
coarse ERA5, where the days do match: that panel is the one that tests the model.

West Africa: the 15 mainland countries of the UN region, from the shapefile in raw_data (which also holds Central
Africa). Cabo Verde lies outside the ERA5 file. Africa: the Natural Earth coastline, cut at Suez, plus Madagascar.

Usage (from the repo root), after downscale_wind.py has written the NetCDF:
    python downscaling_lab/plot_wind_regions.py
"""
import argparse
import glob
import json
import os

import h5netcdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapefile
import shapely
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from shapely.geometry import LineString, Point, shape
from shapely.ops import polygonize, split, unary_union

import wind
from learning_curves import INK, MUTED, PALETTE, _style

HERE = os.path.dirname(os.path.abspath(__file__))
SHP = os.path.join(wind.RAW, "wca_admbnda_adm0_edgematched_942026", "wca_admbnda_adm0_edgematched.shp")
WEST = ["BJ", "BF", "CI", "GM", "GH", "GN", "GW", "LR", "ML", "MR", "NE", "NG", "SN", "SL", "TG"]
COLORS = {"coarse": PALETTE[1], "downscaled": PALETTE[0], "era5": INK}
NAMES = {"coarse": "MIROC coarse", "downscaled": "MIROC downscaled", "era5": "ERA5 reanalysis"}


# ------------------------------------------------------------------------------------------------ regions

def west_africa():
    rec = shapefile.Reader(SHP, encoding="utf-8").shapeRecords()
    geoms = [shapely.make_valid(shape(r.shape.__geo_interface__)).simplify(0.01) for r in rec if r.record["adm0_pcode"] in WEST]
    if len(geoms) != len(WEST):
        raise ValueError("some West African countries are missing from the shapefile")
    return unary_union([g.buffer(0.005) for g in geoms]), geoms


def africa():
    import cartopy.io.shapereader as ne
    coast = list(ne.Reader(ne.natural_earth("50m", "physical", "coastline")).geometries())
    box = shapely.box(-20, -36, 60, 45)                          # its edge closes the coastline of Eurasia
    polys = list(polygonize(unary_union([box.boundary, *(c.intersection(box) for c in coast)])))
    pick = lambda x, y: next(p for p in polys if p.contains(Point(x, y)))  # noqa: E731
    parts = split(pick(20, 10), LineString([(32.3, 31.8), (32.3, 30.6), (32.56, 29.7)]))
    main = next(g for g in parts.geoms if g.contains(Point(20, 10)))
    if main.contains(Point(45, 25)) or main.contains(Point(34, 30)):
        raise ValueError("Africa was not separated from Asia")
    lines = list(ne.Reader(ne.natural_earth("110m", "cultural", "admin_0_boundary_lines_land")).geometries())
    region = unary_union([main, pick(47, -20)])
    return region, [g for g in (x.intersection(region) for x in lines) if not g.is_empty]


def to_path(geom):
    polys = [geom] if geom.geom_type == "Polygon" else [g for g in geom.geoms if g.geom_type == "Polygon"]
    return Path.make_compound_path(*[Path(np.asarray(r.coords)[:, :2], closed=True) for p in polys
                                     for r in (p.exterior, *p.interiors)])


# --------------------------------------------------------------------------------------------------- data

def load(nc, cache):
    """Monthly means of the three data sets over the period of the NetCDF (cached, about 0.5 GB)."""
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(nc):
        return dict(np.load(cache))
    with h5netcdf.File(nc) as f:
        t = np.datetime64("1850-01-01", "D") + f["time"][:].astype(int)
        lat, lon, v = f["lat"][:], f["lon"][:], f["sfcWind"]
        month = t.astype("datetime64[M]")
        months, first = np.unique(month, return_index=True)
        if t[0] != month[0].astype("datetime64[D]") or (t[-1] + 1).astype("datetime64[M]") == month[-1]:
            raise ValueError("the NetCDF must cover whole months")
        ends = np.append(first[1:], len(t))
        era = wind._open(wind.ERA5, "sfcWind", ("m/s", "m s-1")).sel(time=slice(str(t[0]), str(t[-1])))
        gcm = wind._open(wind.MIROC.format("sfcWind"), "sfcWind", ("m s-1",)).sel(time=slice(str(t[0]), str(t[-1])))
        for d in (era, gcm):
            if not np.array_equal(d.time.values.astype("datetime64[D]"), t):
                raise ValueError("the data sets cover different days")
        if not (np.allclose(era.lat, lat) and np.allclose(era.lon, lon)):
            raise ValueError("the NetCDF is not on the ERA5 grid")
        out = {k: np.empty((len(months), *wind.ERA5_HW), np.float32) for k in ("downscaled", "era5")}
        scale, offset = float(v.attrs["scale_factor"]), float(v.attrs["add_offset"])
        for i in wind.progress(range(len(months)), "monthly means"):
            s = slice(int(first[i]), int(ends[i]))
            x = v[s]
            if (x == -32768).any():
                raise ValueError("missing values in the NetCDF")
            out["downscaled"][i] = x.mean(0) * scale + offset
            out["era5"][i] = era[s].values.mean(0)
        native = np.stack([gcm[int(a):int(b)].values.mean(0) for a, b in zip(first, ends)])
    out.update(native=native, nlat=gcm.lat.values, nlon=gcm.lon.values, lat=lat, lon=lon,
               months=months, days=ends - first,
               coarse=wind.regrid(native, wind.interp_matrix(gcm.lat.values, lat), wind.interp_matrix(gcm.lon.values, lon)))
    np.savez(cache, **out)
    return out


# ------------------------------------------------------------------------------------------------- scores

def pattern_r(a, b, w):
    a, b = a - (w * a).sum(), b - (w * b).sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))


def time_r(a, b):
    """Correlation along the first axis."""
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def no_season(x):
    x = x.reshape(-1, 12, *x.shape[1:])
    return (x - x.mean(0)).reshape(-1, *x.shape[2:])


# ------------------------------------------------------------------------------------------------ figures

def draw(ax, region, x, y, z, **kw):
    geom, inner, box = region["geom"], region["inner"], region["box"]
    im = ax.pcolormesh(x, y, z, shading="nearest", rasterized=True, **kw)
    outline = PathPatch(to_path(geom), fc="none", ec=INK, lw=0.7, transform=ax.transData)
    ax.add_patch(outline)
    im.set_clip_path(outline)
    for g in inner:
        for part in getattr(g, "geoms", [g]):
            line = part.exterior if part.geom_type == "Polygon" else part
            if line.geom_type == "LineString" or line.geom_type == "LinearRing":
                ax.plot(*np.asarray(line.coords)[:, :2].T, color=INK, lw=0.35, alpha=0.7)
    ax.set(xlim=box[:2], ylim=box[2:], aspect="equal")
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°{'W' if v < 0 else 'E' if v else ''}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°{'S' if v < 0 else 'N' if v else ''}")
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color("#c9d0da")
    return im


def figsize(region, cols, rows=1, width=4.6):
    x0, x1, y0, y1 = region["box"]
    return width * cols, (width * (y1 - y0) / (x1 - x0) * 0.95 + 2.0) * rows


def plot_maps(d, region, period, path):
    m, w = region["mask"], region["w"]
    mean = {k: np.average(d[k], axis=0, weights=d["days"]) for k in ("coarse", "downscaled", "era5", "native")}
    bias = mean["downscaled"] - mean["era5"]
    s = {"spatial_r": {k: pattern_r(mean[k][m], mean["era5"][m], w) for k in ("coarse", "downscaled")},
         "mean_ms": {k: float((w * mean[k][m]).sum()) for k in ("coarse", "downscaled", "era5")},
         "mean_abs_bias_ms": {k: float((w * np.abs(mean[k] - mean["era5"])[m]).sum()) for k in ("coarse", "downscaled")}}
    lo, hi = np.quantile(mean["era5"][m], [0.01, 0.99])
    lim = float(np.ceil(np.quantile(np.abs(bias[m]), 0.98) * 20) / 20)
    fig, ax = plt.subplots(1, 4, figsize=figsize(region, 4), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.93))      # room for the figure title
    kw = dict(cmap="viridis", vmin=lo, vmax=hi)
    im = draw(ax[0], region, d["nlon"], d["nlat"], mean["native"], **kw)
    draw(ax[1], region, d["lon"], d["lat"], mean["downscaled"], **kw)
    draw(ax[2], region, d["lon"], d["lat"], mean["era5"], **kw)
    ib = draw(ax[3], region, d["lon"], d["lat"], bias, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for a, t in zip(ax, (f"MIROC coarse (1.4°)\nspatial r = {s['spatial_r']['coarse']:.2f}, mean {s['mean_ms']['coarse']:.2f} m/s",
                         f"MIROC downscaled (0.25°)\nspatial r {'> 0.999' if s['spatial_r']['downscaled'] > 0.999 else '= ' + format(s['spatial_r']['downscaled'], '.3f')}, mean {s['mean_ms']['downscaled']:.2f} m/s",
                         f"ERA5 reanalysis (0.25°)\nmean {s['mean_ms']['era5']:.2f} m/s",
                         f"Bias: downscaled − ERA5\nmean size {s['mean_abs_bias_ms']['downscaled']:.3f} m/s")):
        a.set_title(t, fontsize=10.5, color=INK, loc="left")
    fig.colorbar(im, ax=ax[:3], orientation="horizontal", extend="both", shrink=0.5, aspect=40, label="mean wind speed, m/s")
    fig.colorbar(ib, ax=ax[3], orientation="horizontal", extend="both", shrink=0.9, aspect=25, label="m/s (note the small range)")
    fig.suptitle(f"{region['name']}: mean near-surface wind speed over land, {period}   (the bias correction was fitted on these same years)", fontsize=13, color=INK, x=0.01, y=0.985, va="top", ha="left")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return s


def plot_series(d, region, period, path):
    m, w = region["mask"], region["w"]
    month = {k: (d[k][:, m] * w).sum(1) for k in NAMES}
    weight = d["days"].reshape(-1, 12)
    year = {k: (v.reshape(-1, 12) * weight).sum(1) / weight.sum(1) for k, v in month.items()}
    cycle = {k: v.reshape(-1, 12).mean(0) for k, v in month.items()}
    r = {n: {k: float(time_r(x[k], x["era5"])) for k in ("coarse", "downscaled")} for n, x in
         (("monthly", month), ("monthly_without_season", {k: no_season(v) for k, v in month.items()}),
          ("seasonal_cycle", cycle), ("yearly", year))}
    text = lambda n: f"r with ERA5: coarse {r[n]['coarse']:.2f}, downscaled {r[n]['downscaled']:.2f}"  # noqa: E731
    fig = plt.figure(figsize=(15, 9.5), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.95))
    g = fig.add_gridspec(2, 2)
    ax = [fig.add_subplot(g[0, :]), fig.add_subplot(g[1, 0]), fig.add_subplot(g[1, 1])]
    y0 = int(str(d["months"][0])[:4])
    years = y0 + np.arange(len(year["era5"]))
    for a, x, v in ((ax[0], y0 + (np.arange(len(d["months"])) + 0.5) / 12, month), (ax[1], np.arange(1, 13), cycle), (ax[2], years, year)):
        for k in ("coarse", "era5", "downscaled"):
            a.plot(x, v[k], color=COLORS[k], lw=1.4 if a is ax[0] else 2, label=NAMES[k], marker=None if a is ax[0] else "o", ms=4,
                   ls="--" if k == "downscaled" and a is ax[1] else "-")
        _style(a)
        a.set_ylabel("m/s", color=INK)
    ax[0].margins(x=0.01)
    ax[1].set_xticks(range(1, 13), list("JFMAMJJASOND"))
    ax[0].set_title(f"Monthly means    {text('monthly')}    (seasonal cycle removed: coarse "
                    f"{r['monthly_without_season']['coarse']:.2f}, downscaled {r['monthly_without_season']['downscaled']:.2f})", loc="left", fontsize=11, color=INK)
    ax[1].set_title(f"Average seasonal cycle\n{text('seasonal_cycle')}", loc="left", fontsize=11, color=INK)
    ax[2].set_title(f"Yearly means (MIROC's years are not the real years)\n{text('yearly')}", loc="left", fontsize=11, color=INK)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(f"{region['name']}: area-mean near-surface wind speed over land, {period}", fontsize=13, color=INK, x=0.01, y=0.985, va="top", ha="left")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return {"temporal_r": r}


def plot_correlation(d, region, cv_r, period, path):
    m, w = region["mask"], region["w"]
    maps = [(time_r(d["downscaled"], d["era5"]), "monthly_miroc", "Downscaled MIROC, monthly means\n(shared seasonal cycle)"),
            (time_r(no_season(d["downscaled"]), no_season(d["era5"])), "monthly_miroc_without_season",
             "Downscaled MIROC, seasonal cycle removed\n(MIROC's weather is not the real weather)")]
    if cv_r is not None:
        maps.append((cv_r, "daily_era5_cross_validated", "Downscaled coarse ERA5, daily, unseen years\n(same real days: tests the model)"))
    fig, ax = plt.subplots(1, len(maps), figsize=figsize(region, len(maps), width=5), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.93))      # room for the figure title
    s = {}
    for a, (r, key, title) in zip(ax, maps):
        s[key] = float((w * r[m]).sum())
        if key == "daily_era5_cross_validated":
            im = draw(a, region, d["lon"], d["lat"], r, cmap="viridis", vmin=float(np.floor(np.quantile(r[m], 0.02) * 20) / 20), vmax=1)
            ext = "min"
        else:
            im, ext = draw(a, region, d["lon"], d["lat"], r, cmap="RdBu_r", vmin=-0.9, vmax=0.9), "both"
        a.set_title(f"{title}\narea-mean r = {s[key]:.3f}", fontsize=10.5, color=INK, loc="left")
        fig.colorbar(im, ax=a, orientation="horizontal", extend=ext, shrink=0.85, aspect=28, label="temporal correlation with ERA5")
    fig.suptitle(f"{region['name']}: temporal correlation between downscaled wind and ERA5, {period}", fontsize=13, color=INK, x=0.01, y=0.985, va="top", ha="left")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"temporal_r_map_mean": s}


def cross_validated_r(cv_dir):
    """Daily correlation at every cell over all unseen days, from the folds' paired_sums.npz; None without folds."""
    files = [np.load(p) for p in sorted(glob.glob(os.path.join(cv_dir, "fold*", "eval", "paired_sums.npz")))]
    if not files:
        return None
    n = sum(int(f["n"]) for f in files)
    _, _, _, p, o, p2, o2 = sum(f["s_model"] for f in files) / n
    return (sum(f["po_model"] for f in files) / n - p * o) / np.sqrt((p2 - p ** 2) * (o2 - o ** 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=os.path.join(HERE, "runs_wind", "unet2d_calendar", "cv6", "final"))
    ap.add_argument("--nc", help="downscaled NetCDF; default: the one for 1979-2014 in the run folder")
    args = ap.parse_args()
    nc = args.nc or os.path.join(args.run, "miroc_sfcWind_0p25_1979-01-01_2014-12-31.nc")
    out = os.path.join(args.run, "plots")
    os.makedirs(out, exist_ok=True)
    d = load(nc, os.path.join(out, "monthly_means.npz"))
    if len(d["months"]) % 12 or not str(d["months"][0]).endswith("-01"):
        raise ValueError("the period must be whole calendar years")
    period = f"{str(d['months'][0])[:4]}–{str(d['months'][-1])[:4]}"
    cv_r = cross_validated_r(os.path.dirname(os.path.normpath(args.run)))
    xx, yy = np.meshgrid(d["lon"], d["lat"])
    scores = {}
    for key, name, build, box in (("africa", "Africa", africa, (-19, 52.5, -36, 38.5)),
                                  ("west_africa", "West Africa", west_africa, (-18.2, 16.8, 3.6, 28))):
        geom, inner = build()
        mask = shapely.contains_xy(geom, xx, yy)
        w = np.cos(np.deg2rad(yy[mask]))
        region = {"name": name, "geom": geom, "inner": inner, "box": box, "mask": mask, "w": w / w.sum()}
        path = lambda s: os.path.join(out, f"{key}_{s}.png")  # noqa: E731,B023
        scores[key] = {"n_cells": int(mask.sum()), **plot_maps(d, region, period, path("maps")),
                       **plot_series(d, region, period, path("timeseries")),
                       **plot_correlation(d, region, cv_r, period, path("temporal_correlation"))}
    with open(os.path.join(out, "scores.json"), "w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
