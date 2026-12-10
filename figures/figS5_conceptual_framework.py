#!/usr/bin/env python3
"""Supplementary Fig. 5 (Dijio Dam longitudinal-to-plan geophysical plate).

Pure 4-panel aligned real-data engineering plate (183 mm x 172 mm, pdf.fonttype=42):
  - Panel a: Thalweg bed elevation profile (0-20 km) and upstream reservoir
             level (101.8 m) at Dijio Dam (x = 0 km).
  - Panel b: Fair-weather wave first-arrival time (25th-percentile arrival per
             0.5 km bin; median and 10th-90th percentile Sobol ensemble vs
             official baseline) showing 30 min and 60 min warning reaches.
  - Panel c: Longitudinal 95th-percentile peak flood depth comparing Fair-weather
             (blue) and Design-flood (vermilion) 10th-90th percentile ensembles
             against official baselines and the 0.5 m depth criterion.
  - Panel d: True-aspect 2D plan view rotated 180 deg (flow left-to-right, North
             pointing down) aligned 1:1 beneath a-c over 28.9 m DEM hillshade
             and 15 m contours, showing double-stroked official boundary, core
             (phi >= 0.50), unmapped margin (phi >= 0.10), low-HAND flood-free
             exterior terrain, and GHSL 2025 occupied pixels.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LightSource
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from scipy.ndimage import gaussian_filter, median_filter

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 6.2,
    "axes.labelsize": 6.3,
    "axes.titlesize": 6.8,
    "xtick.labelsize": 5.7,
    "ytick.labelsize": 5.7,
    "legend.fontsize": 5.1,
    "axes.linewidth": 0.55,
    "mathtext.default": "it",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

OUT_DIR = Path(__file__).resolve().parent
ART_DIR = OUT_DIR / "_render_check"
ART_DIR.mkdir(parents=True, exist_ok=True)
EV2 = Path(os.environ.get("DAMASTRA_ENSEMBLE_DIR", str(Path.home() / "DamAstra_runs" / "ensemble_v2")))
TERRAIN_TIF = Path(os.environ.get(
    "DAMASTRA_DIJIO_DEM",
    str(Path.home() / "final_100_dam_hdfs" / "dijio" / "S_EG_00__S02-FW-PIP" / "Terrain" / "Terrain (2).Dijio_Filled_Corrected_Dam_DEM_corrected_1.tif"),
))

NAVY = "#1b2a4a"
BLUE = "#0d4f8b"       # ITU-R 601 lum ~28% for clear greyscale separation
VERMILION = "#e06608"  # ITU-R 601 lum ~52%
SLATE = "#334155"
MUTED = "#475569"
BORDER = "#cbd5e1"
SAGE_SAFE = "#7d998d"
SAGE_EDGE = "#3b594d"
BED_FILL = "#ebe6dc"
RES_WATER = "#9ecae1"

X_MIN_KM, X_MAX_KM = -0.6, 20.4
Y_MIN_KM, Y_MAX_KM = -2.0, 5.2


def load_dijio_data():
    """Load real Dijio fair-weather & design-flood profiles, DEM, and GHSL."""
    pf = EV2 / "dijio_F"
    pd = EV2 / "dijio_D"
    mf = np.load(pf / "mesh.npz")
    xc, yc, zmin = mf["xc"], mf["yc"], mf["zmin"]

    r_off_f = np.load(pf / "run_-1.npz")
    r_off_d = np.load(pd / "run_-1.npz")
    wb = r_off_f["wet_at_breach"] > 0
    dam_x = float(xc[wb].mean())
    dam_y = float(yc[wb].mean())
    res_z = float(np.median(r_off_f["wse"][wb]))

    def collect_scen(pdir, r_off):
        runs = sorted(
            [f for f in pdir.glob("run_*.npz") if f.stem.split("_")[1].isdigit()],
            key=lambda f: int(f.stem.split("_")[1]),
        )
        d_list, cls_list, arr_list = [], [], []
        for rf in runs:
            rr = np.load(rf)
            d_list.append(np.maximum(0.0, rr["wse"] - zmin))
            c3 = rr["cls"] >= 3
            cls_list.append(c3)
            arr_list.append(np.where(c3 & np.isfinite(rr["arr"]), rr["arr"], np.nan))
        d_arr = np.stack(d_list, axis=0)
        arr_arr = np.stack(arr_list, axis=0)
        phi = np.mean(np.stack(cls_list, axis=0), axis=0)
        with np.errstate(all="ignore"):
            arr_med = np.nanmedian(arr_arr, axis=0)
        d_off = np.maximum(0.0, r_off["wse"] - zmin)
        off_h3 = r_off["cls"] >= 3
        arr_off = np.where(off_h3 & np.isfinite(r_off["arr"]), r_off["arr"], np.nan)
        return d_arr, arr_arr, phi, arr_med, d_off, off_h3, arr_off

    df_arr, af_arr, phi_f, arr_f, dof_f, off_f, aof_f = collect_scen(pf, r_off_f)
    dd_arr, _, _, _, dof_d, off_d, _ = collect_scen(pd, r_off_d)

    x_km = (dam_x - xc) / 1000.0
    y_km = (dam_y - yc) / 1000.0

    # 0.5 km downstream bins for bed elevation, fair-weather arrival, and peak depths
    edges = np.arange(0.0, 20.5, 0.5)
    mids = 0.5 * (edges[:-1] + edges[1:])

    def depth_profile(d_runs, d_off):
        kx, op, p10, p50, p90 = [], [], [], [], []
        for b0, b1, xm in zip(edges[:-1], edges[1:], mids):
            msk = (x_km >= b0) & (x_km < b1) & ((d_off > 0.05) | (d_runs.max(axis=0) > 0.05))
            if int(msk.sum()) >= 5:
                kx.append(xm)
                op.append(float(np.percentile(d_off[msk], 95)))
                pr = np.percentile(d_runs[:, msk], 95, axis=1)
                p10.append(float(np.percentile(pr, 10)))
                p50.append(float(np.median(pr)))
                p90.append(float(np.percentile(pr, 90)))
        return tuple(np.asarray(v) for v in (kx, op, p10, p50, p90))

    prof_f = depth_profile(df_arr, dof_f)
    prof_d = depth_profile(dd_arr, dof_d)

    bx, zb, a_off, a10, a50, a90 = [], [], [], [], [], []
    for b0, b1, xm in zip(edges[:-1], edges[1:], mids):
        msk = (x_km >= b0) & (x_km < b1) & off_f
        if int(msk.sum()) >= 5 and np.isfinite(aof_f[msk]).any():
            bx.append(xm)
            zb.append(float(np.percentile(zmin[msk], 10)))
            a_off.append(float(np.nanpercentile(aof_f[msk], 25)))
            with np.errstate(all="ignore"):
                pr_a = np.nanpercentile(af_arr[:, msk], 25, axis=1)
            a10.append(float(np.nanpercentile(pr_a, 10)))
            a50.append(float(np.nanmedian(pr_a)))
            a90.append(float(np.nanpercentile(pr_a, 90)))
    bed_arr_prof = tuple(np.asarray(v) for v in (bx, zb, a_off, a10, a50, a90))

    # Sub-hour reach cutoffs along fair-weather median arrival
    t30_km = float(np.max(x_km[np.isfinite(arr_f) & (phi_f >= 0.10) & (arr_f <= 0.5)]))
    t60_km = float(np.max(x_km[np.isfinite(arr_f) & (phi_f >= 0.10) & (arr_f <= 1.0)]))

    w_ghsl = np.load(EV2 / "_weights" / "dijio__s02-fw-pip.npz")["ghsl2025"]

    xmin_u = dam_x - X_MAX_KM * 1000.0
    xmax_u = dam_x - X_MIN_KM * 1000.0
    ymin_u = dam_y - Y_MAX_KM * 1000.0
    ymax_u = dam_y - Y_MIN_KM * 1000.0
    W_PX, H_PX = 1400, 480
    dem_raw = np.full((H_PX, W_PX), np.nan, dtype=np.float32)
    with rasterio.open(TERRAIN_TIF) as src:
        reproject(
            rasterio.band(src, 1),
            dem_raw,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=from_bounds(xmin_u, ymin_u, xmax_u, ymax_u, W_PX, H_PX),
            dst_crs="EPSG:32643",
            resampling=Resampling.cubic,
            src_nodata=src.nodata,
            dst_nodata=np.nan,
        )
    dem_rot = dem_raw[:, ::-1].copy()
    if np.isnan(dem_rot).any():
        dem_rot = np.where(np.isnan(dem_rot), float(np.nanmedian(dem_rot)), dem_rot)
    dem_clean = gaussian_filter(median_filter(dem_rot, size=5), sigma=1.6)

    x0_m, y0_m = float(xc.min()), float(yc.min())
    ix = np.round((xc - x0_m) / 60.0).astype(int)
    iy = np.round((yc - y0_m) / 60.0).astype(int)
    nx_f, ny_f = ix.max() + 1, iy.max() + 1

    def to_fine(vals):
        g = np.zeros((ny_f, nx_f), dtype=np.float32)
        g[iy, ix] = vals
        xs_u = np.linspace(xmax_u, xmin_u, W_PX)
        ys_u = np.linspace(ymax_u, ymin_u, H_PX)
        gx_i = np.clip(np.round((xs_u - x0_m) / 60.0).astype(int), 0, nx_f - 1)[None, :]
        gy_i = np.clip(np.round((ys_u - y0_m) / 60.0).astype(int), 0, ny_f - 1)[:, None]
        return gaussian_filter(g[gy_i, gx_i], sigma=1.8)

    u_phi = to_fine(phi_f.astype(np.float32))
    u_off = to_fine(off_f.astype(np.float32))

    river_z = np.zeros(W_PX, dtype=np.float32)
    for c in range(W_PX):
        col_m = u_phi[:, c] > 0.05
        if col_m.any():
            river_z[c] = float(np.percentile(dem_clean[col_m, c], 10))
        else:
            river_z[c] = float(np.percentile(dem_clean[:, c], 15))
    river_z_s = gaussian_filter(river_z, sigma=25.0)[None, :]
    rel_h = dem_clean - river_z_s
    low_hand = ((rel_h >= 0.5) & (rel_h <= 14.0) & (u_phi < 0.02) & (u_off < 0.05)).astype(np.float32)
    u_safe = gaussian_filter(low_hand, sigma=3.5)

    return {
        "prof_f": prof_f,
        "prof_d": prof_d,
        "bed_arr": bed_arr_prof,
        "res_z": res_z,
        "t30_km": t30_km,
        "t60_km": t60_km,
        "x_km": x_km,
        "y_km": y_km,
        "ghsl25": w_ghsl,
        "dem": dem_clean,
        "u_phi": u_phi,
        "u_off": u_off,
        "u_safe": u_safe,
    }


def _add_reach_guides(ax, t30: float, t60: float, shade: bool = True):
    if shade:
        ax.axvspan(0.0, t30, color="#dde5ee", zorder=0.5)
        ax.axvspan(t30, t60, color="#eef2f6", zorder=0.6)
    for xv in (0.0, t30, t60):
        ax.axvline(xv, color=MUTED, lw=0.58, ls="--", zorder=2.0)


def draw_panel_a(ax, dat):
    """Panel a: Dijio valley thalweg elevation profile & upstream reservoir head."""
    bx, zb, _, _, _, _ = dat["bed_arr"]
    res_z = dat["res_z"]
    t30, t60 = dat["t30_km"], dat["t60_km"]

    _add_reach_guides(ax, t30, t60, shade=True)

    # Reservoir prism upstream of dam axis (x in [-0.6, 0.0]) + stylized dam section
    res_poly = mpatches.Polygon(
        [[X_MIN_KM, zb[0]], [0.0, zb[0]], [0.0, res_z], [X_MIN_KM, res_z]],
        closed=True, facecolor=RES_WATER, alpha=0.85, edgecolor="none", zorder=2.5,
    )
    ax.add_patch(res_poly)
    ax.plot([X_MIN_KM, 0.0], [res_z, res_z], color=BLUE, lw=1.0, zorder=3.0)

    # Filled alluvial valley bed profile continuous edge-to-edge across [-0.6, 20.4] km
    bed_x = np.concatenate([[X_MIN_KM], bx, [X_MAX_KM]])
    bed_y = np.concatenate([[zb[0]], zb, [zb[-1]]])
    poly_pts = np.vstack([np.column_stack([bed_x, bed_y]), [[X_MAX_KM, 0.0], [X_MIN_KM, 0.0]]])
    ax.add_patch(mpatches.Polygon(poly_pts, closed=True, facecolor=BED_FILL, edgecolor="none", zorder=2.8))
    ax.plot(bed_x, bed_y, color=SLATE, lw=1.15, zorder=3.5)

    # Dam embankment wall marker at x = 0.0 km
    ax.plot([0.0, 0.0], [zb[0], res_z + 7.0], color="#111827", lw=2.2, zorder=4.2)

    tr = ax.text(0.22, res_z + 2.5, f"Reservoir\n({res_z:.0f} m)", fontsize=4.85, color=BLUE, ha="left", va="bottom", zorder=6)
    tb = ax.text(10.0, 31.0, "Thalweg bed elevation", fontsize=5.0, color=SLATE, ha="center", va="bottom", zorder=6)
    tr._labels_line = tb._labels_line = "any"

    ax.set_xlim(X_MIN_KM, X_MAX_KM)
    ax.set_ylim(0.0, 122.0)
    ax.set_yticks([0, 50, 100])
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xticklabels([])
    ax.set_ylabel("Elevation (m)", labelpad=3.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", lw=0.42, zorder=0)


def draw_panel_b(ax, dat):
    """Panel b: Fair-weather wave first-arrival time (0-20 km) vs official plan."""
    bx, _, a_off, a10, a50, a90 = dat["bed_arr"]
    t30, t60 = dat["t30_km"], dat["t60_km"]

    _add_reach_guides(ax, t30, t60, shade=True)
    ax.axhline(1.0, color="#94a3b8", lw=0.65, ls=":", zorder=1.5)
    th = ax.text(19.9, 1.35, "1 h", fontsize=4.95, color=MUTED, ha="right", va="bottom", zorder=6)
    th._labels_line = "any"

    ax.fill_between(bx, a10, a90, color=BLUE, alpha=0.18, lw=0.0, zorder=2.5)
    ax.plot(bx, a50, color=BLUE, lw=1.45, zorder=4.5)
    ax.plot(bx, a_off, color="white", lw=1.08, ls="-", zorder=5.2)
    ax.plot(bx, a_off, color="#0f172a", lw=0.78, ls="--", zorder=5.4)

    t_a = ax.text(0.5 * t30, 16.0, "FW\n≤ 30 min", fontsize=4.75, color=NAVY, ha="center", va="top", zorder=7)
    t_b = ax.text(0.5 * (t30 + t60), 16.0, "30–60\nmin", fontsize=4.8, color=SLATE, ha="center", va="top", zorder=7)
    t_a._labels_line = t_b._labels_line = "any"

    lh = [
        (mpatches.Patch(facecolor=BLUE, alpha=0.22, edgecolor="none"), Line2D([0], [0], color=BLUE, lw=1.45)),
        Line2D([0], [0], color="#0f172a", lw=0.80, ls="--"),
    ]
    ax.legend(
        lh,
        ["Fair-weather (10–90%)", "Official"],
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="upper left", bbox_to_anchor=(0.24, 1.01), frameon=False, ncol=2,
        columnspacing=0.9, handlelength=1.5, handletextpad=0.35, fontsize=5.0,
    )

    ax.set_xlim(X_MIN_KM, X_MAX_KM)
    ax.set_ylim(0.0, 16.8)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xticklabels([])
    ax.set_ylabel("Arrival time (h)", labelpad=3.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", lw=0.42, zorder=0)


def draw_panel_c(ax, dat):
    """Panel c: Longitudinal 95th-percentile peak flood depth (0-20 km)."""
    xf, off_f, f10, f50, f90 = dat["prof_f"]
    xd, off_d, d10, d50, d90 = dat["prof_d"]
    t30, t60 = dat["t30_km"], dat["t60_km"]

    _add_reach_guides(ax, t30, t60, shade=True)
    ax.axhline(0.5, color="#94a3b8", lw=0.65, ls=":", zorder=1.5)
    tt = ax.text(12.5, 0.42, "0.5 m", fontsize=4.95, color=MUTED, ha="center", va="top", zorder=6)
    tt._labels_line = "any"

    ax.fill_between(xf, f10, f90, color=BLUE, alpha=0.18, lw=0.0, zorder=2.5)
    ax.fill_between(xd, d10, d90, color=VERMILION, alpha=0.18, lw=0.0, zorder=2.6)

    ax.plot(xf, f50, color=BLUE, lw=1.45, zorder=4.5)
    ax.plot(xd, d50, color=VERMILION, lw=1.45, zorder=4.8)
    ax.plot(xf, off_f, color="white", lw=1.08, ls="-", zorder=5.2)
    ax.plot(xf, off_f, color="#0f172a", lw=0.78, ls="--", zorder=5.4)
    ax.plot(xd, off_d, color="white", lw=1.08, ls="-", zorder=5.2)
    ax.plot(xd, off_d, color="#0f172a", lw=0.78, ls="--", zorder=5.4)

    ax.set_xlim(X_MIN_KM, X_MAX_KM)
    ax.set_ylim(0.0, 4.35)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xticklabels([])
    ax.set_ylabel("Peak depth (m)", labelpad=3.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        (mpatches.Patch(facecolor=BLUE, alpha=0.22, edgecolor="none"), Line2D([0], [0], color=BLUE, lw=1.45)),
        (mpatches.Patch(facecolor=VERMILION, alpha=0.22, edgecolor="none"), Line2D([0], [0], color=VERMILION, lw=1.45)),
        Line2D([0], [0], color="#0f172a", lw=0.80, ls="--"),
    ]
    ax.legend(
        lh,
        ["Fair-weather (10–90%)", "Design-flood (10–90%)", "Official"],
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="upper right", frameon=False, ncol=3,
        columnspacing=0.85, handlelength=1.5, handletextpad=0.35, fontsize=5.0,
    )


def draw_panel_d(ax, dat):
    """Panel d: Real Dijio 2D plan view (N down, flow left->right aligned 1:1 with a-c)."""
    dem = dat["dem"]
    u_phi = dat["u_phi"]
    u_off = dat["u_off"]
    u_safe = dat["u_safe"]
    t30, t60 = dat["t30_km"], dat["t60_km"]

    ls = LightSource(azdeg=315, altdeg=42)
    hs = ls.hillshade(dem, vert_exag=1.6, dx=15.0, dy=15.0)
    hs_rgb = np.repeat((0.82 + 0.16 * hs)[:, :, None], 3, axis=2)
    ax.imshow(
        hs_rgb,
        extent=(X_MIN_KM, X_MAX_KM, Y_MIN_KM, Y_MAX_KM),
        origin="lower",
        aspect="equal",
        interpolation="bilinear",
        rasterized=True,
        zorder=1,
    )

    xg = np.linspace(X_MIN_KM, X_MAX_KM, dem.shape[1])
    yg = np.linspace(Y_MIN_KM, Y_MAX_KM, dem.shape[0])
    levels_dem = np.arange(np.floor(dem.min() / 15.0) * 15.0, np.ceil(dem.max() / 15.0) * 15.0, 15.0)
    cs_dem = ax.contour(xg, yg, dem, levels=levels_dem, colors="#b8c0c8", linewidths=0.30, alpha=0.55, zorder=1.5)
    cs_dem.set_rasterized(True)

    ax.contourf(xg, yg, u_safe, levels=[0.45, 1.5], colors=[SAGE_SAFE], alpha=0.28, zorder=2.0)
    ax.contour(xg, yg, u_safe, levels=[0.45], colors=[SAGE_EDGE], linewidths=0.45, linestyles=":", zorder=2.2)

    ax.contourf(xg, yg, u_phi, levels=[0.10, 0.50], colors=[VERMILION], alpha=0.88, zorder=3.0)
    ax.contourf(xg, yg, u_phi, levels=[0.50, 1.50], colors=[NAVY], alpha=0.92, zorder=3.4)
    ax.contour(xg, yg, u_off, levels=[0.50], colors=["white"], linewidths=1.30, zorder=4.0)
    ax.contour(xg, yg, u_off, levels=[0.50], colors=["#0f172a"], linewidths=0.72, zorder=4.2)

    for xv in (0.0, t30, t60):
        ax.axvline(xv, color=MUTED, lw=0.58, ls="--", zorder=4.5)

    xk, yk, w = dat["x_km"], dat["y_km"], dat["ghsl25"]
    keep = (xk >= X_MIN_KM + 0.15) & (xk <= X_MAX_KM - 0.15) & (yk >= Y_MIN_KM + 0.15) & (yk <= Y_MAX_KM - 0.15) & (w >= 25.0)
    sz = np.clip(1.6 + 0.25 * np.sqrt(w[keep]), 1.8, 7.2)
    ax.scatter(xk[keep], yk[keep], s=sz, facecolor="#111827", edgecolor="white", lw=0.25, alpha=0.80, zorder=5.2, rasterized=True)

    ax.scatter([0.0], [0.0], s=32, marker="^", facecolor="#111111", edgecolor="white", lw=0.65, zorder=6.5)
    td = ax.text(0.48, 1.38, "Dijio Dam", fontsize=5.2, fontweight="bold", color="#111111", ha="left", va="bottom", zorder=7)
    ax.plot([0.08, 0.45], [0.11, 1.34], color="#334155", lw=0.55, zorder=6.8)
    td._labels_line = "any"

    ax.annotate("", xy=(19.55, -1.62), xytext=(19.55, -0.58),
                arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color="#111111", lw=0.85), zorder=7)
    tn = ax.text(19.55, -0.45, "N", fontsize=5.5, fontweight="bold", color="#111111", ha="center", va="bottom", zorder=7)
    tn._labels_line = "any"

    ax.plot([16.8, 18.8], [-1.35, -1.35], color="#111111", lw=1.15, zorder=7)
    ts = ax.text(17.8, -1.16, "2 km", fontsize=5.1, color="#111111", ha="center", va="bottom", zorder=7)
    ts._labels_line = "any"

    leg_h = [
        Line2D([0], [0], color="#0f172a", lw=0.95, label="Official"),
        mpatches.Patch(facecolor=NAVY, edgecolor="none", label=r"Core ($\phi$ ≥ 0.50)"),
        mpatches.Patch(facecolor=VERMILION, edgecolor="none", label=r"Margin ($\phi$ ≥ 0.10)"),
        mpatches.Patch(facecolor=SAGE_SAFE, alpha=0.28, edgecolor=SAGE_EDGE, ls=":", lw=0.65, label="Low-HAND safe"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#111827", markeredgecolor="white", ms=3.4, label="GHSL 2025"),
    ]
    ax.legend(handles=leg_h, loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=5, frameon=False,
              borderpad=0.0, columnspacing=0.9, handlelength=1.2, handletextpad=0.35, fontsize=5.0)

    ax.set_xlim(X_MIN_KM, X_MAX_KM)
    ax.set_ylim(Y_MIN_KM, Y_MAX_KM)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([-2, 0, 2, 4])
    ax.set_xlabel("Distance downstream (km)", labelpad=2.5)
    ax.set_ylabel("Cross-valley (km)", labelpad=3.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    dat = load_dijio_data()
    fig = plt.figure(figsize=(183.0 / 25.4, 172.0 / 25.4), facecolor="white")

    # Shared x0=0.078, width=0.892 across ALL 4 geophysical panels (0.892*183*(7.2/21.0)/172 = 0.325)
    ax_a = fig.add_axes([0.078, 0.835, 0.892, 0.138])
    ax_b = fig.add_axes([0.078, 0.656, 0.892, 0.155])
    ax_c = fig.add_axes([0.078, 0.436, 0.892, 0.196])
    ax_d = fig.add_axes([0.078, 0.060, 0.892, 0.325])

    draw_panel_a(ax_a, dat)
    draw_panel_b(ax_b, dat)
    draw_panel_c(ax_c, dat)
    draw_panel_d(ax_d, dat)

    for ax, lbl in zip((ax_a, ax_b, ax_c, ax_d), ("a", "b", "c", "d")):
        pos = ax.get_position()
        fig.text(0.015, pos.y1 + 0.005, lbl, fontsize=8.8, fontweight="bold", color="#111111", va="top", ha="left")

    pdf_path = OUT_DIR / "figS5_conceptual_framework.pdf"
    png_path = OUT_DIR / "figS5_conceptual_framework.png"
    art_png = ART_DIR / "figS5_conceptual_framework.png"
    art_grey = ART_DIR / "figS5_conceptual_framework_grey.png"

    fig.savefig(pdf_path, dpi=300, facecolor="white")
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(art_png, dpi=300, facecolor="white")

    img = Image.open(art_png).convert("RGB")
    arr = np.asarray(img, dtype=float)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8)).convert("RGB").save(art_grey)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import nature_audit
    n_issues = nature_audit.audit(fig, "figS5_conceptual_framework", pdf_path=pdf_path)
    plt.close(fig)
    print(f"PDF_SIZE_KB: {pdf_path.stat().st_size / 1024.0:.1f}")
    return 1 if n_issues > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
