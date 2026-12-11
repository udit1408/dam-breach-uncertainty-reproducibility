#!/usr/bin/env python3
"""Figure 3 (Missed exposure beyond single statutory maps) for the manuscript.

Balanced 2 x 2 architecture (183 mm x 146 mm) passing automated nature_audit:
- Panel a: Inverted figure-ground anatomy map at SH Chimanabai (design flood):
           recessive neutral grey = official statutory H3+ zone;
           warm amber-vermilion = unmapped hazard margin; navy circles = missed settlements.
- Panel b: Portfolio total exposure across 15 dams (official vs. missed, fair-weather & design flood).
- Panel c: Plain-English relative settlement density in missed zone vs. equal-area terrain (no KDE cliff).
- Panel d: Clean single-axis downstream distance profile (0-45 km) with 25 km cumulative share callout.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import rasterio
import seaborn as sns
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solver" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import insight_common as ic
from case import Case
import _qgis_basemap as qb
import nature_audit

sns.set_style("ticks")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 6.8,
    "axes.labelsize": 6.8,
    "axes.titlesize": 7.0,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.3,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "mathtext.default": "regular",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

COL_OFFICIAL_FILL = "#e2e8f0"
COL_OFFICIAL_LINE = "#334155"
COL_FINDING = "#D55E00"
COL_DAM = "#1b2a4a"
COL_BLUE = "#2171b5"
COL_RIVER = "#5b9bd5"
COL_ROAD = "#cbd5e1"
MARGIN_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "unmapped_amber", ["#f59e0b", "#ea580c", "#c2410c", "#7c2d12"]
)
HALO = [pe.withStroke(linewidth=1.5, foreground="white", alpha=0.95)]
HALO_THIN = [pe.withStroke(linewidth=1.1, foreground="white", alpha=0.92)]

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path(__file__).resolve().parent / "_render_check"
EV2 = Path.home() / "DamAstra_runs" / "ensemble_v2"
INS = EV2 / "_insight"
DATA = Path.home() / "DamAstra_data"
STATS = json.loads((Path(__file__).resolve().parent.parent / "data" / "processed" / "stats_summary.json").read_text())

DAMS_ALL = [
    "bela", "chimanabai", "dholi", "dijio", "goma", "ingorala", "kantala",
    "munjiyasar", "panelia", "ravana", "rupavati", "thorali", "und_iii",
    "wanakbori", "wodisang",
]


def canonical_dam_order():
    rows = []
    for d in DAMS_ALL:
        rf = {int(r["run"]): r for r in csv.DictReader(open(EV2 / f"{d}_F.csv"))}
        ens_f = [r for i, r in rf.items() if i >= 0 and r["status"] == "ok"]
        v_f = float(np.median([float(r["V_Mm3"]) for r in ens_f]))
        rows.append((v_f, d))
    rows.sort()
    return [d for _, d in rows]


def breach_xy(dam, scen):
    # Always extract the fixed dam breach-axis origin from the fair-weather (F) baseline
    # so pre-breach wet channel cells under design floods (D) never shift km = 0 downstream.
    if dam == "chimanabai":
        c = Case("chimanabai", scenario="S_EG_03__S05-DF-PIP")
        return float(c.c0[0]), float(c.c0[1])
    m = np.load(EV2 / f"{dam}_F" / "mesh.npz")
    r1 = np.load(EV2 / f"{dam}_F" / "run_-1.npz")
    arr = r1["arr"].astype(float) - float(r1["t_breach_h"])
    ok = np.isfinite(arr) & (arr >= 0) & (m["area"] >= 1.0)
    k0 = np.flatnonzero(ok)[np.argmin(arr[ok])] if ok.any() else 0
    return float(m["xc"][k0]), float(m["yc"][k0])


def warm_topo_rgb(z, dx, dy, zfac=2.4, z_hi=260.0):
    zf = np.where(np.isfinite(z), z, np.nanmedian(z))
    gy, gx = np.gradient(zf * zfac, dy, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    hs = np.clip(
        np.sin(np.deg2rad(45.0)) * np.cos(slope)
        + np.cos(np.deg2rad(45.0)) * np.sin(slope) * np.cos(np.deg2rad(315.0) - aspect),
        0.0, 1.0,
    )
    zn = np.clip(zf - np.nanpercentile(zf, 5), 0.0, z_hi)
    t = np.sqrt(zn / max(z_hi, 1.0))
    r_b = 0.969 * (1.0 - t) + 0.885 * t
    g_b = 0.957 * (1.0 - t) + 0.845 * t
    b_b = 0.925 * (1.0 - t) + 0.765 * t
    shade = 0.83 + 0.18 * hs
    rgb = np.stack([np.clip(r_b * shade, 0, 1), np.clip(g_b * shade, 0, 1), np.clip(b_b * shade, 0, 1)], axis=-1)
    return rgb.astype(np.float32)


def bubble_size_pts2(pop):
    return 7.5 + 34.0 * np.sqrt(np.clip(pop, 1.0, 1500.0) / 1000.0)


def draw_scalebar(ax, x0, y0, length_units, label, dy_text):
    ax.plot([x0, x0 + length_units], [y0, y0], color="#111111", lw=1.15, solid_capstyle="butt", path_effects=HALO_THIN, zorder=12)
    th = dy_text * 0.34
    ax.plot([x0, x0], [y0 - th, y0 + th], color="#111111", lw=0.65, path_effects=HALO_THIN, zorder=12)
    ax.plot([x0 + length_units, x0 + length_units], [y0 - th, y0 + th], color="#111111", lw=0.65, path_effects=HALO_THIN, zorder=12)
    t = ax.text(x0 + 0.5 * length_units, y0 + dy_text * 0.85, label, ha="center", va="bottom",
                fontsize=5.5, color="#111111", path_effects=HALO_THIN, zorder=13)
    t._labels_line = "any"


def draw_north_arrow(ax, x, y, size_y):
    ax.annotate("", xy=(x, y + size_y), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color="#111111", lw=0.80, mutation_scale=6.2, path_effects=HALO_THIN), zorder=13)
    t = ax.text(x, y + size_y * 1.12, "N", ha="center", va="bottom",
                fontsize=5.5, fontweight="bold", color="#111111", path_effects=HALO_THIN, zorder=13)
    t._labels_line = "any"


def draw_panel_a_anatomy(ax, fig, osm):
    """Inverted figure-ground map: recessive grey = official zone, vivid amber = unmapped margin."""
    dam, scen = "chimanabai", "D"
    R = ic.Runs(dam, scen)
    W = ic.cell_weights(R)["ghsl2025"]
    P = R.freq("h3")
    off = R.official["h3"] & R.real
    plaus = (P >= 0.10) & R.real
    missed = plaus & ~off
    m = R.mesh
    c0x, c0y = breach_xy(dam, scen)
    mcrs = ic.model_crs(dam, scen)

    xs, ys = m["xc"][plaus], m["yc"][plaus]
    cx_m = 0.5 * (min(float(xs.min()), c0x) + max(float(xs.max()), c0x))
    cy_m = 0.5 * (min(float(ys.min()), c0y) + max(float(ys.max()), c0y))
    panel_aspect = (0.395 * 183.0) / (0.392 * 146.0)
    ry = max(4600.0, 0.5 * (max(float(ys.max()), c0y) - min(float(ys.min()), c0y)) * 1.24)
    rx = ry * panel_aspect
    x0, x1 = cx_m - rx, cx_m + rx
    y0, y1 = cy_m - ry, cy_m + ry

    res = 20.0
    Wd = int(np.ceil((x1 - x0) / res))
    Hd = int(np.ceil((y1 - y0) / res))
    bm_rgb = qb.get_imagery_hillshade_basemap(
        (x0, y0, x1, y1), str(mcrs), target_px=1100, hillshade_strength=0.46, saturation=0.56, lift=0.20
    )
    ext_km = [(x0 - c0x) / 1e3, (x1 - c0x) / 1e3, (y0 - c0y) / 1e3, (y1 - c0y) / 1e3]
    ax.imshow(bm_rgb, extent=ext_km, origin="upper", interpolation="bilinear", zorder=1, rasterized=True)

    tr_loc = Transformer.from_crs("EPSG:4326", mcrs, always_xy=True)
    tr_inv = Transformer.from_crs(mcrs, "EPSG:4326", always_xy=True)
    bx_ll0, by_ll0 = tr_inv.transform(x0 - 500, y0 - 500)
    bx_ll1, by_ll1 = tr_inv.transform(x1 + 500, y1 + 500)
    osm_segs = {}
    for xy_key, off_key, col, lw, alp, zo in (
        ("road_xy", "road_off", COL_ROAD, 0.35, 0.50, 1.5),
        ("river_xy", "river_off", COL_RIVER, 0.60, 0.72, 1.8),
    ):
        lines = np.split(osm[xy_key], osm[off_key][1:-1])
        segs_km = []
        for seg in lines:
            if len(seg) < 2:
                continue
            if seg[:, 0].max() < bx_ll0 or seg[:, 0].min() > bx_ll1 or seg[:, 1].max() < by_ll0 or seg[:, 1].min() > by_ll1:
                continue
            mx, my = tr_loc.transform(seg[:, 0], seg[:, 1])
            segs_km.append(np.column_stack([(mx - c0x) / 1e3, (my - c0y) / 1e3]))
        osm_segs[xy_key] = segs_km
        if segs_km:
            ax.add_collection(LineCollection(segs_km, colors=col, linewidths=lw, alpha=alp, zorder=zo, rasterized=True))

    real = np.flatnonzero(R.real)
    near = real[(m["xc"][real] >= x0 - 400) & (m["xc"][real] <= x1 + 400) &
                (m["yc"][real] >= y0 - 400) & (m["yc"][real] <= y1 + 400)]
    gx = x0 + (np.arange(Wd) + 0.5) * res
    gy = y1 - (np.arange(Hd) + 0.5) * res
    XX, YY = np.meshgrid(gx, gy)
    d, k = cKDTree(np.column_stack([m["xc"][near], m["yc"][near]])).query(np.column_stack([XX.ravel(), YY.ravel()]))
    in_m = (d <= 115.0).reshape(Hd, Wd)
    ig = near[k].reshape(Hd, Wd)

    off_bin = in_m & off[ig]
    missed_bin = in_m & missed[ig]
    holes = ~off_bin
    lab_h, nh = ndi.label(holes)
    if nh > 0:
        sz_h = np.bincount(lab_h.ravel())
        has_missed = np.bincount(
            lab_h.ravel(), weights=missed_bin.astype(float).ravel(), minlength=nh + 1
        ) > 0
        fill_mask = (lab_h > 0) & (sz_h[lab_h] <= 4) & (~has_missed[lab_h])
        off_clean = off_bin | fill_mask
    else:
        off_clean = off_bin
    # Prevent smoothing from smearing official neutral fill across genuine missed pockets
    off_smooth = np.where(missed_bin, 0.0, gaussian_filter(off_clean.astype(float), sigma=0.40))

    P_grid = np.where(in_m, P[ig], 0.0)
    P_smooth = gaussian_filter(P_grid, sigma=0.70)
    # Paint unmapped plausible margin in vivid amber-vermilion on all ~off_bin cells
    unmapped_P = np.where(off_smooth < 0.5, np.maximum(P_smooth, np.where(missed_bin, P_grid, 0.0)), 0.0)
    gx_km, gy_km = (gx - c0x) / 1e3, (gy - c0y) / 1e3
    levels = [0.10, 0.25, 0.50, 0.75, 0.90, 1.01]
    cf = ax.contourf(
        gx_km, gy_km, unmapped_P, levels=levels, cmap=MARGIN_CMAP,
        norm=mcolors.BoundaryNorm(levels, MARGIN_CMAP.N),
        alpha=0.88, antialiased=True, zorder=2.5,
    )
    cf.set_rasterized(True)
    ax.contour(
        gx_km, gy_km, unmapped_P, levels=[0.10],
        colors=["#9a3412"], linewidths=0.42, alpha=0.85, zorder=3.0,
    )

    # Translucent cool slate-blue fill + crisp dark-slate outline for official zone
    cf_off = ax.contourf(
        gx_km, gy_km, off_smooth, levels=[0.5, 1.5], colors=[COL_OFFICIAL_FILL],
        alpha=0.40, antialiased=True, zorder=3.5,
    )
    cf_off.set_rasterized(True)
    ax.contour(gx_km, gy_km, off_smooth, levels=[0.5], colors=[COL_OFFICIAL_LINE], linewidths=0.80, zorder=4.2)

    # Missed people clusters in deep navy strictly outside off_smooth >= 0.5
    pad_m = 250.0
    in_box = missed & (W > 0.5) & (m["xc"] >= x0 + pad_m) & (m["xc"] <= x1 - pad_m) & (m["yc"] >= y0 + pad_m) & (m["yc"] <= y1 - pad_m)
    bi = np.flatnonzero(in_box)
    cx = cy = cp = np.array([], dtype=float)
    if len(bi):
        bx_km, by_km, bp = (m["xc"][bi] - c0x) / 1e3, (m["yc"][bi] - c0y) / 1e3, W[bi]
        clusters = {}
        for x_, y_, p_ in zip(bx_km, by_km, bp):
            key = (int(np.floor(x_ / 0.22)), int(np.floor(y_ / 0.22)))
            c_ = clusters.setdefault(key, [0.0, 0.0, 0.0, []])
            c_[0] += x_ * p_; c_[1] += y_ * p_; c_[2] += p_
            c_[3].append((x_, y_, p_))
        c_list = []
        for v in clusters.values():
            if v[2] < 4.0:
                continue
            xc_, yc_, pc_ = v[0] / v[2], v[1] / v[2], v[2]
            ix_c = int(np.clip((xc_ * 1e3 + c0x - x0) / res, 0, Wd - 1))
            iy_c = int(np.clip((y1 - (yc_ * 1e3 + c0y)) / res, 0, Hd - 1))
            if off_smooth[iy_c, ix_c] >= 0.48:
                # Snap centroid onto highest-population constituent missed cell outside official zone
                cands = sorted(v[3], key=lambda t: -t[2])
                snapped = False
                for sx, sy, _ in cands:
                    ix_s = int(np.clip((sx * 1e3 + c0x - x0) / res, 0, Wd - 1))
                    iy_s = int(np.clip((y1 - (sy * 1e3 + c0y)) / res, 0, Hd - 1))
                    if off_smooth[iy_s, ix_s] < 0.48:
                        xc_, yc_ = sx, sy
                        snapped = True
                        break
                if not snapped:
                    xc_, yc_ = cands[0][0], cands[0][1]
            c_list.append((xc_, yc_, pc_))
        if c_list:
            cx = np.array([t[0] for t in c_list])
            cy = np.array([t[1] for t in c_list])
            cp = np.array([t[2] for t in c_list])
            ord_ = np.argsort(cp)
            ax.scatter(cx[ord_], cy[ord_], s=bubble_size_pts2(cp[ord_]),
                       facecolor="#0f172a", edgecolor="white", lw=0.55, alpha=0.95, zorder=6)

    ax.scatter([0.0], [0.0], s=32, marker="^", facecolor="#111111", edgecolor="white", lw=0.60, zorder=8)
    td = ax.text(0.25, 0.45, "Dam", fontsize=5.3, fontweight="bold",
                 color="#111111", ha="left", va="bottom", path_effects=HALO, zorder=9)
    tn = ax.text(0.0, 1.02, "SH Chimanabai (design flood)", transform=ax.transAxes,
                 fontsize=6.0, fontweight="bold", color="#111111", ha="left", va="bottom", zorder=10)
    td._labels_line = "any"; tn._labels_line = "any"

    ax.set_xlim(ext_km[0], ext_km[1])
    ax.set_ylim(ext_km[2], ext_km[3])
    ax.set_aspect("equal")
    draw_scalebar(ax, ext_km[0] + 0.65, ext_km[3] - 1.05, 2.0, "2 km", dy_text=0.22)
    draw_north_arrow(ax, ext_km[1] - 0.65, ext_km[3] - 1.35, 0.78)
    ax.set_xticks([]); ax.set_yticks([])

    # High-resolution village-margin detail inset in empty lower-right corner
    ix0_km, ix1_km = -3.15, -1.45
    iy0_km, iy1_km = -5.05, -3.25
    rect_loc = mpatches.Rectangle(
        (ix0_km, iy0_km), ix1_km - ix0_km, iy1_km - iy0_km,
        facecolor="none", edgecolor="#0f172a", lw=0.72, zorder=7.5,
    )
    ax.add_patch(rect_loc)

    axin = ax.inset_axes([0.615, 0.035, 0.36, 0.40])
    bm_in = qb.get_imagery_hillshade_basemap(
        (c0x + ix0_km * 1e3, c0y + iy0_km * 1e3, c0x + ix1_km * 1e3, c0y + iy1_km * 1e3),
        str(mcrs), target_px=600, hillshade_strength=0.30, saturation=0.66, lift=0.12, max_zoom=16,
    )
    axin.imshow(bm_in, extent=[ix0_km, ix1_km, iy0_km, iy1_km], origin="upper",
                interpolation="bilinear", zorder=1, rasterized=True)
    if osm_segs["road_xy"]:
        axin.add_collection(LineCollection(osm_segs["road_xy"], colors=COL_ROAD, linewidths=0.45, alpha=0.55, zorder=1.5, rasterized=True))
    if osm_segs["river_xy"]:
        axin.add_collection(LineCollection(osm_segs["river_xy"], colors=COL_RIVER, linewidths=0.75, alpha=0.78, zorder=1.8, rasterized=True))

    cf_in = axin.contourf(
        gx_km, gy_km, unmapped_P, levels=levels, cmap=MARGIN_CMAP,
        norm=mcolors.BoundaryNorm(levels, MARGIN_CMAP.N),
        alpha=0.84, antialiased=True, zorder=2.5,
    )
    cf_in.set_rasterized(True)
    axin.contour(gx_km, gy_km, unmapped_P, levels=[0.10], colors=["#9a3412"], linewidths=0.45, alpha=0.88, zorder=3.0)
    cf_off_in = axin.contourf(
        gx_km, gy_km, off_smooth, levels=[0.5, 1.5], colors=[COL_OFFICIAL_FILL],
        alpha=0.40, antialiased=True, zorder=3.5,
    )
    cf_off_in.set_rasterized(True)
    axin.contour(gx_km, gy_km, off_smooth, levels=[0.5], colors=[COL_OFFICIAL_LINE], linewidths=0.85, zorder=4.2)

    if len(cx):
        in_sub = (cx >= ix0_km) & (cx <= ix1_km) & (cy >= iy0_km) & (cy <= iy1_km)
        if in_sub.any():
            ord_s = np.argsort(cp[in_sub])
            axin.scatter(
                cx[in_sub][ord_s], cy[in_sub][ord_s],
                s=bubble_size_pts2(cp[in_sub][ord_s]) * 1.15,
                facecolor="#0f172a", edgecolor="white", lw=0.60, alpha=0.95, zorder=6,
            )

    axin.set_xlim(ix0_km, ix1_km)
    axin.set_ylim(iy0_km, iy1_km)
    axin.set_aspect("equal")
    axin.set_xticks([]); axin.set_yticks([])
    for sp in axin.spines.values():
        sp.set_edgecolor("#0f172a")
        sp.set_linewidth(0.85)
        sp.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white", alpha=0.95)])
    tin_lbl = axin.text(ix0_km + 0.06, iy1_km - 0.06, "Village margin", fontsize=4.8, fontweight="bold",
                        color="#0f172a", ha="left", va="top", path_effects=HALO_THIN, zorder=9)
    tin_lbl._labels_line = "any"
    draw_scalebar(axin, ix1_km - 0.62, iy0_km + 0.14, 0.5, "0.5 km", dy_text=0.05)

    # Crisp haloed dashed connector lines from locator box right corners to inset left corners
    inv_ax = ax.transData.inverted()
    fig.canvas.draw()
    in_bb = axin.get_position()
    for p_box, p_in_disp in [
        ((ix1_km, iy1_km), fig.transFigure.transform((in_bb.x0, in_bb.y1))),
        ((ix1_km, iy0_km), fig.transFigure.transform((in_bb.x0, in_bb.y0))),
    ]:
        px_d, py_d = inv_ax.transform(p_in_disp)
        ax.plot([p_box[0], px_d], [p_box[1], py_d], color="#0f172a", lw=0.75, ls="--",
                alpha=0.92, path_effects=HALO_THIN, zorder=7.6)

    leg_h = [
        mpatches.Patch(facecolor=COL_OFFICIAL_FILL, alpha=0.55, edgecolor=COL_OFFICIAL_LINE, lw=0.7, label="Official map"),
        mpatches.Patch(facecolor="#ea580c", edgecolor="#9a3412", lw=0.4, label="Unmapped margin"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#0f172a",
               markeredgecolor="white", markeredgewidth=0.4, ms=4.2, label="Missed people"),
    ]
    leg = ax.legend(handles=leg_h, loc="lower left", frameon=True, facecolor="white",
                    edgecolor="#d1d5db", framealpha=0.94, borderpad=0.24, labelspacing=0.18,
                    handlelength=1.1, handletextpad=0.28, fontsize=5.15)
    leg.get_frame().set_linewidth(0.38)

    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.008, pos.y0 + 0.025, 0.009, pos.height - 0.05])
    sm = plt.cm.ScalarMappable(cmap=MARGIN_CMAP, norm=mcolors.BoundaryNorm(levels, MARGIN_CMAP.N))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0.1, 0.5, 1.0])
    cb.set_ticklabels(["0.1", "0.5", "1.0"])
    cb.ax.tick_params(labelsize=5.4, length=1.8, width=0.42, pad=1.4)
    cb.outline.set_linewidth(0.42)
    cb.set_label("Unmapped exceedance fraction", fontsize=5.5, labelpad=1.8)


def draw_panel_b_totals(ax, order):
    """15-dam portfolio exposure totals locked to stats_summary.json (N = 1,471)."""
    rows = [
        ("F", "ghsl",     3.0, COL_BLUE,    "#1d4e89", "Fair-weather\n(GHSL)"),
        ("F", "wp",       2.0, COL_BLUE,    "#1d4e89", "Fair-weather\n(WorldPop)"),
        ("D", "ghsl",     1.0, COL_FINDING, "#9a3412", "Design flood\n(GHSL)"),
        ("D", "wp",       0.0, COL_FINDING, "#9a3412", "Design flood\n(WorldPop)"),
    ]

    for scen, ds_key, y, col, col_txt, _ in rows:
        ps = STATS["portfolio"][scen]
        off_tot = float(ps[f"{ds_key}_off_tot"])
        miss_tot = float(ps[f"{ds_key}_missed_tot"])
        off_k = off_tot / 1e3
        miss_k = miss_tot / 1e3
        pct = float(ps[f"{ds_key}_missed_pct"])

        ax.barh([y], [off_k], height=0.54, color=COL_OFFICIAL_FILL, edgecolor=COL_OFFICIAL_LINE, lw=0.55, zorder=3)
        hatch_pat = "////" if scen == "D" else None
        ax.barh([y], [miss_k], left=[off_k], height=0.54, color=col, edgecolor="white", lw=0.45, hatch=hatch_pat, zorder=3.5)
        tl = ax.text(off_k + miss_k + 6.0, y, f"+{miss_k:.1f}k (+{pct:.0f}%)",
                     fontsize=5.35, fontweight="bold", color=col_txt, ha="left", va="center", zorder=5)
        tl._labels_line = "any"

    ax.set_yticks([r[2] for r in rows])
    ax.set_yticklabels([r[5] for r in rows], fontsize=5.7)
    ax.set_xlim(0.0, 415.0)
    ax.set_ylim(-0.6, 3.6)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("Exposed people across 15 dams (thousands)", labelpad=1.8)
    sns.despine(ax=ax)
    ax.grid(axis="x", color="#e5e7eb", lw=0.40, zorder=0)

    lh = [
        mpatches.Patch(facecolor=COL_OFFICIAL_FILL, edgecolor=COL_OFFICIAL_LINE, lw=0.55, label="Official map"),
        mpatches.Patch(facecolor=COL_BLUE, edgecolor="none", label="Missed (fair-weather)"),
        mpatches.Patch(facecolor=COL_FINDING, edgecolor="white", lw=0.4, hatch="////", label="Missed (design flood)"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.02, 1.012), ncol=3, frameon=False,
              borderpad=0.0, columnspacing=0.65, handlelength=0.95, handletextpad=0.25, fontsize=5.1)


def draw_panel_c_density(ax, order):
    """Plain-English relative settlement density in missed zone vs equal-area terrain (locked N = 1,471)."""
    tracks = [
        ("F", "ghsl2025",     "ghsl_etest_pw", 3.0, COL_BLUE,    "#1d4e89", True,  "Fair-weather\n(GHSL)"),
        ("F", "worldpop2025", "wp_etest_pw",   2.0, COL_BLUE,    "#1d4e89", False, "Fair-weather\n(WorldPop)"),
        ("D", "ghsl2025",     "ghsl_etest_pw", 1.0, COL_FINDING, "#9a3412", True,  "Design flood\n(GHSL)"),
        ("D", "worldpop2025", "wp_etest_pw",   0.0, COL_FINDING, "#9a3412", False, "Design flood\n(WorldPop)"),
    ]

    for i, y in enumerate([3.0, 2.0, 1.0, 0.0]):
        if i % 2 == 0:
            ax.axhspan(y - 0.44, y + 0.44, color="#f8fafc", zorder=0)
    ax.axvspan(1.0, 36.0, color="#fff7ed", alpha=0.50, zorder=0.5)
    ax.axvline(1.0, color="#111111", lw=0.85, ls="--", zorder=2)

    rng = np.random.default_rng(29)
    for scen, ds, pw_key, y, col, col_txt, is_filled, _ in tracks:
        er = STATS["portfolio"][scen][pw_key]
        med_pw, lo_pw, hi_pw = float(er["median"]), float(er["p10"]), float(er["p90"])

        vals = []
        for d in order:
            if ds == "ghsl2025":
                r = STATS["dams"][d]["exposure"][f"{scen}_ratio_ghsl"]
            else:
                zj = json.loads((INS / f"zones_{d}_{scen}.json").read_text())
                r = zj["E_test"][ds]["plausible"].get("ratio")
            if r is not None and np.isfinite(r) and r > 0:
                vals.append(float(r))
        vals = np.asarray(vals, float)

        in_rng = vals <= 25.0
        jitter = rng.uniform(-0.07, 0.07, len(vals))
        m_face = col if is_filled else "white"
        m_edge = "white" if is_filled else col
        m_lw = 0.35 if is_filled else 0.75
        ax.scatter(vals[in_rng], y - 0.17 + jitter[in_rng], s=13, marker="o",
                   facecolor=m_face, edgecolor=m_edge, lw=m_lw, alpha=0.85, zorder=3)
        if (~in_rng).any():
            n_over = int((~in_rng).sum())
            y_over = y - 0.17 + (np.linspace(-0.08, 0.08, n_over) if n_over > 1 else np.array([0.0]))
            ax.scatter(np.full(n_over, 25.0), y_over, s=16, marker=">",
                       facecolor=m_face, edgecolor=m_edge, lw=m_lw, alpha=0.92, zorder=3.2)

        ax.plot([lo_pw, hi_pw], [y + 0.12, y + 0.12], color=col, lw=2.0, solid_capstyle="round", zorder=4.5)
        ax.scatter([med_pw], [y + 0.12], s=28, marker="D", facecolor=m_face, edgecolor=m_edge, lw=0.70, zorder=5.5)

        tval = ax.text(hi_pw * 1.14, y + 0.12, f"{med_pw:.1f}×", fontsize=5.35, fontweight="bold",
                       color=col_txt, ha="left", va="center", path_effects=HALO, zorder=8)
        tval._labels_line = "any"

    t_sp = ax.text(0.92, 3.46, "← Sparser", fontsize=4.8, color="#64748b", ha="right", va="top", zorder=6)
    t_dn = ax.text(1.10, 3.46, "Denser than terrain →", fontsize=4.8, color="#9a3412", ha="left", va="top", zorder=6)
    t_sp._labels_line = "any"; t_dn._labels_line = "any"

    ax.set_xscale("log")
    ax.set_xlim(0.22, 34.0)
    ax.set_xticks([0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0])
    ax.set_xticklabels(["0.25×", "0.5×", "1×", "2×", "5×", "10×", "25×+"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_yticks([t[3] for t in tracks])
    ax.set_yticklabels([t[7] for t in tracks], fontsize=5.6)
    ax.set_ylim(-0.55, 3.60)
    ax.set_xlabel("Relative density (missed / equal-area terrain)", labelpad=1.8)
    sns.despine(ax=ax)
    ax.grid(axis="x", color="#e5e7eb", lw=0.40, zorder=0)

    lh_c = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#475569", markeredgecolor="white", ms=3.8, label="Individual dam"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#475569", markeredgecolor="white", ms=4.0, label="Portfolio median"),
    ]
    ax.legend(handles=lh_c, loc="lower left", bbox_to_anchor=(-0.02, 1.012), ncol=2, frameon=False,
              borderpad=0.0, columnspacing=0.80, handlelength=0.9, handletextpad=0.25, fontsize=5.1)


def compute_or_load_distance_bands(order):
    cache_file = CACHE_DIR / "fig3_dist_bands_v2.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    edges = np.arange(0.0, 105.0, 5.0)
    mids = (0.5 * (edges[:-1] + edges[1:])).tolist()
    nb = len(mids)
    out = {"mids": mids}
    for scen in ("F", "D"):
        per_dam_bins = []
        for d in order:
            R = ic.Runs(d, scen)
            W = ic.cell_weights(R)["ghsl2025"]
            off = R.official["h3"] & R.real
            zj = json.loads((INS / f"zones_{d}_{scen}.json").read_text())
            allowed = set(int(x) for x in zj["run_ids"])
            idx_locked = [j for j, rid in enumerate(R.ids) if int(rid) in allowed]
            c0x, c0y = breach_xy(d, scen)
            dist = np.hypot(R.mesh["xc"] - c0x, R.mesh["yc"] - c0y) / 1e3
            bidx = np.digitize(dist, edges) - 1
            valid_b = (bidx >= 0) & (bidx < nb)
            mat = np.zeros((len(idx_locked), nb), float)
            for k_idx, j in enumerate(idx_locked):
                mis = R.mask("h3", j) & R.real & ~off & valid_b
                if mis.any():
                    mat[k_idx] = np.bincount(bidx[mis], weights=W[mis], minlength=nb)
            per_dam_bins.append(mat)
        rng = np.random.default_rng(0)
        nd = 1000
        tot = np.zeros((nd, nb), float)
        for mat in per_dam_bins:
            tot += mat[rng.integers(0, len(mat), nd)]
        q10, q25, q50, q75, q90 = np.percentile(tot, [10, 25, 50, 75, 90], axis=0) / 1e3
        out[scen] = {"p10": q10.tolist(), "p25": q25.tolist(), "p75": q75.tolist(), "p90": q90.tolist(), "p50": q50.tolist()}
    cache_file.write_text(json.dumps(out, indent=2))
    return out


def draw_panel_d_distance(ax, data):
    """Clean single-axis downstream distance profile (0-45 km) with 25 km cumulative share callout."""
    ax.axvspan(0.0, 25.0, color="#fff7ed", alpha=0.55, zorder=0.5)
    ax.axvline(25.0, color="#94a3b8", lw=0.75, ls="--", zorder=1.5)

    mids = np.array(data["mids"])
    vis = mids <= 45.0
    shares_25 = {}
    for scen, col, ls, lab in (("F", COL_BLUE, "--", "Fair-weather"), ("D", COL_FINDING, "-", "Design flood")):
        s = data[scen]
        ax.fill_between(mids[vis], np.array(s["p10"])[vis], np.array(s["p90"])[vis], color=col, alpha=0.14, edgecolor="none", zorder=2)
        ax.fill_between(mids[vis], np.array(s["p25"])[vis], np.array(s["p75"])[vis], color=col, alpha=0.28, edgecolor="none", zorder=2.5)
        ax.plot(mids[vis], np.array(s["p50"])[vis], color=col, lw=1.45, ls=ls, marker="o", ms=2.4, label=lab, zorder=4)
        shares_25[scen] = float(s.get("plausible_le25_pct", 100.0 * float(np.sum(s["p50"][:5])) / max(float(np.sum(s["p50"])), 1e-9)))

    th = ax.text(24.0, 5.15, "Plausible within 25 km", fontsize=5.15, fontweight="bold",
                 color="#334155", ha="right", va="top", path_effects=HALO, zorder=6)
    tf = ax.text(24.0, 4.70, f"{shares_25['F']:.1f}% fair-weather", fontsize=5.2, fontweight="bold",
                 color="#1d4e89", ha="right", va="top", path_effects=HALO, zorder=6)
    td_ = ax.text(24.0, 4.25, f"{shares_25['D']:.1f}% design flood", fontsize=5.2, fontweight="bold",
                  color="#9a3412", ha="right", va="top", path_effects=HALO, zorder=6)
    th._labels_line = "any"; tf._labels_line = "any"; td_._labels_line = "any"

    ax.set_xlim(0.0, 45.0)
    ax.set_ylim(0.0, 5.5)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Distance downstream of breach (km)", labelpad=1.8)
    ax.set_ylabel("Missed people per 5 km (thousands)", labelpad=1.8)
    sns.despine(ax=ax)
    ax.grid(color="#e5e7eb", lw=0.40, zorder=0)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1",
              framealpha=0.92, borderpad=0.24, labelspacing=0.18, handlelength=1.4, fontsize=5.3)


def main():
    order = canonical_dam_order()
    dist_data = compute_or_load_distance_bands(order)
    osm = np.load(DATA / "exposure" / "derived" / "osm_gujarat_lines.npz")

    fig = plt.figure(figsize=(183.0 / 25.4, 146.0 / 25.4), facecolor="white")

    ax_a = fig.add_axes([0.045, 0.545, 0.395, 0.392])
    ax_b = fig.add_axes([0.618, 0.545, 0.358, 0.392])
    ax_c = fig.add_axes([0.138, 0.080, 0.342, 0.365])
    ax_d = fig.add_axes([0.618, 0.080, 0.358, 0.365])

    draw_panel_a_anatomy(ax_a, fig, osm)
    draw_panel_b_totals(ax_b, order)
    draw_panel_c_density(ax_c, order)
    draw_panel_d_distance(ax_d, dist_data)

    fig.canvas.draw()
    pa, pb, pc, pd = ax_a.get_position(), ax_b.get_position(), ax_c.get_position(), ax_d.get_position()
    fig.text(0.010, pa.y1 + 0.014, "a", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.515, pb.y1 + 0.014, "b", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.010, pc.y1 + 0.018, "c", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.515, pd.y1 + 0.018, "d", fontsize=9.0, fontweight="bold", va="bottom", ha="left")

    pdf_path = OUT_DIR / "fig3_missed_exposure.pdf"
    png_path = OUT_DIR / "fig3_missed_exposure.png"
    art_png = ART_DIR / "fig3_missed_exposure.png"
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=300)
    fig.savefig(art_png, format="png", dpi=300)
    from PIL import Image
    Image.open(png_path).convert("L").save(ART_DIR / "fig3_missed_exposure_grey.png")

    n_issues = nature_audit.audit(fig, "fig3_missed_exposure", pdf_path=pdf_path)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (nature_audit issues={n_issues})")


if __name__ == "__main__":
    main()
