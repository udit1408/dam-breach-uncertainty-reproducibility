#!/usr/bin/env python3
"""Figure 6 (Physical warning-time ceilings) for Nature Water.

Distinct 2 x 2 print layout (183 mm x 146 mm):
  a, Arrival-time heatmap (15 dams sorted by <= 60 min share x 15-180 min horizons).
  b, High-resolution 20 m arrival-time map at steep-valley exemplar Dholi (F).
  c, Warning-ceiling phase diagram (pop-weighted median distance vs <= 60 min share, F & D).
  d, Cross-continental warning regime contrast (Derna 2023, Gujarat 15-dam, Sardoba 2020).

Audited automatically with nature_audit.audit() and figcheck.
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
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

sys.path.insert(0, "/Users/mirlab/DamAstra_wt_open/cases")
sys.path.insert(0, "/Users/mirlab/DamAstra_wt_open/src")
sys.path.insert(0, "/Users/mirlab/research/antigravity_research/.agents/skills/nature-figures/scripts")
sys.path.insert(0, "/Users/mirlab/research/antigravity_research/figures")
import insight_common as ic
import nature_audit
import _qgis_basemap as qb

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 6.8,
    "axes.labelsize": 6.8,
    "axes.titlesize": 7.2,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.2,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "mathtext.default": "regular",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

COL_FINDING = "#D55E00"
COL_NAVY = "#1b2a4a"
COL_BLUE = "#2171b5"
COL_RIVER = "#7aa6c2"
COL_ROAD = "#8b8680"
HALO = [pe.withStroke(linewidth=1.5, foreground="white", alpha=0.95)]
HALO_THIN = [pe.withStroke(linewidth=1.1, foreground="white", alpha=0.92)]

OUT_DIR = Path("/Users/mirlab/research/antigravity_research/figures")
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path("/Users/mirlab/.gemini/antigravity/brain/05a19a26-7f2a-433e-b563-c30de9a8ea03")
EV2 = Path.home() / "DamAstra_runs" / "ensemble_v2"
INS = EV2 / "_insight"
DATA = Path.home() / "DamAstra_data"
STATS = json.loads(Path("/Users/mirlab/research/antigravity_research/manuscript/generated/stats_summary.json").read_text())

DAMS_ALL = [
    "bela", "chimanabai", "dholi", "dijio", "goma", "ingorala", "kantala",
    "munjiyasar", "panelia", "ravana", "rupavati", "thorali", "und_iii",
    "wanakbori", "wodisang",
]
SHORT_LABEL = {
    "bela": "Bela", "chimanabai": "SH Chimanabai", "dholi": "Dholi", "dijio": "Dijio",
    "goma": "Goma", "ingorala": "Ingorala", "kantala": "Kantala", "munjiyasar": "Munjiyasar",
    "panelia": "Panelia", "ravana": "Ravana", "rupavati": "Rupavati", "thorali": "Thorali",
    "und_iii": "Und III", "wanakbori": "Wanakbori", "wodisang": "Wodisang",
}


def canonical_dam_order():
    return list(STATS["order"])


def load_arrivals():
    cache_file = CACHE_DIR / "fig6_arrivals_v4_locked.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    raise FileNotFoundError(f"Missing required cache: {cache_file}")


def compute_or_load_phase():
    cache_file = CACHE_DIR / "fig6_phase_v3_locked.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    # Always extract the fixed dam breach-axis origin from fair-weather (F) baseline so
    # pre-breach downstream floodwater in D never shifts the distance origin downstream.
    dam_origins = {}
    for d in DAMS_ALL:
        Rf = ic.Runs(d, "F")
        rf = np.load(EV2 / f"{d}_F" / "run_-1.npz")
        af = (rf["arr"].astype(float)[:Rf.n] - float(rf["t_breach_h"])) * 60.0
        okf = np.isfinite(af) & (af >= 0) & Rf.real
        k0 = np.flatnonzero(okf)[np.argmin(af[okf])]
        dam_origins[d] = (float(Rf.mesh["xc"][k0]), float(Rf.mesh["yc"][k0]))

    out = {}
    for scen in ("F", "D"):
        out[scen] = {}
        for d in DAMS_ALL:
            R = ic.Runs(d, scen)
            W = ic.cell_weights(R)["ghsl2025"]
            z_raw = json.loads((INS / f"zones_{d}_{scen}.json").read_text())
            allowed = set(int(x) for x in z_raw["run_ids"])
            idx_locked = [j for j, rid in enumerate(R.ids) if int(rid) in allowed]
            P = np.mean([R.mask("h3", j) for j in idx_locked], axis=0)
            core = (P >= ic.CORE) & R.real & (W > 0)
            c0x, c0y = dam_origins[d]
            dist_km = np.hypot(R.mesh["xc"][core] - c0x, R.mesh["yc"][core] - c0y) / 1000.0
            wts = W[core]
            o = np.argsort(dist_km)
            med_d = float(dist_km[o][np.searchsorted(np.cumsum(wts[o]) / wts.sum(), 0.5)])
            zf = z_raw["W"]["ghsl2025"]
            s60 = 100.0 * float(zf["share_60"]["median"])
            s30 = 100.0 * float(zf["share_30"]["median"])
            out[scen][d] = {"med_dist_km": med_d, "share60_pct": s60, "share30_pct": s30}
    cache_file.write_text(json.dumps(out, indent=2))
    return out


def warm_topo_rgb(z, dx, dy, zfac=2.2, z_hi=180.0):
    zf = np.where(np.isfinite(z), z, np.nanmedian(z))
    dzdy, dzdx = np.gradient(zf, dy, dx)
    slope = np.arctan(np.hypot(dzdx * zfac, dzdy * zfac))
    aspect = np.arctan2(-dzdx, dzdy)
    az = np.deg2rad(315.0)
    alt = np.deg2rad(42.0)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    hs = np.clip((hs - 0.15) / 0.85, 0.0, 1.0)
    zn = np.clip(zf - np.nanpercentile(zf, 5), 0.0, z_hi)
    t = np.sqrt(zn / max(z_hi, 1.0))
    r_b = 0.969 * (1.0 - t) + 0.875 * t
    g_b = 0.957 * (1.0 - t) + 0.831 * t
    b_b = 0.925 * (1.0 - t) + 0.737 * t
    shade = 0.82 + 0.19 * hs
    return np.stack([np.clip(r_b * shade, 0, 1), np.clip(g_b * shade, 0, 1), np.clip(b_b * shade, 0, 1)], axis=-1).astype(np.float32)


def draw_scalebar(ax, x0, y0, length_units, label, dy_text):
    ax.plot([x0, x0 + length_units], [y0, y0], color="#111111", lw=1.15, solid_capstyle="butt", path_effects=HALO, zorder=12)
    th = dy_text * 0.34
    ax.plot([x0, x0], [y0 - th, y0 + th], color="#111111", lw=0.65, path_effects=HALO, zorder=12)
    ax.plot([x0 + length_units, x0 + length_units], [y0 - th, y0 + th], color="#111111", lw=0.65, path_effects=HALO, zorder=12)
    t = ax.text(x0 + 0.5 * length_units, y0 + dy_text * 0.85, label, ha="center", va="bottom",
                fontsize=5.5, color="#111111", path_effects=HALO, zorder=13)
    t._labels_line = "any"


def draw_north_arrow(ax, x, y, size_y):
    ax.annotate("", xy=(x, y + size_y), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color="#111111", lw=0.80, mutation_scale=6.2, path_effects=HALO), zorder=13)
    t = ax.text(x, y + size_y * 1.12, "N", ha="center", va="bottom",
                fontsize=5.5, fontweight="bold", color="#111111", path_effects=HALO, zorder=13)
    t._labels_line = "any"


def draw_panel_a_stacked_bars(ax, data, order):
    """Panel a: Horizontal stacked warning-window bars synced hex-for-hex with Panel b."""
    t_lin = np.array(data["t_lin_min"])
    i30 = int(np.where(t_lin == 30.0)[0][0])
    i60 = int(np.where(t_lin == 60.0)[0][0])
    i180 = int(np.where(t_lin == 180.0)[0][0])

    # Sort dams descending by <= 60 min share (fastest on top)
    rows_sorted = sorted(order, key=lambda d: data["guj_lin_med"][d][i60], reverse=True)
    ys = np.arange(len(rows_sorted))[::-1]

    v30 = np.array([float(data["guj_lin_med"][d][i30]) for d in rows_sorted])
    v60 = np.array([float(data["guj_lin_med"][d][i60]) for d in rows_sorted])
    v180 = np.array([float(data["guj_lin_med"][d][i180]) for d in rows_sorted])
    w1 = v30
    w2 = np.maximum(0.0, v60 - v30)
    w3 = np.maximum(0.0, v180 - v60)

    c_flash, c_sub, c_multi = "#b91c1c", "#ea580c", "#93c5fd"
    ax.barh(ys, w1, height=0.72, color=c_flash, edgecolor="white", lw=0.35, zorder=3)
    ax.barh(ys, w2, left=w1, height=0.72, color=c_sub, edgecolor="white", lw=0.35, zorder=3)
    ax.barh(ys, w3, left=v60, height=0.72, color=c_multi, edgecolor="white", lw=0.35, zorder=3)
    ax.axvline(50.0, color="#64748b", lw=0.70, ls=":", zorder=4)

    thdr = ax.text(102.5, ys[0] + 0.65, "≤60 min", fontsize=4.9, fontweight="bold",
                   color="#9a3412", ha="left", va="bottom", clip_on=False)
    thdr._labels_line = "any"
    for d, y, s60 in zip(rows_sorted, ys, v60):
        lbl_s = f"{s60:.0f}%†" if d == "wanakbori" else f"{s60:.0f}%"
        t60 = ax.text(
            102.5, y, lbl_s, fontsize=4.95,
            fontweight=("bold" if s60 >= 10.0 else "normal"),
            color=("#9a3412" if s60 >= 10.0 else "#64748b"),
            ha="left", va="center", clip_on=False,
        )
        t60._labels_line = "any"
    tnote = ax.text(98.5, ys[-1], "†Baseflow masked", fontsize=4.4, color="#64748b", ha="right", va="center", zorder=6)
    tnote._labels_line = "any"

    ax.set_yticks(ys)
    yticklabels = ax.set_yticklabels([SHORT_LABEL[d] for d in rows_sorted], fontsize=5.35)
    for d, tl in zip(rows_sorted, yticklabels):
        if d == "dholi":
            tl.set_fontweight("bold")
            tl.set_color("#111111")
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(-0.6, len(rows_sorted) - 0.35)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Population reached after breach (%)", labelpad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", lw=0.40, zorder=0)

    lh = [
        mpatches.Patch(facecolor=c_flash, edgecolor="#64748b", lw=0.28, label="0–30 min"),
        mpatches.Patch(facecolor=c_sub, edgecolor="#64748b", lw=0.28, label="30–60 min"),
        mpatches.Patch(facecolor=c_multi, edgecolor="#64748b", lw=0.28, label="1–3 h"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.03, 1.015), ncol=3, frameon=False,
              borderpad=0.0, columnspacing=0.65, handlelength=0.85, handletextpad=0.25, fontsize=5.0)


def draw_panel_b_dholi_map(ax, osm):
    """Panel b: High-res 20 m arrival-time map at steep-valley exemplar Dholi (F)."""
    R = ic.Runs("dholi", "F")
    W = ic.cell_weights(R)["ghsl2025"]
    P = R.freq("h3")
    core = (P >= ic.CORE) & R.real
    m = R.mesh
    mcrs = ic.model_crs("dholi", "F")

    n_ens = int(STATS["dams"]["dholi"]["n_ens_F"])
    arr_stack = []
    for j in range(min(R.R, n_ens)):
        rf = np.load(EV2 / "dholi_F" / f"run_{R.ids[j]}.npz")
        am = (rf["arr"].astype(float)[:R.n] - float(R.t_breach[j])) * 60.0
        pre = R.mask("pre", j)
        am = np.where((R.mask("h3", j) & ~pre & np.isfinite(am) & (am >= 0)), am, np.nan)
        arr_stack.append(am)
    arr_med = np.full(R.n, np.nan)
    stk = np.vstack(arr_stack)
    has_any = np.any(np.isfinite(stk), axis=0)
    arr_med[has_any] = np.nanmedian(stk[:, has_any], axis=0)

    r1 = np.load(EV2 / "dholi_F" / "run_-1.npz")
    a1 = (r1["arr"].astype(float)[:R.n] - float(r1["t_breach_h"])) * 60.0
    ok1 = np.isfinite(a1) & (a1 >= 0) & R.real
    k0 = np.flatnonzero(ok1)[np.argmin(a1[ok1])]
    c0x, c0y = float(m["xc"][k0]), float(m["yc"][k0])

    fast = core & np.isfinite(arr_med) & (arr_med <= 90.0)
    fx, fy = m["xc"][fast], m["yc"][fast]
    x0, x1 = min(c0x, float(fx.min())) - 650.0, max(c0x, float(fx.max())) + 750.0
    y0, y1 = min(c0y, float(fy.min())) - 650.0, max(c0y, float(fy.max())) + 650.0
    cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    aspect_target = (0.415 * 183.0) / (0.375 * 146.0)
    span_y = max(y1 - y0, (x1 - x0) / aspect_target)
    span_x = span_y * aspect_target
    x0, x1 = cx_b - 0.5 * span_x, cx_b + 0.5 * span_x
    y0, y1 = cy_b - 0.5 * span_y, cy_b + 0.5 * span_y

    res = 20.0
    Wd = int(np.ceil((x1 - x0) / res))
    Hd = int(np.ceil((y1 - y0) / res))
    bm_rgb = qb.get_imagery_hillshade_basemap(
        (x0, y0, x1, y1), str(mcrs), target_px=1100, hillshade_strength=0.52, saturation=0.56, lift=0.20
    )
    ext_km = [(x0 - c0x) / 1e3, (x1 - c0x) / 1e3, (y0 - c0y) / 1e3, (y1 - c0y) / 1e3]

    ax.imshow(bm_rgb, extent=ext_km, origin="upper", interpolation="bilinear", zorder=1, rasterized=True)

    tr_loc = Transformer.from_crs("EPSG:4326", mcrs, always_xy=True)
    tr_inv = Transformer.from_crs(mcrs, "EPSG:4326", always_xy=True)
    bx_ll0, by_ll0 = tr_inv.transform(x0 - 400, y0 - 400)
    bx_ll1, by_ll1 = tr_inv.transform(x1 + 400, y1 + 400)
    for xy_key, off_key, col, lw, alp, zo in (
        ("road_xy", "road_off", "#cbd5e1", 0.36, 0.52, 1.4),
        ("river_xy", "river_off", "#5b9bd5", 0.65, 0.74, 1.7),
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
        if segs_km:
            ax.add_collection(LineCollection(segs_km, colors=col, linewidths=lw, alpha=alp, zorder=zo, rasterized=True))

    real = np.flatnonzero(R.real)
    near = real[(m["xc"][real] >= x0 - 400) & (m["xc"][real] <= x1 + 400) &
                (m["yc"][real] >= y0 - 400) & (m["yc"][real] <= y1 + 400)]
    gx = x0 + (np.arange(Wd) + 0.5) * res
    gy = y1 - (np.arange(Hd) + 0.5) * res
    XX, YY = np.meshgrid(gx, gy)
    d_q, k_q = cKDTree(np.column_stack([m["xc"][near], m["yc"][near]])).query(np.column_stack([XX.ravel(), YY.ravel()]))
    in_m = (d_q <= 115.0).reshape(Hd, Wd)
    ig = near[k_q].reshape(Hd, Wd)

    core_bin = in_m & core[ig]
    core_smooth = gaussian_filter(core_bin.astype(float), sigma=1.10)
    valid = core_bin & np.isfinite(arr_med[ig])
    num = gaussian_filter(np.where(valid, arr_med[ig], 0.0), sigma=1.40)
    den = gaussian_filter(valid.astype(float), sigma=1.40)
    A_smooth = np.where((core_smooth >= 0.45) & (den > 0.08), num / np.maximum(den, 1e-6), np.nan)

    bounds = [0, 15, 30, 60, 120, 600]
    cols = ["#67000d", "#b91c1c", "#ea580c", "#93c5fd", "#dbeafe"]
    gx_km = (gx - c0x) / 1e3
    gy_km = (gy - c0y) / 1e3
    cf = ax.contourf(
        gx_km, gy_km, A_smooth, levels=bounds, colors=cols, alpha=0.86, antialiased=True, zorder=2.5,
    )
    cf.set_rasterized(True)
    ax.contour(
        gx_km, gy_km, A_smooth, levels=[15, 30, 60, 120],
        colors="white", linewidths=0.55, alpha=0.88, zorder=3.4,
    )
    ax.contour(
        gx_km, gy_km, core_smooth, levels=[0.45],
        colors="#1e293b", linewidths=0.45, alpha=0.72, zorder=3.6,
    )

    # Label the 60-min boundary contour directly
    band60 = np.isfinite(A_smooth) & (A_smooth >= 56.0) & (A_smooth <= 64.0)
    if band60.any():
        by_i, bx_i = np.nonzero(band60)
        x60 = float(np.median(gx_km[bx_i]))
        y60 = float(np.median(gy_km[by_i]))
        t60c = ax.text(x60 + 0.35, y60, "60 min", fontsize=5.1, fontweight="bold",
                       color="#1e293b", ha="left", va="center", path_effects=HALO, zorder=8.5)
        t60c._labels_line = "any"

    ax.scatter([0.0], [0.0], s=32, marker="^", facecolor=COL_NAVY, edgecolor="white", lw=0.65, zorder=7)
    td = ax.text(0.45, 0.25, "Dholi dam", fontsize=5.3, fontweight="bold", color=COL_NAVY, path_effects=HALO, zorder=8)
    td._labels_line = "any"

    hit60 = core & np.isfinite(arr_med) & (arr_med <= 60.0) & (W > 2.0)
    hi_i = np.flatnonzero(hit60)
    if len(hi_i):
        hx, hy, hp = (m["xc"][hi_i] - c0x) / 1e3, (m["yc"][hi_i] - c0y) / 1e3, W[hi_i]
        cl = {}
        for x_, y_, p_ in zip(hx, hy, hp):
            key = (int(np.floor(x_ / 0.55)), int(np.floor(y_ / 0.55)))
            v = cl.setdefault(key, [0.0, 0.0, 0.0])
            v[0] += x_ * p_; v[1] += y_ * p_; v[2] += p_
        cx = np.array([v[0] / v[2] for v in cl.values()])
        cy = np.array([v[1] / v[2] for v in cl.values()])
        cp = np.array([v[2] for v in cl.values()])
        kp = cp >= 20.0
        if kp.any():
            sz = 8.0 + 22.0 * np.sqrt(cp[kp] / max(cp[kp].max(), 1.0))
            ax.scatter(cx[kp], cy[kp], s=sz, facecolor="white", edgecolor="#0f172a", lw=0.85, alpha=0.95, zorder=6)

    ax.set_xlim(ext_km[0], ext_km[1])
    ax.set_ylim(ext_km[2], ext_km[3])
    ax.set_aspect("equal")
    draw_scalebar(ax, ext_km[1] - 2.0 - 0.55, ext_km[2] + 0.55, 2.0, "2 km", dy_text=0.20)
    draw_north_arrow(ax, ext_km[0] + 0.65, ext_km[2] + 0.55, 0.72)
    ax.set_xticks([])
    ax.set_yticks([])

    lh = [mpatches.Patch(facecolor=c, edgecolor="#64748b", lw=0.28, label=lb)
          for c, lb in zip(cols, ["0–15 min", "15–30 min", "30–60 min", "1–2 h", "> 2 h"])]
    lh.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#111111", markeredgewidth=0.65, markersize=3.8, label="Settlements ≤ 60 min"))
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(0.0, 1.012), ncol=3, frameon=False,
              columnspacing=0.65, handlelength=0.80, handletextpad=0.22, labelspacing=0.18, fontsize=4.65)


def draw_panel_c_phase(ax, phase, order):
    """Panel c: Clean arrow-free <12 km warning-cliff phase scatter (median distance vs <= 60 min share)."""
    ax.axvspan(0.92, 12.0, color="#fff7ed", zorder=0)
    ax.axvline(12.0, color=COL_FINDING, lw=0.85, ls="--", zorder=1.5)
    t_cliff = ax.text(11.0, 66.5, "Sub-hour cliff\n(< 12 km)", fontsize=5.0, fontweight="bold",
                      color="#9a3412", ha="right", va="top", zorder=7)
    t_multi = ax.text(13.2, 66.5, "Multi-hour\n(> 12 km, < 10%)", fontsize=4.9,
                      color="#475569", ha="left", va="top", zorder=7)
    t_cliff._labels_line = "any"; t_multi._labels_line = "any"

    for d in order:
        pf = phase["F"][d]
        pd = phase["D"][d]
        x_f, y_f = pf["med_dist_km"], pf["share60_pct"]
        x_d, y_d = pd["med_dist_km"], pd["share60_pct"]
        pop_f = float(STATS["dams"][d]["exposure"]["F_ghsl_plaus"])
        pop_d = float(STATS["dams"][d]["exposure"]["D_ghsl_plaus"])
        s_f = 14.0 + 30.0 * np.sqrt(np.clip(pop_f, 30.0, 40000.0) / 40000.0)
        s_d = 14.0 + 30.0 * np.sqrt(np.clip(pop_d, 30.0, 40000.0) / 40000.0)

        ax.scatter([x_f], [y_f], s=s_f, marker="o", facecolor=COL_BLUE,
                   edgecolor="white", lw=0.50, alpha=0.90, zorder=4.2)
        ax.scatter([x_d], [y_d], s=s_d, marker="s", facecolor="none",
                   edgecolor=COL_FINDING, lw=1.05, zorder=4.5)

    direct_labels = [
        (2.02, 68.2, "left",   "center", "Bela*"),
        (1.44, 46.2, "right",  "center", "Wodisang"),
        (2.14, 46.2, "left",   "center", "Ingorala"),
        (1.70, 31.6, "left",   "center", "Rupavati"),
        (9.80, 40.5, "right",  "center", "Dholi"),
        (21.4,  3.2, "center", "bottom", "Wanakbori"),
        (29.5,  6.6, "center", "bottom", "Goma"),
    ]
    for tx, ty, ha, va, txt in direct_labels:
        tl = ax.text(tx, ty, txt, fontsize=5.05, color="#1f2937",
                     ha=ha, va=va, path_effects=HALO, zorder=8)
        tl._labels_line = "any"

    ax.set_xscale("log")
    ax.set_xlim(0.92, 38.0)
    ax.set_xticks([1, 2, 5, 12, 20, 30])
    ax.set_xticklabels(["1", "2", "5", "12", "20", "30"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_ylim(-3.0, 73.0)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("Median distance from dam (km)", labelpad=2.0)
    ax.set_ylabel("Population reached ≤ 60 min (%)", labelpad=2.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=COL_BLUE, markeredgecolor="white", ms=4.3, label="Fair-weather"),
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor="none", markeredgecolor=COL_FINDING, markeredgewidth=1.0, ms=4.0, label="Design flood"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=2, frameon=False,
              columnspacing=0.9, handlelength=0.9, handletextpad=0.25, fontsize=5.2)


def draw_panel_d_real_disasters(ax, data):
    """Panel d: Cross-continental warning regime contrast on log-time axis."""
    t_h = np.array(data["t_log_min"]) / 60.0
    ax.axvspan(t_h[0], 1.0, color="#fff7ed", zorder=0)
    ax.axvline(0.5, color=COL_NAVY, lw=0.75, ls=":", zorder=2)
    ax.axvline(1.0, color=COL_FINDING, lw=0.85, ls="--", zorder=2)

    ax.fill_between(t_h, data["derna_p10"], data["derna_p90"], color=COL_FINDING, alpha=0.14, edgecolor="none", zorder=2)
    ax.fill_between(t_h, data["derna_p25"], data["derna_p75"], color=COL_FINDING, alpha=0.28, edgecolor="none", zorder=2.3)
    ax.plot(t_h, data["derna_med"], color=COL_FINDING, lw=1.60, ls="-", label="Derna (canyon)", zorder=5)

    ax.fill_between(t_h, data["guj_pool_log_p10"], data["guj_pool_log_p90"], color=COL_NAVY, alpha=0.12, edgecolor="none", zorder=2)
    ax.fill_between(t_h, data["guj_pool_log_p25"], data["guj_pool_log_p75"], color=COL_NAVY, alpha=0.24, edgecolor="none", zorder=2.3)
    ax.plot(t_h, data["guj_pool_log_med"], color=COL_NAVY, lw=1.40, ls="--", label="Gujarat (15 valleys)", zorder=4)

    sard = data["sardoba"]
    if len(sard) >= 2:
        smat = np.array(list(sard.values()), float)
        ax.fill_between(t_h, np.min(smat, axis=0), np.max(smat, axis=0), color=COL_BLUE, alpha=0.18, edgecolor="none", zorder=2)
    s_main = sard.get("sardoba_measured", next(iter(sard.values())))
    ax.plot(t_h, s_main, color=COL_BLUE, lw=1.55, ls="-.", label="Sardoba (steppe)", zorder=4)

    t30 = ax.text(0.46, 102.5, "30 min (no warning)", fontsize=4.7, color=COL_NAVY, ha="right", va="bottom", clip_on=False, zorder=7)
    t60 = ax.text(1.06, 102.5, "1 h (minimal)", fontsize=4.7, fontweight="bold", color=COL_FINDING, ha="left", va="bottom", clip_on=False, zorder=7)
    t30._labels_line = "any"; t60._labels_line = "any"

    ax.set_xscale("log")
    ax.set_xlim(5.0 / 60.0, 96.0)
    ax.set_xticks([15.0 / 60.0, 0.5, 1.0, 3.0, 12.0, 48.0, 96.0])
    ax.set_xticklabels(["15 min", "30 min", "1 h", "3 h", "12 h", "48 h", "96 h"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_ylim(0.0, 100.5)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Time after breach initiation", labelpad=2.0)
    ax.set_ylabel("Population reached (%)", labelpad=2.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0",
              framealpha=0.94, borderpad=0.24, labelspacing=0.18, handlelength=1.45, fontsize=4.85)


def main():
    order = canonical_dam_order()
    data = load_arrivals()
    phase = compute_or_load_phase()
    osm = np.load(DATA / "exposure" / "derived" / "osm_gujarat_lines.npz")

    fig = plt.figure(figsize=(183.0 / 25.4, 146.0 / 25.4), facecolor="white")

    ax_a = fig.add_axes([0.125, 0.555, 0.335, 0.375])
    ax_b = fig.add_axes([0.558, 0.555, 0.415, 0.375])
    ax_c = fig.add_axes([0.082, 0.080, 0.400, 0.360])
    ax_d = fig.add_axes([0.578, 0.080, 0.398, 0.360])

    draw_panel_a_stacked_bars(ax_a, data, order)
    draw_panel_b_dholi_map(ax_b, osm)
    draw_panel_c_phase(ax_c, phase, order)
    draw_panel_d_real_disasters(ax_d, data)

    fig.canvas.draw()
    pa, pb, pc, pd = ax_a.get_position(), ax_b.get_position(), ax_c.get_position(), ax_d.get_position()
    fig.text(0.012, pa.y1 + 0.018, "a", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.510, pb.y1 + 0.018, "b", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.012, pc.y1 + 0.025, "c", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.510, pd.y1 + 0.025, "d", fontsize=9.0, fontweight="bold", va="bottom", ha="left")

    pdf_path = OUT_DIR / "fig6_warning_time.pdf"
    png_path = OUT_DIR / "fig6_warning_time.png"
    art_png = ART_DIR / "fig6_warning_time.png"
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=300)
    fig.savefig(art_png, format="png", dpi=300)
    from PIL import Image
    Image.open(png_path).convert("L").save(ART_DIR / "fig6_warning_time_grey.png")

    n_probs = nature_audit.audit(fig, "fig6_warning_time", pdf_path=pdf_path)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (nature_audit issues={n_probs})")


if __name__ == "__main__":
    main()
