#!/usr/bin/env python3
"""Figure 2 (Real-disaster hydrodynamic validation across Derna, Teton, and Sardoba).

Balanced 2 x 2 editorial figure (183 mm x 146 mm) following Nature-quality standards:
- Panel a: Derna (2023) uncalibrated two-dam cascade vs EMSR696 & destroyed buildings
- Panel b: Teton (1976) flood extent vs 6 USGS Hydrologic Atlas plates
- Panel c: Sardoba (2020) alluvial flood vs Sentinel-1 radar flood body (>= 1 km2)
- Panel d: Unified 0-1 cross-disaster validation scorecard with ensemble & parametric spreads
"""
import json
import pickle
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import rasterio.features
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.path import Path as MP
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solver" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nature_audit
import _qgis_basemap as qb

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 6.8,
    "axes.labelsize": 6.8,
    "axes.titlesize": 7.0,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.5,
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

COL_OFFICIAL = "#111111"
COL_FINDING = "#D55E00"
COL_DAM = "#1b2a4a"
COL_BLUE = "#2171b5"
COL_RIVER = "#6fa3c7"
BLUES_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "ens_blues", ["#deebf7", "#9ecae1", "#4292c6", "#08519c"]
)
HALO = [pe.withStroke(linewidth=1.6, foreground="white", alpha=0.95)]

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
ART_DIR = Path(__file__).resolve().parent / "_render_check"
GS = Path.home() / "DamAstra_data" / "global_south"


def warm_topo_rgb(z, dx, dy, zfac=1.8, z_hi=300.0):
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
    r_b = 0.969 * (1.0 - t) + 0.875 * t
    g_b = 0.957 * (1.0 - t) + 0.831 * t
    b_b = 0.925 * (1.0 - t) + 0.737 * t
    shade = 0.82 + 0.19 * hs
    rgb = np.stack([np.clip(r_b * shade, 0, 1), np.clip(g_b * shade, 0, 1), np.clip(b_b * shade, 0, 1)], axis=-1)
    return rgb.astype(np.float32)


def draw_scalebar(ax, x0, y0, length_units, label, dy_text):
    ax.plot([x0, x0 + length_units], [y0, y0], color="#111111", lw=1.25, solid_capstyle="butt", path_effects=HALO, zorder=12)
    th = dy_text * 0.34
    ax.plot([x0, x0], [y0 - th, y0 + th], color="#111111", lw=0.75, path_effects=HALO, zorder=12)
    ax.plot([x0 + length_units, x0 + length_units], [y0 - th, y0 + th], color="#111111", lw=0.75, path_effects=HALO, zorder=12)
    t = ax.text(x0 + 0.5 * length_units, y0 + dy_text, label, ha="center", va="bottom",
                fontsize=5.8, color="#111111", path_effects=HALO, zorder=13)
    t._labels_line = "any"


def draw_north_arrow(ax, x, y, size_y):
    ax.annotate("", xy=(x, y + size_y), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color="#111111", lw=0.82, mutation_scale=6.4, path_effects=HALO), zorder=13)
    t = ax.text(x, y + size_y * 1.12, "N", ha="center", va="bottom",
                fontsize=5.8, fontweight="bold", color="#111111", path_effects=HALO, zorder=13)
    t._labels_line = "any"


def draw_panel_a_derna(ax, fig):
    """Derna (2023) uncalibrated two-dam cascade vs EMSR696 & destroyed buildings."""
    D = GS / "derna"
    S = json.loads((D / "cases_samples" / "midway" / "midway_s00_bilad" / "case.json").read_text())
    pk = pickle.load(open(D / "runs_samples" / "midway_s00_bilad_mesh.pkl", "rb"))
    m = pk["mesh"] if isinstance(pk, dict) else pk
    n = len(m.xc)
    ok = m.area[:n] >= 1.0

    wet_cnt = np.zeros(n, dtype=np.float32)
    n_mem = 0
    sea0 = np.zeros(n, bool)
    for k in range(16):
        f = D / "runs_samples" / f"midway_s{k:02d}_bilad.npz"
        if not f.exists():
            continue
        E = np.load(f)
        if "sea0" in E.files:
            sea0 |= np.asarray(E["sea0"][:n], bool)
        wet = ok & ((E["wmax"][:n] - m.cell_z[:n, 0]) > 0.05) & ~sea0
        wet_cnt += wet.astype(np.float32)
        n_mem += 1
    P_wet = wet_cnt / max(n_mem, 1)

    dem_path = S["terrain"][0]
    obs_dir = D / "observed" / "EMSR696_AOI01"
    with rasterio.open(dem_path) as ds:
        crs = ds.crs
        ev = gpd.read_file(obs_dir / "EMSR696_AOI01_GRA_PRODUCT_observedEventA_v1.shp").to_crs(crs)
        b = gpd.read_file(obs_dir / "EMSR696_AOI01_GRA_PRODUCT_builtUpP_v1.shp").to_crs(crs)
        b_dest = b[b["damage_gra"] == "Destroyed"]

        br_line = np.asarray(S["breach"]["line"], float)
        c0 = br_line.mean(axis=0)
        x0, x1 = c0[0] - 1800.0, c0[0] + 3600.0
        y0, y1 = c0[1] - 1200.0, c0[1] + 3400.0

        win = rasterio.windows.from_bounds(x0, y0, x1, y1, ds.transform).round_offsets().round_lengths()
        z = ds.read(1, window=win).astype(float)
        T = ds.window_transform(win)
        if ds.nodata is not None:
            z[z == ds.nodata] = np.nan

    H, W = z.shape
    J, I = np.meshgrid(np.arange(W), np.arange(H))
    X = T.c + (J + 0.5) * T.a
    Y = T.f + (I + 0.5) * T.e
    inside = MP(np.asarray(S["outline"], float)).contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(H, W)
    real = np.flatnonzero(ok)
    d, idx = cKDTree(np.column_stack([m.xc[real], m.yc[real]])).query(np.column_stack([X.ravel(), Y.ravel()]))
    in_mesh = (d <= 60.0).reshape(H, W) & inside
    kgrid = real[idx].reshape(H, W)

    P_grid = np.where(in_mesh & ~sea0[kgrid], P_wet[kgrid], 0.0)
    P_smooth = gaussian_filter(P_grid, sigma=0.85)
    sea_mask = (in_mesh & sea0[kgrid]) | (z <= 0.15)
    ext_km = [(T.c - c0[0]) / 1e3, (T.c + W * T.a - c0[0]) / 1e3,
              (T.f + H * T.e - c0[1]) / 1e3, (T.f - c0[1]) / 1e3]
    derna_bounds = (
        c0[0] + ext_km[0] * 1e3, c0[1] + ext_km[2] * 1e3,
        c0[0] + ext_km[1] * 1e3, c0[1] + ext_km[3] * 1e3,
    )
    bm_rgb = qb.get_imagery_hillshade_basemap(
        derna_bounds, str(crs), target_px=750, hillshade_strength=0.44, saturation=0.50, lift=0.26
    )
    ax.imshow(bm_rgb, extent=ext_km, origin="upper", interpolation="bilinear", zorder=1, rasterized=True)
    sea_rgba = np.zeros((H, W, 4), np.float32)
    sea_rgba[sea_mask] = [0.78, 0.87, 0.94, 0.72]
    ax.imshow(sea_rgba, extent=ext_km, origin="upper", interpolation="bilinear", zorder=1.2, rasterized=True)
    gx_km = (T.c + (np.arange(W) + 0.5) * T.a - c0[0]) / 1e3
    gy_km = (T.f + (np.arange(H) + 0.5) * T.e - c0[1]) / 1e3
    levels = [0.10, 0.25, 0.50, 0.75, 0.90, 1.01]
    P_plot = np.where(~sea_mask, P_smooth, 0.0)
    cf = ax.contourf(gx_km, gy_km, P_plot, levels=levels, cmap=BLUES_CMAP,
                     norm=mcolors.BoundaryNorm(levels, BLUES_CMAP.N), alpha=0.84, antialiased=True, zorder=2)
    cf.set_rasterized(True)

    obs_ras = rasterio.features.rasterize([(g, 1) for g in ev.geometry], out_shape=(H, W), transform=T).astype(float)
    ax.contour(gx_km, gy_km, gaussian_filter(obs_ras, 0.8), levels=[0.5],
               colors=[COL_OFFICIAL], linewidths=0.90, zorder=4)

    ax.scatter((b_dest.geometry.x.to_numpy() - c0[0]) / 1e3,
               (b_dest.geometry.y.to_numpy() - c0[1]) / 1e3,
               s=3.5, facecolor=COL_FINDING, edgecolor="white", lw=0.25, alpha=0.92, zorder=5)

    ax.scatter([0.0], [0.0], s=36, marker="^", facecolor=COL_DAM, edgecolor="white", lw=0.6, zorder=8)
    td = ax.text(0.32, -0.22, "Al-Bilad Dam", fontsize=5.3, fontweight="bold",
                 color=COL_DAM, ha="left", va="top", path_effects=HALO, zorder=9)
    tsea = ax.text(2.55, 2.85, "Mediterranean\nSea", fontsize=5.2, style="italic",
                   color="#3b5d7a", ha="center", va="center", zorder=8)
    tn = ax.text(0.0, 1.02, "Derna (2023)", transform=ax.transAxes,
                 fontsize=6.2, fontweight="bold", color="#111111", ha="left", va="bottom", zorder=10)
    td._labels_line = "any"; tsea._labels_line = "any"; tn._labels_line = "any"

    ax.set_xlim(ext_km[0], ext_km[1])
    ax.set_ylim(ext_km[2], ext_km[3])
    ax.set_aspect("equal")
    ax.set_xlabel("East of breach (km)", labelpad=1.8)
    ax.set_ylabel("North of breach (km)", labelpad=1.8)
    ax.set_xticks([-1, 0, 1, 2, 3])
    ax.set_yticks([-1, 0, 1, 2, 3])
    draw_scalebar(ax, ext_km[1] - 1.35, ext_km[2] + 0.28, 1.0, "1 km", dy_text=0.09)
    draw_north_arrow(ax, ext_km[1] - 0.28, ext_km[2] + 0.72, 0.36)

    leg_h = [
        Line2D([0], [0], color=COL_OFFICIAL, lw=0.95, label="Observed extent"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_FINDING,
               markeredgecolor="white", markeredgewidth=0.35, markersize=3.8, label="Destroyed buildings"),
    ]
    leg = ax.legend(handles=leg_h, loc="lower left", frameon=True, facecolor="white",
                    edgecolor="#cbd5e1", framealpha=0.92, borderpad=0.24, labelspacing=0.18,
                    handlelength=1.1, handletextpad=0.30, fontsize=5.2)
    leg.get_frame().set_linewidth(0.38)

    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.008, pos.y0 + 0.025, 0.009, pos.height - 0.05])
    sm = plt.cm.ScalarMappable(cmap=BLUES_CMAP, norm=mcolors.BoundaryNorm(levels, BLUES_CMAP.N))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0.1, 0.5, 1.0])
    cb.set_ticklabels(["0.1", "0.5", "1.0"])
    cb.ax.tick_params(labelsize=5.4, length=1.8, width=0.42, pad=1.4)
    cb.outline.set_linewidth(0.42)
    cb.set_label("Wet frequency", fontsize=5.5, labelpad=1.8)


def draw_panel_b_teton(ax):
    """Teton (1976) flood extent vs 6 USGS Hydrologic Atlas plates."""
    tm = np.load(CACHE_DIR / "teton_map_v1.npz")
    cat = tm["cat"]
    z = tm["z"].astype(float)
    ext = tm["ext"].astype(float)
    dam = tm["dam"].astype(float)
    places_k = [str(k) for k in tm["places_k"]]
    places_xy = tm["places_xy"].astype(float)
    riv_xy = tm["riv_xy"].astype(float)
    riv_off = tm["riv_off"]

    c0x, c0y = float(dam[0]), float(dam[1])
    ext_km = [(ext[0] - c0x) / 1e3, (ext[1] - c0x) / 1e3, (ext[2] - c0y) / 1e3, (ext[3] - c0y) / 1e3]
    # Match vertical extent symmetrically to ax_b physical aspect (1.317) so 2a & 2b align on identical top/bottom rails
    box_aspect_b = (0.415 * 183.0) / (0.395 * 146.0)
    dx_km = ext_km[1] - ext_km[0]
    target_dy = dx_km / box_aspect_b
    ymid = 0.5 * (ext_km[2] + ext_km[3])
    view_km = [ext_km[0], ext_km[1], ymid - 0.5 * target_dy, ymid + 0.5 * target_dy]
    H, W = z.shape
    bm_teton = qb.get_imagery_hillshade_basemap(
        (c0x + view_km[0] * 1e3, c0y + view_km[2] * 1e3, c0x + view_km[1] * 1e3, c0y + view_km[3] * 1e3),
        "EPSG:32612", target_px=800, hillshade_strength=0.46, saturation=0.50, lift=0.25
    )
    ax.imshow(bm_teton, extent=view_km, origin="upper", interpolation="bilinear", zorder=1, rasterized=True)

    # USGS NHD rivers in muted cerulean
    lines = np.split(riv_xy, riv_off[1:-1])
    segs_km = [np.column_stack([(s[:, 0] - c0x) / 1e3, (s[:, 1] - c0y) / 1e3]) for s in lines if len(s) >= 2]
    if segs_km:
        ax.add_collection(LineCollection(segs_km, colors=COL_RIVER, linewidths=0.48, alpha=0.65, zorder=2, rasterized=True))

    gx_km = np.linspace(ext_km[0], ext_km[1], W)
    gy_km = np.linspace(ext_km[3], ext_km[2], H)

    # Modelled extent ((cat == 1) | (cat == 3)) and USGS observed extent ((cat == 1) | (cat == 2))
    mod_s = gaussian_filter(((cat == 1) | (cat == 3)).astype(float), sigma=0.75)
    obs_bin = ndi.binary_closing((cat == 1) | (cat == 2), structure=np.ones((3, 3)))
    obs_s = gaussian_filter(obs_bin.astype(float), sigma=0.75)

    cf = ax.contourf(gx_km, gy_km, mod_s, levels=[0.45, 1.5], colors=["#4292c6"], alpha=0.75, antialiased=True, zorder=3)
    cf.set_rasterized(True)
    ax.contour(gx_km, gy_km, mod_s, levels=[0.45], colors=["#1d4e89"], linewidths=0.35, alpha=0.55, zorder=3.5)
    ax.contour(gx_km, gy_km, obs_s, levels=[0.5], colors=[COL_OFFICIAL], linewidths=0.80, zorder=5)

    # Dam & key valley towns (Wilford, Sugar City, Rexburg)
    ax.scatter([0.0], [0.0], s=36, marker="^", facecolor=COL_DAM, edgecolor="white", lw=0.6, zorder=8)
    ln_td = ax.plot([0.0, -1.3], [0.0, 2.7], color="#475569", lw=0.45, zorder=7.5)[0]
    td = ax.text(-1.5, 2.9, "Teton Dam", fontsize=5.4, fontweight="bold",
                 color=COL_DAM, ha="right", va="bottom", path_effects=HALO, zorder=9)
    td._labels_line = ln_td

    show_towns = {
        "Wilford": (-0.6, 1.55, "right", "bottom"),
        "Sugar City": (0.6, 0.4, "left", "bottom"),
        "Rexburg": (-0.6, -0.5, "right", "top"),
    }
    for nm, (px, py) in zip(places_k, places_xy):
        if nm in show_towns:
            kx, ky = (px - c0x) / 1e3, (py - c0y) / 1e3
            dx, dy, ha, va = show_towns[nm]
            ax.scatter([kx], [ky], s=14, marker="o", facecolor="white", edgecolor="#111111", lw=0.65, zorder=7)
            tl = ax.text(kx + dx, ky + dy, nm, fontsize=5.2, color="#111111",
                         ha=ha, va=va, path_effects=HALO, zorder=9)
            tl._labels_line = "any"

    tn = ax.text(0.0, 1.02, "Teton (1976)", transform=ax.transAxes,
                 fontsize=6.2, fontweight="bold", color="#111111", ha="left", va="bottom", zorder=10)
    tn._labels_line = "any"

    ax.set_xlim(view_km[0], view_km[1])
    ax.set_ylim(view_km[2], view_km[3])
    ax.set_aspect("equal")
    ax.set_xlabel("East of breach (km)", labelpad=1.8)
    ax.set_ylabel("North of breach (km)", labelpad=1.8)
    draw_scalebar(ax, view_km[1] - 14.5, view_km[2] + 2.2, 10.0, "10 km", dy_text=0.65)
    draw_north_arrow(ax, view_km[1] - 1.9, view_km[2] + 6.2, 2.4)

    leg_h = [
        mpatches.Patch(facecolor="#4292c6", alpha=0.78, edgecolor="none", label="Modelled extent"),
        Line2D([0], [0], color=COL_OFFICIAL, lw=0.85, label="Observed extent (USGS)"),
    ]
    leg = ax.legend(handles=leg_h, loc="lower left", frameon=True, facecolor="white",
                    edgecolor="#cbd5e1", framealpha=0.92, borderpad=0.24, labelspacing=0.18,
                    handlelength=1.1, handletextpad=0.30, fontsize=5.15)
    leg.get_frame().set_linewidth(0.38)


def draw_panel_c_sardoba(ax):
    """Sardoba (2020) alluvial flood vs Sentinel-1 radar flood body (>= 1 km2)."""
    S_DIR = GS / "sardoba"
    with rasterio.open(S_DIR / "observed" / "s1_20200505_water.tif") as r:
        W_obs = r.read(1)
        TR = r.transform
        s1_crs = str(r.crs)
        H, W = W_obs.shape

    step = 4
    w_sub = W_obs[::step, ::step]
    Hs, Ws = w_sub.shape

    LAB, NL = ndi.label(W_obs == 1)
    pix = abs(TR.a * TR.e)
    SZ = ndi.sum(W_obs == 1, LAB, range(1, NL + 1)) * pix / 1e6
    body_ids = np.flatnonzero(SZ >= 1.0) + 1
    obs_body_full = np.isin(LAB, body_ids)
    obs_body = obs_body_full[::step, ::step].astype(float)

    pk = pickle.load(open(S_DIR / "runs" / "sardoba_measured_mesh.pkl", "rb"))
    m = pk["mesh"] if isinstance(pk, dict) else pk
    E = np.load(S_DIR / "runs" / "sardoba_measured.npz")
    n = len(m.xc)
    ts = np.asarray(E["t_snap"])
    k_t = int(np.argmin(np.abs(ts - 96.0)))
    wet_c = (E["z_snap"][k_t][:n] - m.cell_z[:n, 0]) > 0.05
    real = np.flatnonzero(m.area[:n] >= 1.0)

    J, I = np.meshgrid(np.arange(Ws), np.arange(Hs))
    X = TR.c + (J * step + 0.5 * step) * TR.a
    Y = TR.f + (I * step + 0.5 * step) * TR.e
    d, idx = cKDTree(np.column_stack([m.xc[real], m.yc[real]])).query(np.column_stack([X.ravel(), Y.ravel()]))
    in_m = (d <= 1.5 * np.sqrt(np.median(m.area[real]))).reshape(Hs, Ws)
    mod_wet = (wet_c[real[idx]].reshape(Hs, Ws)) & in_m

    sc = json.loads((S_DIR / "cases" / "sardoba_measured" / "case.json").read_text())
    c0 = np.asarray(sc["breach"]["line"], float).mean(axis=0)

    union = mod_wet | (obs_body > 0.5)
    iy, ix = np.nonzero(union)
    x0_i, x1_i = max(ix.min() - 10, 0), min(ix.max() + 14, Ws - 1)
    y0_i, y1_i = max(iy.min() - 12, 0), min(iy.max() + 26, Hs - 1)

    m_c = mod_wet[y0_i:y1_i, x0_i:x1_i].astype(float)
    b_c = obs_body[y0_i:y1_i, x0_i:x1_i]

    gx_km = (TR.c + (np.arange(x0_i, x1_i) * step + 0.5 * step) * TR.a - c0[0]) / 1e3
    gy_km = (TR.f + (np.arange(y0_i, y1_i) * step + 0.5 * step) * TR.e - c0[1]) / 1e3
    ext_km = [gx_km[0], gx_km[-1], gy_km[-1], gy_km[0]]

    # Match horizontal extent symmetrically to ax_c physical aspect (1.212) so 2c fills its full box cleanly
    box_aspect_c = (0.382 * 183.0) / (0.395 * 146.0)
    dy_km = ext_km[3] - ext_km[2]
    target_dx = dy_km * box_aspect_c
    xmid = 0.5 * (ext_km[0] + ext_km[1])
    view_km = [xmid - 0.5 * target_dx, xmid + 0.5 * target_dx, ext_km[2], ext_km[3]]

    sard_bounds = (
        c0[0] + view_km[0] * 1e3, c0[1] + view_km[2] * 1e3,
        c0[0] + view_km[1] * 1e3, c0[1] + view_km[3] * 1e3,
    )
    bm_sard = qb.get_imagery_hillshade_basemap(
        sard_bounds, s1_crs, target_px=750, hillshade_strength=0.38, saturation=0.48, lift=0.26
    )
    ax.imshow(bm_sard, extent=view_km, origin="upper", interpolation="bilinear", zorder=1, rasterized=True)

    m_smooth = gaussian_filter(m_c, sigma=0.75)
    cf = ax.contourf(gx_km, gy_km, m_smooth, levels=[0.45, 1.5], colors=["#4292c6"], alpha=0.75, antialiased=True, zorder=3)
    cf.set_rasterized(True)
    ax.contour(gx_km, gy_km, m_smooth, levels=[0.45], colors=["#1d4e89"], linewidths=0.45, alpha=0.80, zorder=3.5)
    ax.contour(gx_km, gy_km, gaussian_filter(b_c, 0.75), levels=[0.5],
               colors=[COL_OFFICIAL], linewidths=0.90, zorder=5)

    ax.scatter([0.0], [0.0], s=36, marker="^", facecolor=COL_DAM, edgecolor="white", lw=0.6, zorder=8)
    td = ax.text(2.6, 0.0, "Sardoba\nbreach", fontsize=5.4, fontweight="bold",
                 color=COL_DAM, ha="left", va="center", path_effects=HALO, zorder=9)
    tn = ax.text(0.0, 1.02, "Sardoba (2020)", transform=ax.transAxes,
                 fontsize=6.2, fontweight="bold", color="#111111", ha="left", va="bottom", zorder=10)
    td._labels_line = "any"; tn._labels_line = "any"

    ax.set_xlim(view_km[0], view_km[1])
    ax.set_ylim(view_km[2], view_km[3])
    ax.set_aspect("equal")
    ax.set_xlabel("East of breach (km)", labelpad=1.8)
    ax.set_ylabel("North of breach (km)", labelpad=1.8)
    draw_scalebar(ax, view_km[1] - 13.5, view_km[2] + 2.8, 10.0, "10 km", dy_text=0.85)
    draw_north_arrow(ax, view_km[1] - 2.6, view_km[2] + 6.6, 5.0)

    leg_h = [
        mpatches.Patch(facecolor="#4292c6", alpha=0.78, edgecolor="none", label="Modelled extent"),
        Line2D([0], [0], color=COL_OFFICIAL, lw=0.90, label=r"Sentinel-1 ($\geq 1\,\mathrm{km^2}$)"),
    ]
    leg = ax.legend(handles=leg_h, loc="lower left", frameon=True, facecolor="white",
                    edgecolor="#cbd5e1", framealpha=0.92, borderpad=0.24, labelspacing=0.18,
                    handlelength=1.1, handletextpad=0.30, fontsize=5.15)
    leg.get_frame().set_linewidth(0.38)


def draw_panel_d_scorecard(ax):
    """Unified 0-1 cross-disaster validation scorecard across Derna, Teton, and Sardoba."""
    D = GS / "derna"
    hwm = json.loads((D / "validation_HWM_Nemnem2025.json").read_text())
    ems = json.loads((D / "validation_EMSR696.json").read_text())
    tet = json.loads((Path(__file__).resolve().parent.parent / "data" / "validation_open" / "teton_results.json").read_text())["runs"]
    sard = json.loads((GS / "sardoba" / "validation_S1_20200505.json").read_text())

    # Group shading
    ax.axhspan(6.4, 9.5, color="#f8fafc", zorder=0)
    ax.axhspan(3.6, 6.0, color="#ffffff", zorder=0)
    ax.axhspan(0.2, 3.2, color="#f8fafc", zorder=0)
    ax.axhline(6.2, color="#e2e8f0", lw=0.6, zorder=1)
    ax.axhline(3.4, color="#e2e8f0", lw=0.6, zorder=1)

    SCORE_X = 1.045
    t_hdr = ax.text(SCORE_X, 9.62, "Score", fontsize=5.1, fontweight="bold", color="#64748b",
                    ha="left", va="bottom", clip_on=False)
    t_hdr._labels_line = "any"

    # 1. Derna (2023) — Midway ensemble IQR / 10-90% + Armon..Nemnem inflow range
    mid_ks = sorted(k for k in hwm if k.startswith("midway_s") and k in ems)
    arm_ks = sorted(k for k in hwm if k.startswith("armon_s") and k in ems)
    nem_ks = sorted(k for k in hwm if k.startswith("nemnem_s") and k in ems)
    derna_rows = [
        (8.9, "WSE NSE (w1c)", lambda k: hwm[k]["within_one_cell"]["nse"], 0.57),
        (7.9, "Flood-extent CSI", lambda k: ems[k]["depth_0.05"]["CSI"], None),
        (6.9, "Destroyed buildings hit", lambda k: ems[k]["destroyed"]["share_wet"], None),
    ]
    for y, _, fn, ref_x in derna_rows:
        vals = np.array([fn(k) for k in mid_ks], float)
        p10, p25, med, p75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])
        arm_m = float(np.median([fn(k) for k in arm_ks]))
        nem_m = float(np.median([fn(k) for k in nem_ks]))
        ax.plot([arm_m, nem_m], [y - 0.16, y - 0.16], color="#94a3b8", lw=0.85, zorder=2)
        ax.scatter([arm_m, nem_m], [y - 0.16, y - 0.16], s=9, marker="|", color="#64748b", lw=0.8, zorder=2.5)
        ax.plot([p10, p90], [y + 0.06, y + 0.06], color="#93c5fd", lw=1.2, solid_capstyle="round", zorder=3)
        ax.plot([p25, p75], [y + 0.06, y + 0.06], color=COL_BLUE, lw=2.5, solid_capstyle="butt", zorder=3.5)
        ax.scatter([med], [y + 0.06], s=22, marker="o", facecolor=COL_BLUE, edgecolor="white", lw=0.45, zorder=4)
        tv = ax.text(SCORE_X, y, f"{med:.2f}", fontsize=5.3, fontweight="bold", color=COL_BLUE,
                     va="center", ha="left", clip_on=False)
        tv._labels_line = "any"
        if ref_x is not None:
            ax.plot([ref_x, ref_x], [y - 0.03, y + 0.36], color="#475569", lw=0.75, ls="--", zorder=2)
            tr = ax.text(ref_x, y + 0.39, f"Published {ref_x:.2f}", fontsize=4.8, color="#475569", ha="center", va="bottom")
            tr._labels_line = "any"

    # 2. Teton (1976) — Baseline (30m n=0.03) + 7-run mesh/roughness span + 6-plate spread
    t_base = next(r for r in tet if r["run"] == "teton_r1_30mN_n0.03")
    csis_7 = [r["csi"] for r in tet]
    hits_7 = [sum(v["hit"] for v in r["sheets"].values()) / sum(v["obs"] for v in r["sheets"].values()) for r in tet]
    sheet_csis = [v["hit"] / max(v["hit"] + v["miss"] + v["fa"], 1e-6) for v in t_base["sheets"].values()]

    ax.scatter(sheet_csis, np.full(len(sheet_csis), 5.52), s=11, facecolor="white", edgecolor="#64748b", lw=0.65, alpha=0.92, zorder=2.8)
    ax.plot([min(csis_7), max(csis_7)], [5.25, 5.25], color=COL_DAM, lw=2.4, solid_capstyle="butt", zorder=3.5)
    ax.scatter([t_base["csi"]], [5.25], s=22, marker="D", facecolor=COL_DAM, edgecolor="white", lw=0.45, zorder=4)
    tv = ax.text(SCORE_X, 5.25, f"{t_base['csi']:.2f}", fontsize=5.3, fontweight="bold", color=COL_DAM,
                 va="center", ha="left", clip_on=False)
    tv._labels_line = "any"

    base_hit = sum(v["hit"] for v in t_base["sheets"].values()) / sum(v["obs"] for v in t_base["sheets"].values())
    ax.plot([min(hits_7), max(hits_7)], [4.25, 4.25], color=COL_DAM, lw=2.4, solid_capstyle="butt", zorder=3.5)
    ax.scatter([base_hit], [4.25], s=22, marker="D", facecolor=COL_DAM, edgecolor="white", lw=0.45, zorder=4)
    tv = ax.text(SCORE_X, 4.25, f"{base_hit:.2f}", fontsize=5.3, fontweight="bold", color=COL_DAM,
                 va="center", ha="left", clip_on=False)
    tv._labels_line = "any"

    # 3. Sardoba (2020) — Measured soil + SoilGrids infiltration sensitivity envelope
    s_runs = [v for k, v in sard.items() if isinstance(v, dict) and k.startswith("sardoba_")]
    s_meas = sard["sardoba_measured"]
    sard_rows = [
        (2.65, "Flood-body hit (≥1 km²)",
         s_meas["post_hoc_A15"]["flood_body_patches_ge_1km2"]["hit_rate"],
         [r["post_hoc_A15"]["flood_body_patches_ge_1km2"]["hit_rate"] for r in s_runs]),
        (1.65, "All Sentinel-1 hit", s_meas["hit_rate"], [r["hit_rate"] for r in s_runs]),
        (0.65, "All Sentinel-1 CSI", s_meas["CSI"], [r["CSI"] for r in s_runs]),
    ]
    for y, _, val, span in sard_rows:
        ax.plot([min(span), max(span)], [y, y], color="#fb923c", lw=1.35, solid_capstyle="round", zorder=3)
        ax.scatter([val], [y], s=22, marker="s", facecolor=COL_FINDING, edgecolor="white", lw=0.45, zorder=4)
        tv = ax.text(SCORE_X, y, f"{val:.2f}", fontsize=5.3, fontweight="bold", color=COL_FINDING,
                     va="center", ha="left", clip_on=False)
        tv._labels_line = "any"

    yticks = [8.9, 7.9, 6.9, 5.25, 4.25, 2.65, 1.65, 0.65]
    ylabels = [
        "WSE NSE (w1c)", "Flood-extent CSI", "Destroyed buildings hit",
        "Flood-extent CSI", "Observed flood hit",
        "Flood-body hit (≥1 km²)", "All Sentinel-1 hit", "All Sentinel-1 CSI",
    ]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=5.45)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.1, 9.65)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xticklabels(["0.0", "0.25", "0.50", "0.75", "1.0"])
    ax.set_xlabel("Validation score", labelpad=1.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_bounds(0.0, 1.0)
    ax.grid(axis="x", color="#e2e8f0", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=COL_BLUE, ms=4.3, markeredgecolor="white", markeredgewidth=0.4, label="Derna (2023)"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor=COL_DAM, ms=4.2, markeredgecolor="white", markeredgewidth=0.4, label="Teton (1976)"),
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor=COL_FINDING, ms=4.2, markeredgecolor="white", markeredgewidth=0.4, label="Sardoba (2020)"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.03, 1.015), ncol=3, frameon=False,
              borderpad=0.0, columnspacing=0.75, handlelength=0.9, handletextpad=0.25, fontsize=5.2)

    from matplotlib.legend import Legend
    lh_sec = [
        Line2D([0], [0], color="#94a3b8", lw=1.1, marker="|", ms=4.5, markeredgecolor="#64748b", label="Inflow range"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#64748b", markeredgewidth=0.75, ms=3.5, label="USGS sheets"),
    ]
    leg_sec = Legend(ax, lh_sec, ["Inflow range", "USGS sheets"], loc="lower right",
                     bbox_to_anchor=(0.99, 0.03), frameon=False, borderpad=0.0,
                     labelspacing=0.22, handlelength=1.1, handletextpad=0.28, fontsize=4.85)
    ax.add_artist(leg_sec)


def main():
    fig = plt.figure(figsize=(183.0 / 25.4, 146.0 / 25.4), facecolor="white")

    ax_a = fig.add_axes([0.058, 0.548, 0.382, 0.395])
    ax_b = fig.add_axes([0.562, 0.548, 0.415, 0.395])
    ax_c = fig.add_axes([0.058, 0.070, 0.382, 0.395])
    ax_d = fig.add_axes([0.620, 0.070, 0.340, 0.382])

    draw_panel_a_derna(ax_a, fig)
    draw_panel_b_teton(ax_b)
    draw_panel_c_sardoba(ax_c)
    draw_panel_d_scorecard(ax_d)

    fig.canvas.draw()
    pa, pb, pc, pd = ax_a.get_position(), ax_b.get_position(), ax_c.get_position(), ax_d.get_position()
    fig.text(0.010, pa.y1 + 0.014, "a", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.512, pb.y1 + 0.014, "b", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.010, pc.y1 + 0.014, "c", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.512, pd.y1 + 0.014, "d", fontsize=9.0, fontweight="bold", va="bottom", ha="left")

    pdf_path = OUT_DIR / "fig2_validation.pdf"
    png_path = OUT_DIR / "fig2_validation.png"
    art_png = ART_DIR / "fig2_validation.png"
    fig.savefig(pdf_path, format="pdf", dpi=200)
    fig.savefig(png_path, format="png", dpi=300)
    fig.savefig(art_png, format="png", dpi=300)
    from PIL import Image
    Image.open(png_path).convert("L").save(ART_DIR / "fig2_validation_grey.png")
    n_probs = nature_audit.audit(fig, "fig2_validation", pdf_path=pdf_path)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (nature_audit issues={n_probs})")


if __name__ == "__main__":
    main()
