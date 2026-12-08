#!/usr/bin/env python3
"""Figure 1 (Global-to-regional geophysical scope, 15-dam testbed, scaling, and ensemble divergence).

Balanced 2 x 2 editorial figure (183 mm x 146 mm) following Nature-quality standards:
- Official Survey-of-India-compliant boundaries (ne_10m_countries_ind_verified.gpkg)
- Shaded terrain relief + ocean bathymetry (GRAY_50M_SR_OB) on Panel a
- Full-frame continuous DEM hillshade across Gujarat & neighbouring states on Panel b
- Minimal text on canvas, nested IQR + 10th-90th uncertainty bands, < 1.8 MB vector PDF.
"""
import csv
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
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
from rasterio.features import geometry_mask
from rasterio.warp import reproject
from shapely.ops import unary_union

sys.path.insert(0, "/Users/mirlab/DamAstra_wt_open/cases")
sys.path.insert(0, "/Users/mirlab/DamAstra_wt_open/src")
sys.path.insert(0, "/Users/mirlab/.gemini/config/skills/nature-figures/scripts")
sys.path.insert(0, "/Users/mirlab/research/antigravity_research/figures")
import insight_common as ic
import nature_audit
import _qgis_basemap as qb

# ------------------------------------------------------------------ Styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 6.8,
    "axes.labelsize": 6.8,
    "axes.titlesize": 7.0,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "legend.fontsize": 5.6,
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
COL_BLUE = "#2171b5"
COL_DAM = "#1b2a4a"
COL_WATER = "#e6f0f8"
COL_LAND = "#f2f1ed"
COL_BORDER = "#7b838f"
COL_RIVER = "#8ab4d0"
COL_DIST = "#d1d5db"

HALO = [pe.withStroke(linewidth=1.6, foreground="white", alpha=0.95)]
HALO_THIN = [pe.withStroke(linewidth=1.1, foreground="white", alpha=0.92)]

OUT_DIR = Path("/Users/mirlab/research/antigravity_research/figures")
CACHE_DIR = OUT_DIR / "_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path("/Users/mirlab/.gemini/antigravity/brain/05a19a26-7f2a-433e-b563-c30de9a8ea03")
EV2 = Path.home() / "DamAstra_runs" / "ensemble_v2"
DATA = Path.home() / "DamAstra_data"
GS = DATA / "global_south"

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


def whisper_relief_full_rgba(z, dx, dy, inside_guj, land_mask, zfac=4.5, z_hi=520.0):
    """Full-frame warm-stone relief inside Gujarat + muted continuous relief on neighbouring land."""
    zf = np.where(np.isfinite(z), z, np.nanmedian(z))
    gy, gx = np.gradient(zf * zfac, dy, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    hs = np.clip(
        np.sin(np.deg2rad(45.0)) * np.cos(slope)
        + np.cos(np.deg2rad(45.0)) * np.sin(slope) * np.cos(np.deg2rad(315.0) - aspect),
        0.0, 1.0,
    )
    zn = np.clip(zf - np.nanpercentile(zf[land_mask], 5), 0.0, z_hi)
    t = np.sqrt(zn / max(z_hi, 1.0))
    # Focal warm editorial stone inside Gujarat
    r_b = 0.961 * (1.0 - t) + 0.878 * t
    g_b = 0.953 * (1.0 - t) + 0.858 * t
    b_b = 0.932 * (1.0 - t) + 0.812 * t
    shade = 0.86 + 0.145 * hs

    rgb = np.stack([
        np.clip(r_b * shade, 0.0, 1.0),
        np.clip(g_b * shade, 0.0, 1.0),
        np.clip(b_b * shade, 0.0, 1.0),
    ], axis=-1)

    # Blend neighbouring land 58% toward pale warm neutral so Gujarat pops while relief stays continuous
    muted = np.array([0.953, 0.949, 0.933], dtype=np.float32)
    rgb = np.where(inside_guj[..., None], rgb, 0.42 * rgb + 0.58 * muted)

    rgba = np.zeros((*z.shape, 4), dtype=np.float32)
    rgba[..., :3] = rgb
    rgba[..., 3] = np.where(land_mask, 1.0, 0.0)
    return rgba


STATS = json.loads(Path("/Users/mirlab/research/antigravity_research/manuscript/generated/stats_summary.json").read_text())


def load_dam_table():
    rows = []
    for d in DAMS_ALL:
        n_f = int(STATS["dams"][d]["n_ens_F"])
        zf = json.loads((EV2 / "_insight" / f"zones_{d}_F.json").read_text())
        allowed_f = set(sorted(int(x) for x in zf["run_ids"])[:n_f])
        rf = {int(r["run"]): r for r in csv.DictReader(open(EV2 / f"{d}_F.csv"))}
        ens_f = [r for i, r in rf.items() if i in allowed_f and r["status"] == "ok"]
        v_f = float(np.median([float(r["V_Mm3"]) for r in ens_f]))
        m = np.load(EV2 / f"{d}_F" / "mesh.npz")
        r1 = np.load(EV2 / f"{d}_F" / "run_-1.npz")
        mcrs = ic.model_crs(d, "F")
        tr = Transformer.from_crs(mcrs, "EPSG:4326", always_xy=True)
        arr = r1["arr"].astype(float) - float(r1["t_breach_h"])
        ok = np.isfinite(arr) & (arr >= 0) & (m["area"] >= 1)
        if ok.any():
            k0 = np.flatnonzero(ok)[np.argmin(arr[ok])]
            lon, lat = tr.transform(float(m["xc"][k0]), float(m["yc"][k0]))
        else:
            lon, lat = tr.transform(float(np.median(m["xc"])), float(np.median(m["yc"])))
        rows.append(dict(dam=d, label=SHORT_LABEL[d], lon=lon, lat=lat, v_f=v_f))
    rows.sort(key=lambda x: x["v_f"])
    for idx, r in enumerate(rows, 1):
        r["rank"] = idx
    return rows


def load_machchhu_coord():
    pack = DATA / "machchhu" / "pack"
    with rasterio.open(pack / "dem.tif") as r:
        crs = r.crs
    gj = json.loads((pack / "geometry.geojson").read_text())
    for feat in gj["features"]:
        if feat["properties"].get("role") == "dam_axis":
            coords = np.asarray(feat["geometry"]["coordinates"], float)
            mid = coords[len(coords) // 2]
            tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            lon, lat = tr.transform(float(mid[0]), float(mid[1]))
            return float(lon), float(lat)
    return 70.8835, 22.7614


def get_cached_geometries_and_full_topo(lon0, lon1, lat0, lat1, res_deg=0.01):
    topo_cache = CACHE_DIR / "guj_topo_full_v2.npz"
    dist = gpd.read_file(DATA / "exposure" / "derived" / "shrug_pc11dist" / "district.gpkg")
    guj = dist[dist["pc11_state_id"] == "24"].copy()
    guj_union = guj.geometry.union_all()
    if topo_cache.exists():
        rgba = np.load(topo_cache)["rgba"]
    else:
        ne = gpd.read_file(CACHE_DIR / "ne_10m_countries_ind_verified.gpkg").cx[lon0 - 1:lon1 + 1, lat0 - 1:lat1 + 1]
        land_union = unary_union(list(ne.geometry) + [guj_union])
        W = int(np.ceil((lon1 - lon0) / res_deg))
        H = int(np.ceil((lat1 - lat0) / res_deg))
        T = rasterio.transform.from_origin(lon0, lat1, res_deg, res_deg)
        srcs, _, _ = ic.dem_tiles((lon0, lat0, lon1, lat1))
        z = np.full((H, W), np.nan, np.float32)
        for s in srcs:
            tmp = np.full((H, W), np.nan, np.float32)
            reproject(
                rasterio.band(s, 1), tmp,
                src_transform=s.transform, src_crs=s.crs,
                dst_transform=T, dst_crs="EPSG:4326",
                resampling=Resampling.average,
                src_nodata=s.nodata, dst_nodata=np.nan,
            )
            z = np.where(np.isfinite(tmp), tmp, z)
            s.close()
        z = z.astype(np.float64)
        z[(z < -100) | (z > 4000)] = np.nan
        inside_guj = ~geometry_mask([guj_union], out_shape=z.shape, transform=T, invert=False)
        land_mask = ~geometry_mask([land_union], out_shape=z.shape, transform=T, invert=False)
        rgba = whisper_relief_full_rgba(
            z, dx=res_deg * 103000.0, dy=res_deg * 111000.0,
            inside_guj=inside_guj, land_mask=land_mask,
        )
        np.savez_compressed(topo_cache, rgba=rgba)
    return dist, guj, guj_union, rgba


def compute_or_load_ratios():
    cache_file = CACHE_DIR / "fig1_ratios_v3_locked.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    out = {}
    for scen in ("F", "D"):
        rq, ra, rp, r_plaus = [], [], [], []
        for d in DAMS_ALL:
            n_ens = int(STATS["dams"][d][f"n_ens_{scen}"])
            zj = json.loads((EV2 / "_insight" / f"zones_{d}_{scen}.json").read_text())
            allowed = set(sorted(int(x) for x in zj["run_ids"])[:n_ens])
            rows = list(csv.DictReader(open(EV2 / f"{d}_{scen}.csv")))
            off_row = [r for r in rows if int(r["run"]) == -1 and r["status"] == "ok"][0]
            ens_rows = [r for r in rows if int(r["run"]) in allowed and r["status"] == "ok"]
            oq, oa = float(off_row["Qp"]), float(off_row["h3plus_ha"])
            if oq > 0:
                rq.extend([float(r["Qp"]) / oq for r in ens_rows])
            if oa > 0:
                ra.extend([float(r["h3plus_ha"]) / oa for r in ens_rows])

            R = ic.Runs(d, scen)
            W = ic.cell_weights(R)["ghsl2025"]
            idx_locked = [j for j, rid in enumerate(R.ids) if int(rid) in allowed]
            op = float(W[R.official["h3"] & R.real].sum())
            if op > 0 and idx_locked:
                for j in idx_locked:
                    rp.append(float(W[R.mask("h3", j) & R.real].sum()) / op)
                p_h3 = np.mean([R.mask("h3", j) for j in idx_locked], axis=0)
                plaus_pop = float(W[(p_h3 >= ic.PLAUS) & R.real].sum())
                r_plaus.append(plaus_pop / op)

        out[scen] = {
            "qp": np.asarray(rq, float).tolist(),
            "area": np.asarray(ra, float).tolist(),
            "pop_member": np.asarray(rp, float).tolist(),
            "pop_plaus": np.asarray(r_plaus, float).tolist(),
        }
    cache_file.write_text(json.dumps(out))
    return out


def draw_scalebar(ax, x0, y0, length_units, label, color="#1f2937", lw=1.1, fontsize=5.5, dy_text=0.0):
    ax.plot([x0, x0 + length_units], [y0, y0], color=color, lw=lw, solid_capstyle="butt", zorder=12)
    th = dy_text * 0.32 if dy_text else length_units * 0.035
    ax.plot([x0, x0], [y0 - th, y0 + th], color=color, lw=0.65, zorder=12)
    ax.plot([x0 + length_units, x0 + length_units], [y0 - th, y0 + th], color=color, lw=0.65, zorder=12)
    t = ax.text(
        x0 + 0.5 * length_units, y0 + (dy_text if dy_text else length_units * 0.08),
        label, ha="center", va="bottom", fontsize=fontsize, color=color,
        path_effects=HALO_THIN, zorder=13,
    )
    t._labels_line = "any"


def draw_north_arrow(ax, x, y, size_y, color="#1f2937"):
    ax.annotate(
        "", xy=(x, y + size_y), xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=0.80, mutation_scale=6.2),
        zorder=13,
    )
    t = ax.text(
        x, y + size_y * 1.12, "N", ha="center", va="bottom",
        fontsize=5.5, fontweight="bold", color=color, path_effects=HALO_THIN, zorder=13,
    )
    t._labels_line = "any"


def draw_panel_a_geophysical(ax, guj_union):
    """Panel a: Afro-Eurasia geophysical relief + bathymetry with verified Survey-of-India boundaries."""
    lon0, lon1, lat0, lat1 = 15.0, 100.0, -2.0, 52.0

    # Load Natural Earth GRAY_50M_SR_OB shaded relief + ocean bathymetry cropped to region
    with rasterio.open(CACHE_DIR / "gray_50m_sr_ob_region.tif") as src:
        win = rasterio.windows.from_bounds(lon0, lat0, lon1, lat1, src.transform).round_offsets().round_lengths()
        sr = src.read(1, window=win).astype(np.float32) / 255.0
        T = src.window_transform(win)
        H, W = sr.shape

    ne = gpd.read_file(CACHE_DIR / "ne_10m_countries_ind_verified.gpkg").cx[lon0 - 2:lon1 + 2, lat0 - 2:lat1 + 2]
    land_mask = ~geometry_mask(list(ne.geometry), out_shape=(H, W), transform=T, invert=False)

    # QGIS-style CartoDB Positron + Esri World Hillshade over land blended cleanly with cerulean bathymetry
    land_qgis = qb.get_positron_hillshade_basemap(
        (lon0, lat0, lon1, lat1), "EPSG:4326", target_px=max(W, H), hillshade_strength=0.48, lift=0.06
    ).astype(np.float32) / 255.0
    if land_qgis.shape[:2] != (H, W):
        from PIL import Image as _PILImage
        land_qgis = np.asarray(
            _PILImage.fromarray((land_qgis * 255).astype(np.uint8)).resize((W, H), _PILImage.BILINEAR),
            dtype=np.float32,
        ) / 255.0
    ocean_rgb = np.stack([
        0.82 + 0.12 * sr,
        0.89 + 0.08 * sr,
        0.95 + 0.04 * sr,
    ], axis=-1)
    bg_rgb = np.where(land_mask[..., None], land_qgis, ocean_rgb).astype(np.float32)

    ax.imshow(bg_rgb, extent=[lon0, lon1, lat0, lat1], origin="upper", interpolation="bilinear", zorder=1, rasterized=True)
    ne.boundary.plot(ax=ax, color="#6b7280", linewidth=0.32, zorder=2, rasterized=True)

    # Emphasize official India international boundary cleanly (zero internal disputed lines)
    ind = ne[ne["ADMIN"] == "India"]
    ind.boundary.plot(ax=ax, color="#374151", linewidth=0.56, zorder=2.5, rasterized=True)

    # Highlight Gujarat primary 15-dam testbed + Panel b zoom rectangle
    gpd.GeoSeries([guj_union]).plot(ax=ax, facecolor=COL_FINDING, edgecolor="#9a3412", linewidth=0.45, alpha=0.82, zorder=3)
    rect_b = mpatches.Rectangle((68.0, 20.0), 6.85, 4.95, facecolor="none", edgecolor=COL_OFFICIAL, linewidth=0.85, zorder=5)
    ax.add_patch(rect_b)
    tb = ax.text(75.05, 24.95, "b", fontsize=7.0, fontweight="bold", color=COL_OFFICIAL,
                 ha="left", va="top", path_effects=HALO, zorder=8)
    tb._labels_line = "any"

    # Minimal 1-word site labels with unified historical marker (triangle)
    ax.scatter([22.63], [32.75], s=30, marker="^", facecolor="white", edgecolor=COL_OFFICIAL, lw=0.9, zorder=7)
    ln_d = ax.plot([22.0, 19.6], [32.2, 30.0], color="#475569", lw=0.50, ls="--", zorder=6)[0]
    td = ax.text(19.2, 29.6, "Derna", fontsize=5.8, color="#111111", ha="right", va="top", path_effects=HALO, zorder=8)
    td._labels_line = ln_d

    ax.scatter([68.42], [40.34], s=30, marker="^", facecolor="white", edgecolor=COL_OFFICIAL, lw=0.9, zorder=7)
    ln_s = ax.plot([69.2, 74.5], [40.8, 43.2], color="#475569", lw=0.50, ls="--", zorder=6)[0]
    ts = ax.text(75.2, 43.5, "Sardoba", fontsize=5.8, color="#111111", ha="left", va="center", path_effects=HALO, zorder=8)
    ts._labels_line = ln_s

    ln_g = ax.plot([69.2, 65.5], [20.0, 17.5], color="#9a3412", lw=0.55, zorder=6)[0]
    tg = ax.text(65.0, 16.8, "Gujarat", fontsize=5.9, fontweight="bold", color="#9a3412", ha="center", va="top", path_effects=HALO, zorder=8)
    tg._labels_line = ln_g

    draw_scalebar(ax, 78.5, 2.0, 1000.0 / (111.32 * np.cos(np.deg2rad(25.0))), "1,000 km", dy_text=1.1)

    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(25.0)))
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_xticklabels(["20°E", "40°E", "60°E", "80°E", "100°E"])
    ax.set_yticks([0, 20, 40])
    ax.set_yticklabels(["0°", "20°N", "40°N"])

    lh = [
        Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor=COL_OFFICIAL, markeredgewidth=0.9, markersize=4.2, label="Historical disasters"),
        mpatches.Patch(facecolor=COL_FINDING, edgecolor="#9a3412", linewidth=0.55, label="Gujarat (15 dams)"),
    ]
    ax.legend(handles=lh, loc="upper left", bbox_to_anchor=(0.015, 0.985), frameon=True, facecolor="white", edgecolor="#d1d5db",
              framealpha=0.92, borderpad=0.26, labelspacing=0.34, handletextpad=0.28, fontsize=5.2)

    # Inset locator in bottom-left for the North America Teton (1976) benchmark
    ax_in = ax.inset_axes([0.02, 0.03, 0.34, 0.28])
    ax_in.set_facecolor("#e3eef7")
    in_bg = qb.get_positron_hillshade_basemap(
        (-127.0, 23.0, -65.0, 53.0), "EPSG:4326", target_px=700, hillshade_strength=0.45, lift=0.06
    ).astype(np.float32) / 255.0
    g50 = gpd.read_file(CACHE_DIR / "ne_50m_countries.geojson").cx[-130:-62, 22:56]
    in_h, in_w = in_bg.shape[:2]
    in_T = rasterio.transform.from_bounds(-127.0, 23.0, -65.0, 53.0, in_w, in_h)
    in_land = ~geometry_mask(list(g50.geometry), out_shape=(in_h, in_w), transform=in_T, invert=False)
    in_ocean = np.array([0.875, 0.925, 0.968], dtype=np.float32)
    in_rgb = np.where(in_land[..., None], in_bg, in_ocean)
    ax_in.imshow(in_rgb, extent=[-127.0, -65.0, 23.0, 53.0], origin="upper", interpolation="bilinear", zorder=0, rasterized=True)
    g50.boundary.plot(ax=ax_in, color="#6b7280", linewidth=0.28, zorder=1, rasterized=True)
    ax_in.scatter([-111.54], [43.91], s=24, marker="^", facecolor="white", edgecolor=COL_OFFICIAL, lw=0.85, zorder=5)
    t_tet = ax_in.text(-105.0, 41.8, "Teton", fontsize=5.2, color="#111111", ha="left", va="top", path_effects=HALO, zorder=6)
    t_tet._labels_line = "any"
    t_usa = ax_in.text(-67.2, 24.5, "USA (inset)", fontsize=4.9, style="italic", color="#475569", ha="right", va="bottom", path_effects=HALO_THIN, zorder=6)
    t_usa._labels_line = "any"
    ax_in.set_xlim(-127, -65)
    ax_in.set_ylim(23, 53)
    ax_in.set_xlabel("")
    ax_in.set_ylabel("")
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(0.75)
        sp.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white", alpha=0.95)])


def draw_panel_b_gujarat(ax, dam_rows):
    """Panel b: Full-frame continuous DEM hillshade across Gujarat & adjacent terrain + 15-dam fleet."""
    lon0, lon1, lat0, lat1 = 68.0, 74.85, 20.0, 24.95
    ax.set_facecolor(COL_WATER)

    dist, guj, guj_union, topo_rgba = get_cached_geometries_and_full_topo(lon0, lon1, lat0, lat1)
    ne_full = gpd.read_file(CACHE_DIR / "ne_10m_countries_ind_verified.gpkg").cx[lon0 - 0.5:lon1 + 0.5, lat0 - 0.5:lat1 + 0.5]
    surr = dist[dist["pc11_state_id"].isin(["08", "23", "25", "26", "27"])].cx[lon0 - 0.5:lon1 + 0.5, lat0 - 0.5:lat1 + 0.5]
    surr_states = surr.dissolve(by="pc11_state_id").reset_index()

    # Use pixel-exact 30 m DEM land-masked relief so coastline mudflats and COL_WATER ocean match 1a
    ax.imshow(topo_rgba, extent=[lon0, lon1, lat0, lat1], origin="upper", interpolation="bilinear", zorder=1, rasterized=True)
    ne_full.boundary.plot(ax=ax, color="#64748b", linewidth=0.52, zorder=2.2, rasterized=True)
    surr_states.boundary.plot(ax=ax, color="#9ca3af", linewidth=0.40, zorder=2.4, rasterized=True)
    guj.plot(ax=ax, facecolor="none", edgecolor=COL_DIST, linewidth=0.20, zorder=2.6, rasterized=True)
    gpd.GeoSeries([guj_union]).boundary.plot(ax=ax, color="#475569", linewidth=0.55, zorder=4)

    osm = np.load(DATA / "exposure" / "derived" / "osm_gujarat_lines.npz")
    rivers = np.split(osm["river_xy"], osm["river_off"][1:-1])
    segs = [rv for rv in rivers if len(rv) >= 4 and rv[:, 0].max() >= lon0 and rv[:, 0].min() <= lon1 and rv[:, 1].max() >= lat0 and rv[:, 1].min() <= lat1]
    ax.add_collection(LineCollection(segs, colors=COL_RIVER, linewidths=0.30, alpha=0.58, zorder=3.0, rasterized=True))

    # 15 Gujarat dams sized by log10(fair-weather volume)
    def size_from_vol(v):
        return 15.0 + 25.0 * (np.log10(np.maximum(v, 0.5)) - np.log10(0.5)) / (np.log10(500.0) - np.log10(0.5))

    vols = np.array([r["v_f"] for r in dam_rows])
    sizes = size_from_vol(vols)
    for r, sz in zip(dam_rows, sizes):
        ax.scatter(
            [r["lon"]], [r["lat"]], s=sz, marker="o",
            facecolor=COL_DAM, edgecolor="white", linewidth=0.55, zorder=8,
        )

    # Label geographic anchors matching manuscript exemplars (non-overlapping offsets off coast/borders)
    anchor_labels = {
        "chimanabai": (-0.15, 0.28, "right", "bottom", "SH Chimanabai"),
        "wanakbori":  (-0.02, 0.30, "center", "bottom", "Wanakbori"),
        "goma":       (0.20, 0.26, "left", "bottom", "Goma"),
        "munjiyasar": (-0.28, 0.14, "right", "bottom", "Munjiyasar"),
        "dholi":      (0.22, 0.18, "left", "bottom", "Dholi"),
        "ingorala":   (-0.26, -0.18, "right", "top", "Ingorala"),
        "kantala":    (0.26, -0.24, "left", "top", "Kantala"),
    }
    for r in dam_rows:
        d = r["dam"]
        if d in anchor_labels:
            dx, dy, ha, va, lbl = anchor_labels[d]
            tx, ty = r["lon"] + dx, r["lat"] + dy
            ln = ax.plot([r["lon"], tx], [r["lat"], ty], color="#64748b", lw=0.45, zorder=7)[0]
            xoff = 0.04 if ha == "left" else (-0.04 if ha == "right" else 0.0)
            t = ax.text(tx + xoff, ty, lbl,
                        fontsize=5.5, color="#111111", ha=ha, va=va, path_effects=HALO, zorder=11)
            t._labels_line = ln

    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(22.5)))
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([69, 71, 73])
    ax.set_xticklabels(["69°E", "71°E", "73°E"])
    ax.set_yticks([21, 22, 23, 24])
    ax.set_yticklabels(["21°N", "22°N", "23°N", "24°N"])

    draw_scalebar(ax, 68.50, 20.38, 100.0 / (111.32 * np.cos(np.deg2rad(22.5))), "100 km", dy_text=0.10)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_DAM, markeredgecolor="white", markeredgewidth=0.45,
               markersize=float(np.sqrt(size_from_vol(v))), label=lbl)
        for v, lbl in ((1.0, r"1 $\mathrm{Mm^3}$"), (20.0, r"20 $\mathrm{Mm^3}$"), (400.0, r"400 $\mathrm{Mm^3}$"))
    ]
    leg = ax.legend(handles=handles, title="Fair-weather\nvolume", title_fontsize=5.3,
                    loc="upper left", frameon=True, facecolor="white", edgecolor="#d1d5db",
                    framealpha=0.92, borderpad=0.26, labelspacing=0.22, handletextpad=0.30, fontsize=5.2)
    leg.get_frame().set_linewidth(0.38)


def draw_panel_c_scaling(ax):
    """Panel c: Physical Qp-vs-V scaling with log-log IQR & 10th-90th uncertainty bands."""
    off_v, off_qp = [], []
    v_grid = np.geomspace(0.45, 9500.0, 120)
    log_vg = np.log10(v_grid)

    for scen, col, ls_med, mk_sym, is_open in (
        ("F", COL_BLUE, "-", "o", False),
        ("D", COL_FINDING, "--", "s", True),
    ):
        all_lv, all_lq = [], []
        dam_meds_v, dam_meds_q = [], []
        for d in DAMS_ALL:
            n_ens = int(STATS["dams"][d][f"n_ens_{scen}"])
            zj = json.loads((EV2 / "_insight" / f"zones_{d}_{scen}.json").read_text())
            allowed = set(sorted(int(x) for x in zj["run_ids"])[:n_ens])
            rows = list(csv.DictReader(open(EV2 / f"{d}_{scen}.csv")))
            ens = [r for r in rows if int(r["run"]) in allowed and r["status"] == "ok"]
            off = [r for r in rows if int(r["run"]) == -1 and r["status"] == "ok"]
            vs = np.array([float(r["V_Mm3"]) for r in ens])
            qs = np.array([float(r["Qp"]) for r in ens])
            all_lv.extend(np.log10(vs).tolist())
            all_lq.extend(np.log10(qs).tolist())
            vm, qm = float(np.median(vs)), float(np.median(qs))
            dam_meds_v.append(vm); dam_meds_q.append(qm)

            ax.plot([np.percentile(vs, 10), np.percentile(vs, 90)], [qm, qm], color=col, lw=0.78, alpha=0.65, zorder=3)
            ax.plot([vm, vm], [np.percentile(qs, 10), np.percentile(qs, 90)], color=col, lw=0.78, alpha=0.65, zorder=3)
            if off:
                off_v.append(float(off[0]["V_Mm3"]))
                off_qp.append(float(off[0]["Qp"]))

        all_lv, all_lq = np.array(all_lv), np.array(all_lq)
        slope, inter = np.polyfit(all_lv, all_lq, 1)
        resid = all_lq - (slope * all_lv + inter)
        r10, r25, r50, r75, r90 = np.percentile(resid, [10, 25, 50, 75, 90])
        in_rng = (v_grid >= 10**all_lv.min() * 0.85) & (v_grid <= 10**all_lv.max() * 1.15)
        vx = v_grid[in_rng]
        fit_y = slope * log_vg[in_rng] + inter
        ax.fill_between(vx, 10**(fit_y + r10), 10**(fit_y + r90), color=col, alpha=0.12, edgecolor="none", zorder=1.5)
        ax.fill_between(vx, 10**(fit_y + r25), 10**(fit_y + r75), color=col, alpha=0.22, edgecolor="none", zorder=2.0)
        ax.plot(vx, 10**(fit_y + r50), color=col, lw=1.15, ls=ls_med, alpha=0.88, zorder=2.5)
        mfc = "white" if is_open else col
        mec = col if is_open else "white"
        mlw = 0.85 if is_open else 0.40
        ms_pts = 17 if is_open else 15
        ax.scatter(dam_meds_v, dam_meds_q, s=ms_pts, marker=mk_sym, facecolor=mfc, edgecolor=mec, lw=mlw, zorder=4)

    ax.scatter(off_v, off_qp, s=18, facecolor="none", edgecolor=COL_OFFICIAL, lw=0.75, zorder=6)

    d_qps, d_vs = [], []
    for p in sorted((GS / "derna" / "runs_samples").glob("midway_s*_bilad.npz")):
        z = np.load(p)
        q = z["res_q"]
        dt_s = float(z["t_h"][1] - z["t_h"][0]) * 3600.0
        d_qps.append(float(np.nanmax(q)))
        d_vs.append(float(np.nansum(np.maximum(q, 0.0)) * dt_s / 1e6))
    dv_med, dq_med = float(np.median(d_vs)), float(np.median(d_qps))
    ax.plot([dv_med, dv_med], [np.percentile(d_qps, 10), np.percentile(d_qps, 90)], color="#111111", lw=0.95, zorder=7)
    ax.scatter([dv_med], [dq_med], s=30, marker="^", facecolor="white", edgecolor="#111111", lw=0.95, zorder=8)
    ln_derna = ax.plot([dv_med * 0.90, 14.0], [dq_med * 1.15, 18000.0], color="#475569", lw=0.50, ls="--", zorder=6.5)[0]
    td = ax.text(13.2, 18500.0, "Derna", fontsize=5.5, color="#111111", ha="right", va="bottom", path_effects=HALO_THIN, zorder=9)
    td._labels_line = ln_derna

    zs = np.load(GS / "sardoba" / "runs" / "sardoba_measured.npz")
    sq = zs["res_q"]
    sdt_s = float(zs["t_h"][1] - zs["t_h"][0]) * 3600.0
    sv, sqp = float(np.nansum(np.maximum(sq, 0.0)) * sdt_s / 1e6), float(np.nanmax(sq))
    ax.scatter([sv], [sqp], s=30, marker="^", facecolor="white", edgecolor="#111111", lw=0.95, zorder=8)
    ts = ax.text(sv * 1.25, sqp * 0.85, "Sardoba", fontsize=5.5, color="#111111", ha="left", va="center", path_effects=HALO_THIN, zorder=9)
    ts._labels_line = "any"

    # Teton 1976 real-disaster anchor from locked teton_results.json (261 Mm3, canyon peak)
    t_runs = {r["run"]: r for r in json.loads(Path("/Users/mirlab/DamAstra_wt_open/docs/teton_results.json").read_text())["runs"]}
    t_rec = t_runs["teton_r1_30mN_n0.03"]
    tv, tqp = 261.0, float(t_rec["canyon_peak_m3s"])
    ax.scatter([tv], [tqp], s=30, marker="^", facecolor="white", edgecolor="#111111", lw=0.95, zorder=8)
    tt = ax.text(tv * 0.78, tqp * 1.02, "Teton", fontsize=5.5, color="#111111", ha="right", va="center", path_effects=HALO_THIN, zorder=9)
    tt._labels_line = "any"

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.35, 16000.0)
    ax.set_ylim(50.0, 180000.0)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["1", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
    ax.set_yticks([100, 1000, 10000, 100000])
    ax.set_yticklabels([r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel(r"Released volume, $V$ ($\mathrm{Mm^3}$)", labelpad=2.0)
    ax.set_ylabel(r"Peak discharge, $Q_p$ ($\mathrm{m^3\,s^{-1}}$)", labelpad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", color=COL_BLUE, ls="-", lw=1.1, markersize=3.8, markerfacecolor=COL_BLUE, markeredgecolor="white", markeredgewidth=0.4, label="Fair-weather"),
        Line2D([0], [0], marker="s", color=COL_FINDING, ls="--", lw=1.1, markersize=3.6, markerfacecolor="white", markeredgecolor=COL_FINDING, markeredgewidth=0.85, label="Design flood"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor=COL_OFFICIAL, markeredgewidth=0.8, markersize=3.8, label="Official baseline"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor=COL_OFFICIAL, markeredgewidth=0.85, markersize=4.0, label="Historical"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncol=4, frameon=False,
              borderpad=0.0, columnspacing=0.65, handlelength=1.25, handletextpad=0.25, fontsize=5.0)


def draw_panel_d_ratios(ax, ratios):
    """Panel d: Fleet-wide ensemble / official ratio (IQR & 10th-90th bands)."""
    metrics = [
        ("qp", "Peak discharge"),
        ("area", "High-hazard area"),
        ("pop_member", "Exposed people"),
    ]
    ys = np.array([2.0, 1.0, 0.0])

    for i, y in enumerate(ys):
        if i % 2 == 1:
            ax.axhspan(y - 0.45, y + 0.45, color="#f8fafc", zorder=0)
    ax.axvline(1.0, color=COL_OFFICIAL, lw=0.85, ls="--", zorder=2)

    rng = np.random.default_rng(17)
    for (k, _), y in zip(metrics, ys):
        for scen, yoff, col, col_lt, ls_bar, mk_sym, is_open in (
            ("F", +0.16, COL_BLUE, "#93c5fd", "-", "o", False),
            ("D", -0.16, COL_FINDING, "#fb923c", "--", "s", True),
        ):
            vals = np.asarray(ratios[scen][k], float)
            vals = vals[np.isfinite(vals)]
            p10, p25, med, p75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])

            vis_vals = vals[(vals >= 0.45) & (vals <= 2.2)]
            sub = rng.choice(vis_vals, size=min(120, len(vis_vals)), replace=False) if len(vis_vals) > 120 else vis_vals
            ax.scatter(sub, y + yoff + rng.uniform(-0.06, 0.06, len(sub)), s=5.5,
                       facecolor=col, edgecolor="none", alpha=0.16, zorder=2.5)
            ax.plot([p10, p90], [y + yoff, y + yoff], color=col_lt, lw=1.25, ls=ls_bar, solid_capstyle="round", zorder=3.5)
            ax.plot([p25, p75], [y + yoff, y + yoff], color=col, lw=(2.2 if is_open else 2.8), ls=ls_bar, solid_capstyle="butt", zorder=4.0)
            mfc_m = "white" if is_open else col
            mec_m = col if is_open else "white"
            mlw_m = 0.95 if is_open else 0.50
            ax.scatter([med], [y + yoff], s=24, marker=mk_sym, facecolor=mfc_m, edgecolor=mec_m, lw=mlw_m, zorder=5)

            if k == "pop_member":
                vp = np.asarray(ratios[scen]["pop_plaus"], float)
                pp_med = float(np.median(vp))
                d_fc = "white" if is_open else col
                d_ec = col if is_open else "#0f172a"
                d_lw = 1.2 if is_open else 0.65
                ax.scatter([pp_med], [y + yoff], s=36, marker="D", facecolor=d_fc, edgecolor=d_ec, lw=d_lw, zorder=7)
                dy_lbl = +0.20 if scen == "F" else -0.22
                va_lbl = "bottom" if scen == "F" else "top"
                t_pp = ax.text(pp_med, y + yoff + dy_lbl, f"{pp_med:.2f}×", fontsize=5.1, fontweight="bold",
                               color="#1d4e89" if scen == "F" else "#9a3412", ha="center", va=va_lbl,
                               path_effects=HALO_THIN, zorder=8)
                t_pp._labels_line = "any"

    ax.set_xscale("log")
    ax.set_xlim(0.45, 2.2)
    ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    ax.set_xticklabels(["0.5", "0.75", "1.0", "1.25", "1.5", "2.0"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in metrics], fontsize=5.9)
    ax.set_ylim(-0.55, 2.50)
    ax.set_xlabel("Ratio to official baseline", labelpad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", color=COL_BLUE, ls="-", lw=2.4, ms=3.9, markerfacecolor=COL_BLUE, markeredgecolor="white", markeredgewidth=0.4, label="Fair-weather"),
        Line2D([0], [0], marker="s", color=COL_FINDING, ls="--", lw=1.8, ms=3.6, markerfacecolor="white", markeredgecolor=COL_FINDING, markeredgewidth=0.95, label="Design flood"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#cbd5e1", markeredgecolor="#334155", markeredgewidth=0.95, ms=3.9, label=r"Plausible union ($\geq 10\%$)"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.03, 1.015), ncol=3, frameon=False,
              borderpad=0.0, columnspacing=0.68, handlelength=1.15, handletextpad=0.50, fontsize=5.3)


def main():
    dam_rows = load_dam_table()
    ratios = compute_or_load_ratios()
    _, _, guj_union, _ = get_cached_geometries_and_full_topo(68.0, 74.85, 20.0, 24.95)

    fig = plt.figure(figsize=(183.0 / 25.4, 146.0 / 25.4), facecolor="white")

    # Balanced 2 x 2 grid (ax_c right edge aligns flush with ax_a right edge = 0.496)
    ax_a = fig.add_axes([0.048, 0.545, 0.448, 0.405])
    ax_b = fig.add_axes([0.556, 0.545, 0.422, 0.405])
    ax_c = fig.add_axes([0.072, 0.075, 0.424, 0.375])
    ax_d = fig.add_axes([0.605, 0.075, 0.373, 0.375])

    draw_panel_a_geophysical(ax_a, guj_union)
    draw_panel_b_gujarat(ax_b, dam_rows)
    draw_panel_c_scaling(ax_c)
    draw_panel_d_ratios(ax_d, ratios)

    fig.canvas.draw()
    pa, pb, pc, pd = ax_a.get_position(), ax_b.get_position(), ax_c.get_position(), ax_d.get_position()
    fig.text(0.010, pa.y1 + 0.008, "a", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.512, pb.y1 + 0.008, "b", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.010, pc.y1 + 0.022, "c", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.512, pd.y1 + 0.022, "d", fontsize=9.0, fontweight="bold", va="bottom", ha="left")

    pdf_path = OUT_DIR / "fig1_setting_the_stage.pdf"
    png_path = OUT_DIR / "fig1_setting_the_stage.png"
    art_png = ART_DIR / "fig1_setting_the_stage.png"

    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=300)
    fig.savefig(art_png, format="png", dpi=300)

    from PIL import Image
    Image.open(png_path).convert("L").save(ART_DIR / "fig1_setting_the_stage_grey.png")
    n_probs = nature_audit.audit(fig, "fig1_setting_the_stage", pdf_path=pdf_path)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (nature_audit issues={n_probs})")


if __name__ == "__main__":
    main()
