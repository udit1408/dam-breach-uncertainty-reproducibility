#!/usr/bin/env python3
"""Extended Data / SI Figure S1: Spatial & statistical parity with accepted HEC-RAS 2D models.

- Panels a-d (4 dams x 4 columns): Model max depth, delta depth (Model - HEC-RAS),
  Model max velocity, and delta velocity (Model - HEC-RAS) over DEM hillshade.
- Panel e (full width): 15-dam similarity statistics (Same CWC class, Extent CSI, H3+ agree, MAE).
- Pure editorial styling, zero model brand names in visible text, rasterized dense layers (< 1.8 MB PDF).
"""
import ast
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.lines import Line2D
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solver" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import insight_common as ic
from case import Case, RUNS as CASE_RUNS
from hazard import cwc_class, hec_face_velocity
import nature_audit
import _qgis_basemap as qb

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 6.4,
    "axes.labelsize": 6.4,
    "axes.titlesize": 6.6,
    "xtick.labelsize": 5.6,
    "ytick.labelsize": 5.6,
    "legend.fontsize": 5.4,
    "axes.linewidth": 0.48,
    "xtick.major.width": 0.48,
    "ytick.major.width": 0.48,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "mathtext.default": "regular",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

COL_OFFICIAL = "#111111"
COL_FINDING = "#D55E00"
COL_DAM = "#1b2a4a"
COL_BLUE = "#2171b5"
HALO = [pe.withStroke(linewidth=1.5, foreground="white", alpha=0.95)]

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
ART_DIR = Path(__file__).resolve().parent / "_render_check"
EV2 = Path.home() / "DamAstra_runs" / "ensemble_v2"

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
CASE_TO_KEY = {
    "bela": "bela", "sh chimanabai": "chimanabai", "dholi": "dholi", "dijio": "dijio",
    "goma": "goma", "ingorala": "ingorala", "kantala": "kantala", "munjiyasar": "munjiyasar",
    "panelia": "panelia", "ravana": "ravana", "rupavati": "rupavati",
    "thorali mi tank": "thorali", "und iii": "und_iii", "wanakbori": "wanakbori", "wodisang": "wodisang",
}
SI_DAMS = [
    ("dholi", "Dholi"),
    ("goma", "Goma"),
    ("chimanabai", "SH Chimanabai"),
    ("munjiyasar", "Munjiyasar"),
]


def warm_topo_rgb(z, dx, dy, zfac=2.2, z_hi=220.0):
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
    shade = 0.83 + 0.18 * hs
    return np.stack([np.clip(r_b * shade, 0, 1), np.clip(g_b * shade, 0, 1), np.clip(b_b * shade, 0, 1)], axis=-1).astype(np.float32)


def canonical_dam_order():
    rows = []
    for d in DAMS_ALL:
        rf = {int(r["run"]): r for r in csv.DictReader(open(EV2 / f"{d}_F.csv"))}
        ens_f = [r for i, r in rf.items() if i >= 0 and r["status"] == "ok"]
        v_f = float(np.median([float(r["V_Mm3"]) for r in ens_f]))
        rows.append((v_f, d))
    rows.sort()
    return [d for _, d in rows]


def load_parity_15():
    p_json = Path(__file__).resolve().parent.parent / "data" / "processed" / "parity_results.json"
    if p_json.exists():
        rows = json.loads(p_json.read_text()).get("rows", [])
        out = {}
        for rec in rows:
            if not str(rec.get("scenario", "")).startswith("S05"):
                continue
            k = CASE_TO_KEY.get(str(rec.get("case", "")).lower())
            if k:
                out[k] = rec
        if len(out) == 15:
            return out
    out = {}
    for fn in ("gate1_parity.log", "gate1_newdams.log", "gate1_a34.log"):
        p = CASE_RUNS / fn
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = ast.literal_eval(line)
            except Exception:
                continue
            k = CASE_TO_KEY.get(str(rec.get("case", "")).lower())
            if k:
                out[k] = rec
    return out


def compute_or_load_si_grids():
    cache_file = CACHE_DIR / "figS1_hecras_grids_v9.npz"
    if cache_file.exists():
        raw = np.load(cache_file, allow_pickle=True)
        return {d: raw[d].item() for d, _ in SI_DAMS}

    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay

    print("Building Figure S1 HEC-RAS 2D depth/velocity spatial grids (v9 smooth)...", flush=True)
    out = {}
    aspect_target = 1.25  # width / height per map cell
    for d, _ in SI_DAMS:
        c = Case(d)
        E = np.load(CASE_RUNS / (c.key + ".npz"))
        n = min(c.ncell, len(E["wmax"]))
        ok = c.ok[:n]
        xy = c.xy[:n]
        dh = np.where(ok, c.hmax[:n] - c.zmin[:n], 0.0)
        do = np.where(ok, E["wmax"][:n] - E["zmin"][:n], 0.0)
        vh = hec_face_velocity(c)[:n]
        vo = E["vcell"][:n]
        H = cwc_class(dh, vh)
        O = cwc_class(do, vo)
        wh, wo = ok & (H > 0), ok & (O > 0)
        both, any_ = wh & wo, wh | wo
        cell = float(np.sqrt(np.median(c.geom["Cells Surface Area"][:n][ok])))

        x0, y0 = xy[any_].min(axis=0)
        x1, y1 = xy[any_].max(axis=0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        wx, wy = (x1 - x0) * 1.18, (y1 - y0) * 1.18
        if wx / max(wy, 1.0) > aspect_target:
            wy = wx / aspect_target
        else:
            wx = wy * aspect_target
        gx0, gx1 = cx - 0.5 * wx, cx + 0.5 * wx
        gy0, gy1 = cy - 0.5 * wy, cy + 0.5 * wy

        res = max(10.0, min(55.0, wx / 600.0))
        Wd = int(np.ceil(wx / res))
        Hd = int(np.ceil(wy / res))
        hs_rgb = qb.get_imagery_hillshade_basemap(
            (gx0, gy0, gx1, gy1), str(ic.model_crs(d, "D")), target_px=480, hillshade_strength=0.42, saturation=0.42, lift=0.34
        )

        px = gx0 + (np.arange(Wd) + 0.5) * res
        py = gy1 - (np.arange(Hd) + 0.5) * res
        XX, YY = np.meshgrid(px, py)
        pts_q = np.column_stack([XX.ravel(), YY.ravel()])
        ok_idx = np.flatnonzero(ok)
        dist, k = cKDTree(xy[ok_idx]).query(pts_q)
        in_m = (dist <= 1.35 * cell).reshape(Hd, Wd)
        ig = ok_idx[k].reshape(Hd, Wd)

        tri = Delaunay(xy[ok_idx])
        do_lin = LinearNDInterpolator(tri, do[ok_idx])(pts_q).reshape(Hd, Wd)
        vo_lin = LinearNDInterpolator(tri, vo[ok_idx])(pts_q).reshape(Hd, Wd)
        dd_lin = LinearNDInterpolator(tri, (do - dh)[ok_idx])(pts_q).reshape(Hd, Wd)
        dv_lin = LinearNDInterpolator(tri, (vo - vh)[ok_idx])(pts_q).reshape(Hd, Wd)

        do_g = np.where(np.isfinite(do_lin), do_lin, do[ig])
        vo_g = np.where(np.isfinite(vo_lin), vo_lin, vo[ig])
        dd_g = np.where(np.isfinite(dd_lin), dd_lin, (do - dh)[ig])
        dv_g = np.where(np.isfinite(dv_lin), dv_lin, (vo - vh)[ig])

        c0x, c0y = float(c.c0[0]), float(c.c0[1])
        ext_km = [(gx0 - c0x) / 1e3, (gx1 - c0x) / 1e3, (gy0 - c0y) / 1e3, (gy1 - c0y) / 1e3]
        span_km = (gx1 - gx0) / 1e3
        sb_km = 10.0 if span_km > 50.0 else (5.0 if span_km > 18.0 else 2.0)

        out[d] = {
            "hs_rgb": hs_rgb.astype(np.uint8),
            "ext_km": np.array(ext_km, np.float32),
            "sb_km": float(sb_km),
            "do": np.where(in_m & wo[ig], do_g, np.nan).astype(np.float32),
            "dd": np.where(in_m & both[ig], dd_g, np.nan).astype(np.float32),
            "vo": np.where(in_m & wo[ig], vo_g, np.nan).astype(np.float32),
            "dv": np.where(in_m & both[ig], dv_g, np.nan).astype(np.float32),
        }
    np.savez_compressed(cache_file, **out)
    return out


def draw_scalebar(ax, x0, y0, length_units, label, dy_text):
    ax.plot([x0, x0 + length_units], [y0, y0], color="#111111", lw=1.0, solid_capstyle="butt", path_effects=HALO, zorder=12)
    th = dy_text * 0.34
    ax.plot([x0, x0], [y0 - th, y0 + th], color="#111111", lw=0.65, path_effects=HALO, zorder=12)
    ax.plot([x0 + length_units, x0 + length_units], [y0 - th, y0 + th], color="#111111", lw=0.65, path_effects=HALO, zorder=12)
    t = ax.text(x0 + 0.5 * length_units, y0 + dy_text * 0.85, label, ha="center", va="bottom",
                fontsize=5.0, color="#111111", path_effects=HALO, zorder=13)
    t._labels_line = "any"


def draw_panel_e_parity(ax_l, ax_r, order, parity):
    n = len(order)
    ys = np.arange(n)[::-1] + 1.4

    csis = np.array([parity[d]["csi"] for d in order], float)
    h3s = np.array([parity[d]["h3_agree"] / 100.0 for d in order], float)
    sames = np.array([parity[d]["same_class"] / 100.0 for d in order], float)
    maes = np.array([parity[d]["mae_m"] for d in order], float)

    for i, y in enumerate(ys):
        if i % 2 == 1:
            ax_l.axhspan(y - 0.5, y + 0.5, color="#f8fafc", zorder=0)
            ax_r.axhspan(y - 0.5, y + 0.5, color="#f8fafc", zorder=0)
    ax_l.axhline(0.7, color="#cbd5e1", lw=0.6, zorder=1)
    ax_r.axhline(0.7, color="#cbd5e1", lw=0.6, zorder=1)

    ax_l.scatter(sames, ys + 0.17, s=14, facecolor="white", edgecolor="#64748b", lw=0.7, zorder=3)
    ax_l.scatter(csis, ys, s=16, facecolor=COL_DAM, edgecolor="white", lw=0.45, zorder=4)
    ax_l.scatter(h3s, ys - 0.17, s=15, marker="D", facecolor=COL_FINDING, edgecolor="white", lw=0.45, zorder=5)

    for val, yoff, col, mk, fc in [
        (np.median(sames), +0.17, "#64748b", "o", "white"),
        (np.median(csis),   0.00, COL_DAM, "o", COL_DAM),
        (np.median(h3s),   -0.17, COL_FINDING, "D", COL_FINDING),
    ]:
        ax_l.scatter([val], [yoff], s=22, marker=mk, facecolor=fc, edgecolor=col if fc == "white" else "white", lw=0.7, zorder=6)

    ax_l.set_yticks(list(ys) + [0.0])
    ax_l.set_yticklabels([f"{i + 1} {SHORT_LABEL[d]}" for i, d in enumerate(order)] + ["Median (15)"], fontsize=5.5)
    ax_l.set_xlim(0.80, 1.015)
    ax_l.set_ylim(-0.7, ys[0] + 0.7)
    ax_l.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax_l.set_xlabel("Agreement with HEC-RAS 2D", labelpad=1.8)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.grid(axis="x", color="#e2e8f0", lw=0.45, zorder=0)
    lh_e = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#64748b", markeredgewidth=0.75, ms=3.8, label="Exact CWC class"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=COL_DAM, markeredgecolor="white", markeredgewidth=0.4, ms=4.0, label="Extent CSI"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor=COL_FINDING, markeredgecolor="white", markeredgewidth=0.4, ms=3.8, label="High-hazard agree"),
    ]
    ax_l.legend(handles=lh_e, loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False,
                columnspacing=0.80, handlelength=0.9, handletextpad=0.22, fontsize=5.2)

    mae_cap = 0.114
    for y, mae in zip(ys, maes):
        if mae <= mae_cap:
            ax_r.hlines(y, 0.0, mae, color="#64748b", lw=0.95, zorder=2)
            ax_r.scatter([mae], [y], s=15, facecolor=COL_BLUE, edgecolor="white", lw=0.45, zorder=4)
        else:
            ax_r.hlines(y, 0.0, mae_cap, color="#64748b", lw=0.95, zorder=2)
            ax_r.scatter([mae_cap], [y], s=18, marker=">", facecolor=COL_BLUE, edgecolor="white", lw=0.45, zorder=4)
            tw = ax_r.text(mae_cap - 0.004, y + 0.16, f"{mae:.2f} m", fontsize=4.8, fontweight="bold",
                           color=COL_BLUE, ha="right", va="bottom", zorder=6)
            tw._labels_line = "any"
    med_mae = float(np.median(maes))
    ax_r.hlines([0.0], 0.0, [med_mae], color=COL_DAM, lw=1.35, zorder=3)
    ax_r.scatter([med_mae], [0.0], s=26, marker="D", facecolor=COL_DAM, edgecolor="white", lw=0.5, zorder=5)
    tmed = ax_r.text(med_mae + 0.005, 0.0, f"{med_mae:.3f} m", fontsize=4.9, fontweight="bold",
                     color=COL_DAM, ha="left", va="center", zorder=6)
    tmed._labels_line = "any"
    ax_r.set_yticks(list(ys) + [0.0])
    ax_r.set_yticklabels([])
    ax_r.set_xlim(0.0, 0.12)
    ax_r.set_ylim(-0.7, ys[0] + 0.7)
    ax_r.set_xticks([0.0, 0.04, 0.08, 0.12])
    ax_r.set_xlabel("Peak water-level MAE (m)", labelpad=1.8)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.grid(axis="x", color="#e2e8f0", lw=0.45, zorder=0)


def main():
    grids = compute_or_load_si_grids()
    order = canonical_dam_order()
    parity = load_parity_15()

    fig = plt.figure(figsize=(183.0 / 25.4, 218.0 / 25.4), facecolor="white")

    # Top 4x4 grid (a-d rows, 4 columns) matched to aspect_target = 1.25
    left0 = 0.072
    col_w = 0.212
    col_g = 0.022
    row_h = 0.140
    row_g = 0.012
    top0 = 0.908

    col_specs = [
        ("do", "Subgrid depth (m)", mcolors.LinearSegmentedColormap.from_list("dep", ["#deebf7", "#6baed6", "#08519c", "#08306b"]), mcolors.Normalize(0.0, 6.0), [0, 2, 4, 6]),
        ("dd", "ΔDepth (solver − HEC-RAS, m)", "RdBu_r", mcolors.Normalize(-0.5, 0.5), [-0.5, 0.0, 0.5]),
        ("vo", r"Subgrid speed ($\mathrm{m\,s^{-1}}$)", mcolors.LinearSegmentedColormap.from_list("spd", ["#fef0d9", "#fdcc8a", "#fc8d59", "#b30000"]), mcolors.Normalize(0.0, 3.0), [0, 1, 2, 3]),
        ("dv", r"ΔSpeed (solver − HEC-RAS, $\mathrm{m\,s^{-1}}$)", "RdBu_r", mcolors.Normalize(-0.5, 0.5), [-0.5, 0.0, 0.5]),
    ]

    row_letters = ["a", "b", "c", "d"]
    axes_grid = []
    for r_i, (d, dlabel) in enumerate(SI_DAMS):
        g = grids[d]
        ext = g["ext_km"]
        hs = g["hs_rgb"]
        sb_km = g["sb_km"]
        y_bot = top0 - (r_i + 1) * row_h - r_i * row_g
        row_axes = []
        for c_i, (key, _, cmap, norm, _) in enumerate(col_specs):
            x_left = left0 + c_i * (col_w + col_g)
            ax = fig.add_axes([x_left, y_bot, col_w, row_h])
            ax.imshow(hs, extent=ext, origin="upper", interpolation="bilinear", zorder=1, rasterized=True)
            ax.imshow(g[key], extent=ext, origin="upper", cmap=cmap, norm=norm, alpha=0.88, interpolation="bilinear", zorder=2, rasterized=True)
            ax.scatter([0.0], [0.0], s=18, marker="^", facecolor=COL_DAM, edgecolor="white", lw=0.45, zorder=5)
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.45)
                sp.set_color("#64748b")
            if c_i == 0:
                ax.set_ylabel(dlabel, fontsize=6.4, fontweight="bold", labelpad=3.5)
                dx_span = ext[1] - ext[0]
                dy_span = ext[3] - ext[2]
                sb_x0 = (ext[1] - 0.08 * dx_span - sb_km) if d in ("goma", "munjiyasar") else (ext[0] + 0.08 * dx_span)
                draw_scalebar(ax, sb_x0, ext[2] + 0.09 * dy_span, sb_km, f"{int(sb_km)} km", dy_text=0.045 * dy_span)
            row_axes.append(ax)
        axes_grid.append(row_axes)

    fig.canvas.draw()
    # Top colourbars spanning each column + inline dam axis key
    tk_dam = fig.text(0.012, 0.946, "▲ Dam axis", fontsize=5.1, fontweight="bold", color=COL_DAM, ha="left", va="bottom")
    tk_dam._labels_line = "any"
    for c_i, (_, title, cmap, norm, ticks) in enumerate(col_specs):
        p_top = axes_grid[0][c_i].get_position()
        cax = fig.add_axes([p_top.x0 + 0.012, p_top.y1 + 0.022, p_top.width - 0.024, 0.010])
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend=("max" if c_i in (0, 2) else "both"))
        cb.set_ticks(ticks)
        cb.ax.xaxis.set_ticks_position("bottom")
        cb.ax.tick_params(labelsize=5.1, length=1.8, width=0.4, pad=1.1)
        cb.outline.set_linewidth(0.4)
        t = fig.text(p_top.x0 + 0.5 * p_top.width, p_top.y1 + 0.040, title,
                     fontsize=5.45, fontweight="bold", ha="center", va="bottom", color="#111111")
        t._labels_line = "any"

    for r_i, let in enumerate(row_letters):
        pr = axes_grid[r_i][0].get_position()
        fig.text(0.012, pr.y1 + 0.002, let, fontsize=8.8, fontweight="bold", va="top", ha="left")

    # Bottom Panel e: 15-dam similarity statistics
    ax_el = fig.add_axes([0.145, 0.046, 0.525, 0.222])
    ax_er = fig.add_axes([0.700, 0.046, 0.270, 0.222])
    draw_panel_e_parity(ax_el, ax_er, order, parity)

    fig.canvas.draw()
    pe_pos = ax_el.get_position()
    fig.text(0.012, pe_pos.y1 + 0.026, "e", fontsize=8.8, fontweight="bold", va="top", ha="left")

    pdf_path = OUT_DIR / "figS1_hecras_parity.pdf"
    png_path = OUT_DIR / "figS1_hecras_parity.png"
    art_png = ART_DIR / "figS1_hecras_parity.png"
    fig.savefig(pdf_path, format="pdf", dpi=165)
    fig.savefig(png_path, format="png", dpi=300)
    fig.savefig(art_png, format="png", dpi=300)
    from PIL import Image
    Image.open(png_path).convert("L").save(ART_DIR / "figS1_hecras_parity_grey.png")
    n_probs = nature_audit.audit(fig, "figS1_hecras_parity", pdf_path=pdf_path)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (nature_audit issues={n_probs})")


if __name__ == "__main__":
    main()
