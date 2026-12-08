#!/usr/bin/env python3
"""Supplementary Figure 2 (Historical disaster validation diagnostics) for Nature Water.

2 x 2 print layout (183 mm x 148 mm):
  a, Derna (2023) inflow-scenario sensitivity across 16 breach runs per inflow family.
  b, Teton (1976) flood-wave arrival times across 25 km downstream vs historical timeline.
  c, Teton (1976) per-plate Critical Success Index across 6 USGS plates and 7 model runs.
  d, Sardoba (2020) soil-infiltration sensitivity across Sentinel-1 validation metrics.

Audited automatically with nature_audit.audit() and figcheck.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, "/Users/mirlab/research/antigravity_research/.agents/skills/nature-figures/scripts")
import nature_audit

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

COL_NAVY = "#1b2a4a"
COL_BLUE = "#2171b5"
COL_FINDING = "#D55E00"
COL_TEAL = "#2a9d8f"

OUT_DIR = Path("/Users/mirlab/research/antigravity_research/figures")
ART_DIR = Path("/Users/mirlab/.gemini/antigravity/brain/05a19a26-7f2a-433e-b563-c30de9a8ea03")
GS = Path.home() / "DamAstra_data" / "global_south"
TETON_JSON = Path("/Users/mirlab/DamAstra_wt_open/docs/teton_results.json")


def hhmm_to_min_since_1045(s):
    hh, mm = [int(x) for x in s.split(":")]
    return (hh - 10) * 60 + (mm - 45)


def draw_panel_a_derna(ax):
    """Panel a: Derna 2023 inflow family comparison (Armon, Midway, Nemnem; n=16 each)."""
    em = json.loads((GS / "derna" / "validation_EMSR696.json").read_text())
    hwm = json.loads((GS / "derna" / "validation_HWM_Nemnem2025.json").read_text())

    fams = [
        ("armon",  "Armon inflow",  COL_TEAL,    "s", +0.20),
        ("midway", "Midway cascade", COL_BLUE,   "o",  0.00),
        ("nemnem", "Nemnem inflow", COL_FINDING, "D", -0.20),
    ]
    metrics = [
        (2.0, "Flood-mark NSE"),
        (1.0, "Extent CSI"),
        (0.0, "Destroyed\nbuildings wet"),
    ]
    for i, (y, _) in enumerate(metrics):
        if i % 2 == 1:
            ax.axhspan(y - 0.45, y + 0.45, color="#f8fafc", zorder=0)

    for fam, _, col, mk, yoff in fams:
        ks = sorted([k for k in em if k.startswith(fam)])
        vals_by_m = {
            2.0: np.array([hwm[k]["exact_cell"]["nse"] for k in ks], float),
            1.0: np.array([em[k]["depth_0.05"]["CSI"] for k in ks], float),
            0.0: np.array([em[k]["destroyed"]["share_wet"] for k in ks], float),
        }
        for ym, arr in vals_by_m.items():
            p10, p25, med, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
            ax.plot([p10, p90], [ym + yoff, ym + yoff], color=col, alpha=0.35, lw=1.2, solid_capstyle="round", zorder=3)
            ax.plot([p25, p75], [ym + yoff, ym + yoff], color=col, alpha=0.85, lw=2.5, solid_capstyle="butt", zorder=4)
            ax.scatter([med], [ym + yoff], s=20, marker=mk, facecolor=col, edgecolor="white", lw=0.45, zorder=5)

    ax.axvline(0.57, ymin=0.68, ymax=0.98, color="#475569", lw=0.85, ls="--", zorder=2)
    t_ref = ax.text(0.56, 2.38, "Benchmark 0.57", fontsize=4.9, color="#475569", ha="right", va="bottom", zorder=7)
    t_ref._labels_line = "any"

    ax.set_yticks([y for y, _ in metrics])
    ax.set_yticklabels([lb for _, lb in metrics], fontsize=5.6)
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(-0.52, 2.58)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_xlabel("Validation score across 16 breach members", labelpad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", lw=0.42, zorder=0)

    lh = [Line2D([0], [0], marker=mk, linestyle="none", ms=4.5, markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.4, label=lb)
          for _, lb, col, mk, _ in fams]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncol=3, frameon=False,
              columnspacing=0.90, handlelength=0.85, handletextpad=0.25, fontsize=5.0)


def draw_panel_b_teton_arrivals(ax, tr):
    """Panel b: Teton 1976 flood-wave arrival times vs distance (0-25 km)."""
    stations = [
        ("Teton Canyon (4 km)",       4.0,  "Canyon\n4 km"),
        ("Teton Canyon Mouth (8 km)", 8.0,  "Mouth\n8 km"),
        ("Wilford (13.5 km)",         13.5, "Wilford\n13.5 km"),
        ("Sugar City (19.8 km)",      19.8, "Sugar City\n19.8 km"),
        ("Rexburg (24.6 km)",         24.6, "Rexburg\n24.6 km"),
    ]
    dists = np.array([s[1] for s in stations])
    obs_wave_h, obs_peak_h = [], []
    mod_wave_runs, mod_peak_runs = [], []

    for r in tr["runs"]:
        mw, mp = [], []
        for skey, _, _ in stations:
            a = r["arrival"][skey]
            mw.append(hhmm_to_min_since_1045(a["wave"]) / 60.0)
            mp.append(hhmm_to_min_since_1045(a["peak"]) / 60.0)
        mod_wave_runs.append(mw)
        mod_peak_runs.append(mp)

    r0 = tr["runs"][0]
    for skey, _, _ in stations:
        a = r0["arrival"][skey]
        ow = hhmm_to_min_since_1045(a["wave"]) - int(a["d_wave_min"])
        op = hhmm_to_min_since_1045(a["peak"]) - int(a["d_peak_min"])
        obs_wave_h.append(ow / 60.0)
        obs_peak_h.append(op / 60.0)

    mw_mat = np.array(mod_wave_runs)
    mp_mat = np.array(mod_peak_runs)
    ax.fill_between(dists, np.min(mw_mat, axis=0), np.max(mw_mat, axis=0), color=COL_BLUE, alpha=0.18, edgecolor="none", zorder=2)
    ax.fill_between(dists, np.min(mp_mat, axis=0), np.max(mp_mat, axis=0), color=COL_FINDING, alpha=0.16, edgecolor="none", zorder=2)

    ax.plot(dists, np.median(mw_mat, axis=0), color=COL_BLUE, lw=1.55, ls="-", label="Model wave front", zorder=4)
    ax.plot(dists, obs_wave_h, color=COL_NAVY, lw=0.0, marker="o", ms=5.8, mfc="none", mec=COL_NAVY, mew=1.15, label="Observed wave front", zorder=6)
    ax.plot(dists, np.median(mp_mat, axis=0), color=COL_FINDING, lw=1.45, ls="--", label="Model peak stage", zorder=3.5)
    ax.plot(dists, obs_peak_h, color=COL_FINDING, lw=0.0, marker="s", ms=3.2, mfc="white", mec=COL_FINDING, mew=0.95, label="Observed peak stage", zorder=5)

    ax.set_xlim(2.5, 26.5)
    ax.set_xticks(dists)
    ax.set_xticklabels([s[2] for s in stations], fontsize=5.3)
    ax.set_ylim(0.5, 4.5)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_xlabel("Downstream distance from Teton Dam", labelpad=2.0)
    ax.set_ylabel("Hours after breach start", labelpad=2.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)
    ax.legend(loc="upper left", frameon=False, borderpad=0.0, labelspacing=0.20, handlelength=1.25, fontsize=5.0)


def draw_panel_c_teton_plates(ax, tr):
    """Panel c: Teton 1976 USGS plate-by-plate CSI across all 7 sensitivity runs."""
    plates = ["565", "566", "567", "568", "569", "570"]
    run_labels = [
        r"30 m, $\mathit{n}$ = 0.030", r"30 m, $\mathit{n}$ = 0.035", r"30 m, $\mathit{n}$ = 0.040",
        r"60 m, $\mathit{n}$ = 0.035",
        r"90 m, $\mathit{n}$ = 0.030", r"90 m, $\mathit{n}$ = 0.035", r"90 m, $\mathit{n}$ = 0.040",
    ]
    mat = np.zeros((len(tr["runs"]), len(plates)), float)
    for i, r in enumerate(tr["runs"]):
        for j, pl in enumerate(plates):
            s = r["sheets"][pl]
            denom = s["hit"] + s["miss"] + s["fa"]
            mat[i, j] = s["hit"] / denom if denom > 0 else np.nan

    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.45, vmax=0.95, interpolation="nearest", rasterized=True)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.0,
                         color=("white" if v >= 0.72 else "#111827"), zorder=5)
            tc._labels_line = "any"

    ax.set_xticks(np.arange(len(plates)))
    ax.set_xticklabels([f"{p}" for p in plates], fontsize=5.5)
    ax.set_yticks(np.arange(len(run_labels)))
    ax.set_yticklabels(run_labels, fontsize=5.15)
    ax.set_xticks(np.arange(-0.5, len(plates), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(run_labels), 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.65, zorder=3)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("USGS flood-inundation sheet", labelpad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    pos = ax.get_position()
    cax = ax.figure.add_axes([pos.x0, pos.y1 + 0.010, pos.width, 0.012])
    cb = plt.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5.0, length=1.6, pad=1.0)
    cb.set_ticks([0.5, 0.7, 0.9])
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("Extent CSI", fontsize=5.3, labelpad=1.8)


def draw_panel_d_sardoba(ax):
    """Panel d: Sardoba 2020 soil-infiltration sensitivity vs Sentinel-1 metrics."""
    s1 = json.loads((GS / "sardoba" / "validation_S1_20200505.json").read_text())
    order_k = ["sardoba_o", "sardoba_measured", "sardoba_fab_inf_lo", "sardoba_fab_inf_mid", "sardoba_fab_inf_hi"]
    infs = [s1[k]["infiltrated_Mm3"] for k in order_k]
    body_hit = [s1[k]["post_hoc_A15"]["flood_body_patches_ge_1km2"]["hit_rate"] for k in order_k]
    all_hit = [s1[k]["hit_rate"] for k in order_k]
    all_csi = [s1[k]["CSI"] for k in order_k]

    ax.axvline(52.7, color=COL_NAVY, lw=0.80, ls="--", zorder=2)
    tm = ax.text(56.0, 0.14, "SoilGrids\n(52.7 Mm³)", fontsize=5.0, color=COL_NAVY, ha="left", va="bottom", zorder=7)
    tm._labels_line = "any"

    ax.plot(infs, body_hit, color=COL_FINDING, lw=1.55, marker="o", ms=3.5, mfc=COL_FINDING, mec="white", mew=0.45, label="Flood-body hit", zorder=5)
    ax.plot(infs, all_hit, color=COL_BLUE, lw=1.45, ls="--", marker="s", ms=3.2, mfc=COL_BLUE, mec="white", mew=0.45, label="All-Sentinel-1 hit", zorder=4.5)
    ax.plot(infs, all_csi, color=COL_TEAL, lw=1.45, ls="-.", marker="D", ms=3.1, mfc=COL_TEAL, mec="white", mew=0.45, label="All-Sentinel-1 CSI", zorder=4)

    ax.set_xlim(-12.0, 235.0)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_ylim(0.10, 1.04)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Infiltrated volume over 96 h (Mm³)", labelpad=2.0)
    ax.set_ylabel("Validation metric (0–1)", labelpad=2.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.015), ncol=3, frameon=False,
              borderpad=0.0, columnspacing=0.45, handlelength=1.55, handletextpad=0.25, fontsize=4.75)


def main():
    tr = json.loads(TETON_JSON.read_text())
    fig = plt.figure(figsize=(183.0 / 25.4, 148.0 / 25.4), facecolor="white")

    ax_a = fig.add_axes([0.112, 0.555, 0.368, 0.370])
    ax_b = fig.add_axes([0.578, 0.555, 0.398, 0.370])
    ax_c = fig.add_axes([0.112, 0.082, 0.368, 0.340])
    ax_d = fig.add_axes([0.578, 0.082, 0.398, 0.340])

    draw_panel_a_derna(ax_a)
    draw_panel_b_teton_arrivals(ax_b, tr)
    draw_panel_c_teton_plates(ax_c, tr)
    draw_panel_d_sardoba(ax_d)

    fig.canvas.draw()
    pa, pb, pc, pd = ax_a.get_position(), ax_b.get_position(), ax_c.get_position(), ax_d.get_position()
    fig.text(0.012, pa.y1 + 0.022, "a", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.505, pb.y1 + 0.022, "b", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.012, pc.y1 + 0.048, "c", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.505, pd.y1 + 0.048, "d", fontsize=9.0, fontweight="bold", va="bottom", ha="left")

    pdf_path = OUT_DIR / "figS2_validation_diagnostics.pdf"
    png_path = OUT_DIR / "figS2_validation_diagnostics.png"
    art_png = ART_DIR / "figS2_validation_diagnostics.png"
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=300)
    fig.savefig(art_png, format="png", dpi=300)
    from PIL import Image
    Image.open(png_path).convert("L").save(ART_DIR / "figS2_validation_diagnostics_grey.png")

    n_probs = nature_audit.audit(fig, "figS2_validation_diagnostics", pdf_path=pdf_path, max_non_tick_words=220)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (nature_audit issues={n_probs})")


if __name__ == "__main__":
    main()
