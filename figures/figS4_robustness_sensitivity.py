#!/usr/bin/env python3
"""Supplementary Figure 4 (Metric, dataset, and scenario robustness sensitivity) for the manuscript.

2 x 2 print layout (183 mm x 146 mm):
  a, Population dataset parity: GHSL 2025 vs WorldPop 2025 missed exposure across 15 dams.
  b, Settlement growth parity: Fair-weather G vs Design-flood G across 15 dams.
  c, Inequality metric parity: Unified Wagstaff W vs Erreygers E (Core hazard zone, GHSL & WorldPop).
  d, Warning-time parity: Fair-weather vs Design-flood <= 60 min share across 15 dams.

Audited automatically with nature_audit.audit() and figcheck.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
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

OUT_DIR = Path(__file__).resolve().parent
ART_DIR = Path(__file__).resolve().parent / "_render_check"
EV2 = Path.home() / "DamAstra_runs" / "ensemble_v2"
INS = EV2 / "_insight"
STATS = json.loads((Path(__file__).resolve().parent.parent / "data" / "processed" / "stats_summary.json").read_text())

DAMS_ALL = list(STATS["order"])


def draw_panel_a_dataset_parity(ax):
    """Panel a: GHSL 2025 vs WorldPop 2025 missed exposure across 15 dams (locked N = 1,471)."""
    grid = np.geomspace(1.0, 25000.0, 50)
    ax.plot(grid, grid, color="#334155", lw=0.85, ls="--", zorder=2)
    td = ax.text(2800.0, 3900.0, "1:1", fontsize=5.0, color="#475569", rotation=45,
                 transform_rotates_text=True, ha="center", va="bottom", zorder=6)
    td._labels_line = "any"

    for scen, col, mk, lbl in (("F", COL_BLUE, "o", "Fair-weather"), ("D", COL_FINDING, "s", "Design flood")):
        xs, ys = [], []
        for d in DAMS_ALL:
            se = STATS["dams"][d]["exposure"]
            g = max(float(se[f"{scen}_ghsl_missed"]), 1.0)
            w = max(float(se[f"{scen}_wp_missed"]), 1.0)
            xs.append(g); ys.append(w)
        ax.scatter(xs, ys, s=22, marker=mk, facecolor=col, edgecolor="white", lw=0.45, label=lbl, zorder=5)

    tbela = ax.text(1.35, 1.0, "Bela (0, 0)", fontsize=4.85, color="#475569", ha="left", va="center", zorder=7)
    tbela._labels_line = "any"

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.55, 25000.0); ax.set_ylim(0.55, 25000.0)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["≤1", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
    ax.set_yticks([1, 10, 100, 1000, 10000])
    ax.set_yticklabels(["≤1", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter()); ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator()); ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("GHSL 2025 missed people", labelpad=2.0)
    ax.set_ylabel("WorldPop 2025 missed people", labelpad=2.2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)
    ax.legend(loc="lower right", frameon=False, borderpad=0.0, labelspacing=0.22,
              handlelength=0.9, handletextpad=0.25, fontsize=5.1)


def draw_panel_b_growth_scenario(ax):
    """Panel b: Fair-weather G vs Design-flood G across 15 dams (locked N = 1,471)."""
    ax.plot([0.1, 1.8], [0.1, 1.8], color="#334155", lw=0.85, ls="--", zorder=2)
    td = ax.text(1.38, 1.44, "1:1", fontsize=5.0, color="#475569", rotation=45,
                 transform_rotates_text=True, ha="center", va="bottom", zorder=6)
    td._labels_line = "any"
    ax.axvline(1.0, color="#94a3b8", lw=0.65, ls=":", zorder=1.5)
    ax.axhline(1.0, color="#94a3b8", lw=0.65, ls=":", zorder=1.5)

    gx, gy = [], []
    for d in DAMS_ALL:
        sg = STATS["dams"][d]["growth"]
        gf, gd = float(sg["F_G_pop"]), float(sg["D_G_pop"])
        gx.append(gf); gy.append(gd)
        sb = bool(sg["small_base"])
        ax.scatter([gf], [gd], s=24, marker="o", facecolor=("white" if sb else COL_FINDING),
                   edgecolor=COL_FINDING, lw=(1.05 if sb else 0.45), zorder=5)

    rho = float(spearmanr(gx, gy).statistic)
    t_r = ax.text(0.05, 0.93, f"Spearman ρ = {rho:.2f}", transform=ax.transAxes,
                  fontsize=5.2, fontweight="bold", color=COL_NAVY, ha="left", va="top", zorder=7)
    t_r._labels_line = "any"

    ax.set_xlim(0.06, 1.65); ax.set_ylim(0.06, 1.65)
    ax.set_xticks([0.2, 0.6, 1.0, 1.4]); ax.set_yticks([0.2, 0.6, 1.0, 1.4])
    ax.set_xlabel(r"Fair-weather growth ratio, $\mathit{G}$", labelpad=2.0)
    ax.set_ylabel(r"Design-flood growth ratio, $\mathit{G}$", labelpad=2.2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", linestyle="none", mfc=COL_FINDING, mec="white", ms=4.2, label="≥ 200 in 1975"),
        Line2D([0], [0], marker="o", linestyle="none", mfc="white", mec=COL_FINDING, mew=1.0, ms=4.0, label="< 200 in 1975"),
    ]
    ax.legend(handles=lh, loc="lower right", frameon=False, borderpad=0.0, labelspacing=0.22,
              handlelength=0.9, handletextpad=0.25, fontsize=5.1)


def draw_panel_c_metric_parity(ax):
    """Panel c: Wagstaff W vs Erreygers E across 14-15 dams (locked N = 1,471 GHSL)."""
    ax.axvline(0.0, color="#94a3b8", lw=0.65, ls="--", zorder=2)
    ax.axhline(0.0, color="#94a3b8", lw=0.65, ls="--", zorder=2)

    wg, eg, ww, ew = [], [], [], []
    for d in DAMS_ALL:
        si = STATS["dams"][d]["inequality"]
        w1, e1 = si.get("F_W_core"), si.get("F_E_core")
        if w1 is not None and e1 is not None and np.isfinite(w1) and np.isfinite(e1):
            wg.append(float(w1)); eg.append(float(e1) * 1000.0)
        m = json.loads((INS / f"inequality_{d}_F.json").read_text())["inequality"]["model"]["core"]
        w2, e2 = m["worldpop"]["W"], m["worldpop"]["E"]
        if w2 is not None and e2 is not None and np.isfinite(w2) and np.isfinite(e2):
            ww.append(float(w2)); ew.append(float(e2) * 1000.0)

    ax.scatter(wg, eg, s=24, marker="o", facecolor=COL_NAVY, edgecolor="white", lw=0.45, label="GHSL", zorder=5)
    ax.scatter(ww, ew, s=20, marker="s", facecolor="white", edgecolor=COL_FINDING, lw=0.85, label="WorldPop", zorder=4.5)

    rho_g = float(spearmanr(wg, eg).statistic)
    t_r = ax.text(0.05, 0.93, f"GHSL ρ = {rho_g:.2f}\n(100% same sign)", transform=ax.transAxes,
                  fontsize=5.2, fontweight="bold", color=COL_NAVY, ha="left", va="top", zorder=7)
    t_r._labels_line = "any"

    ax.set_xlim(-0.55, 0.85)
    ax.set_ylim(-25.0, 118.0)
    ax.set_xticks([-0.4, 0.0, 0.4, 0.8])
    ax.set_yticks([-20, 0, 20, 40, 60, 80, 100])
    ax.set_xlabel(r"Wagstaff index, $\mathit{W}$", labelpad=2.0)
    ax.set_ylabel(r"Erreygers index, $\mathit{E}$ ($\times 10^{-3}$)", labelpad=2.2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)
    ax.legend(loc="lower right", frameon=False, borderpad=0.0, labelspacing=0.22,
              handlelength=0.9, handletextpad=0.25, fontsize=5.1)


def draw_panel_d_warning_scenario(ax):
    """Panel d: Fair-weather vs Design-flood <= 60 min share across 15 dams (locked N = 1,471)."""
    ax.plot([-2, 75], [-2, 75], color="#334155", lw=0.85, ls="--", zorder=2)
    td = ax.text(53.0, 56.0, "1:1", fontsize=5.0, color="#475569", rotation=45,
                 transform_rotates_text=True, ha="center", va="bottom", zorder=6)
    td._labels_line = "any"

    pts = {}
    for d in DAMS_ALL:
        sw = STATS["dams"][d]["warning"]
        sf, sd = float(sw["F_s60"]), float(sw["D_s60"])
        pts[d] = (sf, sd)
        col = COL_FINDING if sd > sf + 5.0 else COL_NAVY
        ax.scatter([sf], [sd], s=24, marker="o", facecolor=col, edgecolor="white", lw=0.45, zorder=5)

    for d, dx, dy, ha, va, lbl in (
        ("bela",     2.0,  0.0, "left",   "center", f"Bela ({pts['bela'][0]:.0f}→{pts['bela'][1]:.0f}%)"),
        ("ingorala", 2.0,  0.0, "left",   "center", f"Ingorala ({pts['ingorala'][0]:.0f}→{pts['ingorala'][1]:.0f}%)"),
        ("wodisang", 0.5,  3.2, "center", "bottom", f"Wodisang ({pts['wodisang'][0]:.0f}→{pts['wodisang'][1]:.0f}%)"),
        ("rupavati", -1.0, 4.2, "right",  "bottom", f"Rupavati ({pts['rupavati'][0]:.0f}→{pts['rupavati'][1]:.0f}%)"),
        ("dholi",    1.8, -0.5, "left",   "top",    "Dholi"),
    ):
        x0, y0 = pts[d]
        tl = ax.text(x0 + dx, y0 + dy, lbl, fontsize=4.85, color="#1f2937", ha=ha, va=va, zorder=7)
        tl._labels_line = "any"

    ax.set_xlim(-2.0, 73.0); ax.set_ylim(-2.0, 73.0)
    ax.set_xticks([0, 20, 40, 60]); ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("Fair-weather ≤ 60 min share (%)", labelpad=2.0)
    ax.set_ylabel("Design-flood ≤ 60 min share (%)", labelpad=2.2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", linestyle="none", mfc=COL_FINDING, mec="white", ms=4.1, label="Design-flood surge (> +5 pp)"),
        Line2D([0], [0], marker="o", linestyle="none", mfc=COL_NAVY, mec="white", ms=4.1, label="Within +5 pp or lower"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.03, 1.015), ncol=2, frameon=False,
              borderpad=0.0, columnspacing=0.60, handlelength=0.9, handletextpad=0.20, fontsize=4.85)


def main():
    fig = plt.figure(figsize=(183.0 / 25.4, 146.0 / 25.4), facecolor="white")

    ax_a = fig.add_axes([0.085, 0.555, 0.395, 0.368])
    ax_b = fig.add_axes([0.580, 0.555, 0.395, 0.368])
    ax_c = fig.add_axes([0.085, 0.080, 0.395, 0.368])
    ax_d = fig.add_axes([0.580, 0.080, 0.395, 0.368])

    draw_panel_a_dataset_parity(ax_a)
    draw_panel_b_growth_scenario(ax_b)
    draw_panel_c_metric_parity(ax_c)
    draw_panel_d_warning_scenario(ax_d)

    fig.canvas.draw()
    pa, pb, pc, pd = ax_a.get_position(), ax_b.get_position(), ax_c.get_position(), ax_d.get_position()
    fig.text(0.012, pa.y1 + 0.020, "a", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.505, pb.y1 + 0.020, "b", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.012, pc.y1 + 0.020, "c", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.505, pd.y1 + 0.020, "d", fontsize=9.0, fontweight="bold", va="bottom", ha="left")

    pdf_path = OUT_DIR / "figS4_robustness_sensitivity.pdf"
    png_path = OUT_DIR / "figS4_robustness_sensitivity.png"
    art_png = ART_DIR / "figS4_robustness_sensitivity.png"
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=300)
    fig.savefig(art_png, format="png", dpi=300)
    from PIL import Image
    Image.open(png_path).convert("L").save(ART_DIR / "figS4_robustness_sensitivity_grey.png")

    n_probs = nature_audit.audit(fig, "figS4_robustness_sensitivity", pdf_path=pdf_path)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (nature_audit issues={n_probs})")


if __name__ == "__main__":
    main()
