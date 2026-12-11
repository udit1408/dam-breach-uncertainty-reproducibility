#!/usr/bin/env python3
"""Supplementary Figure 3 (Full 15-dam forest breakdown across E, C, I, W) for the manuscript.

2 x 2 print layout (183 mm x 205 mm) showing all 15 dams in canonical released-volume order
(#1 Bela -> #15 Wanakbori + Pooled 15 summary row):
  a, Exposure ratio relative to official map (per-run median, 10-90%, plausible diamond).
  b, Counterfactual settlement growth ratio G (1975-2025, outer 90% CI + inner per-run range).
  c, Deprivation concentration index (Wagstaff W, Core hazard & Arrival <= 60 min).
  d, Fast-arrival share reached within 60 and 30 min (median, IQR, 10-90% range).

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nature_audit

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 6.6,
    "axes.labelsize": 6.6,
    "axes.titlesize": 7.0,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 5.6,
    "legend.fontsize": 5.0,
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

COL_NAVY = "#1b2a4a"
COL_BLUE = "#2171b5"
COL_FINDING = "#D55E00"
COL_TEAL = "#2a9d8f"
COL_BAND = "#eef2f6"

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
ART_DIR = Path(__file__).resolve().parent / "_render_check"
EV2 = Path.home() / "DamAstra_runs" / "ensemble_v2"
INS = EV2 / "_insight"
STATS = json.loads((Path(__file__).resolve().parent.parent / "data" / "processed" / "stats_summary.json").read_text())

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


def zebra_and_sep(ax, ys):
    for i, y in enumerate(ys):
        if i % 2 == 1:
            ax.axhspan(y - 0.5, y + 0.5, color="#f8fafc", zorder=0)
    ax.axhline(0.75, color="#cbd5e1", lw=0.65, zorder=2)


def draw_panel_a_exposure_forest(ax, order, show_ylabels=True):
    ys = np.arange(len(order))[::-1] + 1.5
    zebra_and_sep(ax, ys)
    ax.axvline(1.0, color="#334155", lw=0.80, ls="--", zorder=2)

    cap_x = 1.56
    for d, y in zip(order, ys):
        se = STATS["dams"][d]["exposure"]
        zf = json.loads((INS / f"zones_{d}_F.json").read_text())["E"]["ghsl2025"]
        zd = json.loads((INS / f"zones_{d}_D.json").read_text())["E"]["ghsl2025"]

        for key, z, col, yoff, mk in (("F", zf, COL_BLUE, +0.16, "o"), ("D", zd, COL_FINDING, -0.16, "s")):
            op = float(se[f"{key}_ghsl_off"])
            if op <= 1.0:
                continue
            r_pl = float(se[f"{key}_ghsl_plaus"]) / op
            pr = z["per_run_missed_people"]
            r_med = 1.0 + float(pr["median"]) / op
            r_p90 = 1.0 + float(pr["p90"]) / op
            ax.plot([1.0, min(r_p90, cap_x)], [y + yoff, y + yoff], color=col, alpha=0.45, lw=1.2, zorder=4)
            ax.scatter([min(r_med, cap_x)], [y + yoff], s=12, marker="D", facecolor="white", edgecolor=col, lw=0.75, zorder=5.2)
            if r_pl <= cap_x:
                ax.scatter([r_pl], [y + yoff], s=18, marker=mk, facecolor=col, edgecolor="white", lw=0.45, zorder=5)
            else:
                ax.scatter([cap_x], [y + yoff], s=22, marker=">", facecolor=col, edgecolor="white", lw=0.45, zorder=5.5)
                tb = ax.text(cap_x - 0.015, y + yoff - 0.04, f"{r_pl:.2f}×", fontsize=4.8, fontweight="bold",
                             color="#9a3412", ha="right", va="top", zorder=7)
                tb._labels_line = "any"

    pf = STATS["portfolio"]["F"]
    pd = STATS["portfolio"]["D"]
    ax.scatter([float(pf["ghsl_plaus_tot"]) / float(pf["ghsl_off_tot"])], [+0.16],
               s=28, marker="D", facecolor=COL_BLUE, edgecolor="white", lw=0.55, zorder=6)
    ax.scatter([float(pd["ghsl_plaus_tot"]) / float(pd["ghsl_off_tot"])], [-0.16],
               s=28, marker="D", facecolor=COL_FINDING, edgecolor="white", lw=0.55, zorder=6)

    ax.set_xlim(0.95, 1.64)
    ax.set_xticks([1.0, 1.2, 1.4, 1.6])
    ax.set_yticks(list(ys) + [0.0])
    ax.set_yticklabels([f"{i+1} {SHORT_LABEL[d]}" for i, d in enumerate(order)] + ["Pooled (15)"] if show_ylabels else [])
    ax.set_ylim(-0.75, ys[0] + 0.75)
    ax.set_xlabel("Plausible / official exposed ratio", labelpad=2.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", linestyle="none", ms=4.1, mfc=COL_BLUE, mec="white", label="Fair-weather"),
        Line2D([0], [0], marker="s", linestyle="none", ms=3.9, mfc=COL_FINDING, mec="white", label="Design flood"),
        Line2D([0], [0], marker="D", linestyle="none", mfc="white", mec=COL_NAVY, mew=0.8, ms=3.5, label="Single-member median"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.02, 1.008), ncol=2, frameon=False,
              columnspacing=0.65, handlelength=0.9, handletextpad=0.25, fontsize=5.0)


def draw_panel_b_growth_forest(ax, order, show_ylabels=False):
    ys = np.arange(len(order))[::-1] + 1.5
    zebra_and_sep(ax, ys)
    ax.axvspan(0.9, 1.1, color=COL_BAND, zorder=1)
    ax.axvline(1.0, color="#334155", lw=0.80, ls="--", zorder=2)

    pool_f = json.loads((INS / "change_pooled_F.json").read_text())
    for d, y in zip(order, ys):
        sg = STATS["dams"][d]["growth"]
        cf = json.loads((INS / f"change_{d}_F.json").read_text())["C"]
        cp = cf["POP"]
        gp = float(sg["F_G_pop"]); sb = bool(sg["small_base"])
        lo, hi = float(sg["F_p10"]), float(sg["F_p90"])
        pr_lo = float(cp.get("per_run", {}).get("p10", gp))
        pr_hi = float(cp.get("per_run", {}).get("p90", gp))

        ax.plot([max(lo, 0.09), min(hi, 3.2)], [y, y], color="#93c5fd", lw=1.05, solid_capstyle="round", zorder=4)
        ax.plot([max(min(pr_lo, gp), 0.09), min(max(pr_hi, gp), 3.2)], [y, y], color=COL_BLUE, lw=2.0, zorder=4.5)
        ax.scatter([gp], [y], s=18, marker="o", facecolor=("white" if sb else COL_BLUE),
                   edgecolor=COL_BLUE, lw=(1.0 if sb else 0.45), zorder=5.5)
        ax.scatter([float(sg["F_G_blt"])], [y - 0.19], s=12, marker="s", facecolor="white", edgecolor="#2a9d8f", lw=0.72, zorder=5)
        ax.scatter([float(sg["D_G_pop"])], [y + 0.19], s=12, marker="D", facecolor="white", edgecolor=COL_FINDING, lw=0.72, zorder=5)

    pf_g = STATS["portfolio"]["F"]["growth"]
    pd_g = STATS["portfolio"]["D"]["growth"]
    g_pw = float(pf_g["G_pop_pw"])
    g_de = float(pf_g["G_pop_geomean"])
    g_blt = float(pf_g["G_blt_pw"])
    g_d_pw = float(pd_g["G_pop_pw"])
    ax.plot([float(pf_g["block_p10"]), float(pf_g["block_p90"])], [+0.05, +0.05], color="#93c5fd", lw=1.3, zorder=4)
    # Unified convention: Filled diamond = population-weighted pooled; Open diamond = dam-equal pooled
    ax.scatter([g_pw], [+0.05], s=28, marker="D", facecolor=COL_BLUE, edgecolor="white", lw=0.5, zorder=6)
    ax.scatter([g_de], [+0.05], s=22, marker="D", facecolor="white", edgecolor=COL_BLUE, lw=0.9, zorder=5.5)
    ax.scatter([g_blt], [-0.24], s=18, marker="s", facecolor="white", edgecolor="#2a9d8f", lw=0.80, zorder=5)
    ax.scatter([g_d_pw], [+0.28], s=18, marker="D", facecolor="white", edgecolor=COL_FINDING, lw=0.80, zorder=5)

    ax.set_xscale("log")
    ax.set_xlim(0.09, 3.3)
    ax.set_xticks([0.2, 0.5, 1.0, 2.0, 3.0])
    ax.set_xticklabels(["0.2", "0.5", "1.0", "2.0", "3.0"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter()); ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_yticks(list(ys) + [0.0])
    ax.set_yticklabels([f"{i+1} {SHORT_LABEL[d]}" for i, d in enumerate(order)] + ["Pooled (15)"] if show_ylabels else [])
    ax.set_ylim(-0.75, ys[0] + 0.75)
    ax.set_xlabel(r"Matched growth ratio, $\mathit{G}$", labelpad=2.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", linestyle="none", ms=4.0, mfc=COL_BLUE, mec="white", label="Fair-weather"),
        Line2D([0], [0], marker="o", linestyle="none", mfc="white", mec=COL_BLUE, mew=1.0, ms=3.7, label="< 200 in 1975"),
        Line2D([0], [0], marker="s", linestyle="none", mfc="white", mec="#2a9d8f", mew=0.75, ms=3.5, label="Built-up"),
        Line2D([0], [0], marker="D", linestyle="none", mfc="white", mec=COL_FINDING, mew=0.75, ms=3.5, label="Design flood"),
        Line2D([0], [0], marker="D", linestyle="none", mfc="white", mec=COL_BLUE, mew=0.85, ms=3.5, label="Dam-equal pooled"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.02, 1.008), ncol=3, frameon=False,
              columnspacing=0.68, handlelength=0.85, handletextpad=0.22, fontsize=4.65)


def draw_panel_c_wagstaff_forest(ax, order, show_ylabels=True):
    ys = np.arange(len(order))[::-1] + 1.5
    zebra_and_sep(ax, ys)
    ax.axvspan(-0.05, 0.05, color=COL_BAND, zorder=1)
    ax.axvline(0.0, color="#334155", lw=0.80, ls="-", zorder=2)

    for d, y in zip(order, ys):
        si = STATS["dams"][d]["inequality"]
        m = json.loads((INS / f"inequality_{d}_F.json").read_text())["inequality"]["model"]
        i1 = m["core"]["ghsl"]
        w1 = si.get("F_W_core")
        if w1 is not None and np.isfinite(w1):
            w1 = float(w1)
            ax.plot([i1["combined"].get("p10", w1), i1["combined"].get("p90", w1)], [y + 0.14, y + 0.14], color="#94a3b8", lw=1.0, zorder=3.5)
            ax.plot([min(i1["per_run"].get("p10", w1), w1), max(i1["per_run"].get("p90", w1), w1)], [y + 0.14, y + 0.14], color=COL_NAVY, lw=2.0, zorder=4)
            ax.scatter([w1], [y + 0.14], s=17, marker="o", facecolor=COL_NAVY, edgecolor="white", lw=0.45, zorder=5)
        w1w = m["core"]["worldpop"].get("W")
        if w1w is not None and np.isfinite(w1w):
            ax.scatter([w1w], [y + 0.14], s=12, marker="o", facecolor="white", edgecolor=COL_NAVY, lw=0.70, zorder=4.8)

        i2 = m["core_reached60"]["ghsl"]
        w2 = si.get("F_W_r60")
        if w2 is not None and np.isfinite(w2):
            w2 = float(w2)
            c2 = i2.get("combined", {}); p2 = i2.get("per_run", {})
            if c2.get("p10") is not None and c2.get("p90") is not None:
                ax.plot([c2["p10"], c2["p90"]], [y - 0.16, y - 0.16], color="#fb923c", lw=1.0, zorder=4.5)
            if p2.get("p10") is not None and p2.get("p90") is not None:
                ax.plot([min(p2["p10"], w2), max(p2["p90"], w2)], [y - 0.16, y - 0.16], color=COL_FINDING, lw=2.0, zorder=5)
            ax.scatter([w2], [y - 0.16], s=17, marker="D", facecolor=COL_FINDING, edgecolor="white", lw=0.45, zorder=6)

    pi = STATS["portfolio"]["F"]["inequality"]
    for pv, lo, hi, yoff, col, mk in (
        (float(pi["W_core_ghsl"]), float(pi["W_core_ghsl_p10"]), float(pi["W_core_ghsl_p90"]), +0.16, COL_NAVY, "o"),
        (float(pi["W_r60_ghsl"]),  float(pi["W_r60_ghsl_p10"]),  float(pi["W_r60_ghsl_p90"]),  -0.16, COL_FINDING, "D"),
    ):
        ax.plot([lo, hi], [yoff, yoff], color=col, lw=1.4, zorder=5)
        ax.scatter([pv], [yoff], s=26, marker=mk, facecolor=col, edgecolor="white", lw=0.5, zorder=6)

    ax.set_xlim(-1.05, 1.05); ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks(list(ys) + [0.0])
    ax.set_yticklabels([f"{i+1} {SHORT_LABEL[d]}" for i, d in enumerate(order)] + ["Pooled (15)"] if show_ylabels else [])
    ax.set_ylim(-0.75, ys[0] + 0.75)
    ax.set_xlabel(r"Fair-weather Wagstaff index, $\mathit{W}$", labelpad=2.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", linestyle="none", ms=4.0, mfc=COL_NAVY, mec="white", label="Core zone (GHSL)"),
        Line2D([0], [0], marker="o", linestyle="none", mfc="white", mec=COL_NAVY, mew=0.75, ms=3.7, label="Core zone (WorldPop)"),
        Line2D([0], [0], marker="D", linestyle="none", ms=3.9, mfc=COL_FINDING, mec="white", label="Arrival ≤ 60 min (GHSL)"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.02, 1.008), ncol=2, frameon=False,
              columnspacing=0.65, handlelength=0.9, handletextpad=0.25, fontsize=5.0)


def draw_panel_d_warning_forest(ax, order, show_ylabels=False):
    ys = np.arange(len(order))[::-1] + 1.5
    zebra_and_sep(ax, ys)
    arr_cache = json.loads((CACHE_DIR / "fig6_arrivals_v4_locked.json").read_text())["guj_share60_iqr"]

    for d, y in zip(order, ys):
        sw = STATS["dams"][d]["warning"]
        s60_f = float(sw["F_s60"])
        lo60_f, hi60_f = float(sw["F_s60_p10"]), float(sw["F_s60_p90"])
        iq25, iq75 = arr_cache[d]
        s30_f = float(sw["F_s30"])
        s60_d = float(sw["D_s60"])

        ax.scatter([s60_d], [y - 0.17], s=12, marker="s", facecolor="white", edgecolor=COL_FINDING, lw=0.75, zorder=4)
        ax.scatter([s30_f], [y + 0.17], s=12, marker="o", facecolor="white", edgecolor=COL_NAVY, lw=0.75, zorder=4)
        ax.plot([lo60_f, hi60_f], [y, y], color="#93c5fd", lw=1.05, solid_capstyle="round", zorder=4.5)
        ax.plot([iq25, iq75], [y, y], color=COL_BLUE, lw=2.0, zorder=5)
        ax.scatter([s60_f], [y], s=18, marker="o", facecolor=COL_BLUE, edgecolor="white", lw=0.45, zorder=6)

    pw_f = STATS["portfolio"]["F"]["warning"]
    pw_d = STATS["portfolio"]["D"]["warning"]
    pw60_f = float(pw_f["s60_pw_med_pct"])
    pw60_lo = float(pw_f["s60_pw_p10_pct"])
    pw60_hi = float(pw_f["s60_pw_p90_pct"])
    de60_f = float(pw_f["s60_de_med_pct"])
    pw60_d = float(pw_d["s60_pw_med_pct"])
    ax.plot([pw60_lo, pw60_hi], [+0.16, +0.16], color="#93c5fd", lw=1.3, zorder=5)
    # Unified convention: Filled diamond = pop-weighted pooled; Open diamond = dam-equal pooled
    ax.scatter([pw60_f], [+0.16], s=28, marker="D", facecolor=COL_BLUE, edgecolor="white", lw=0.5, zorder=6)
    ax.scatter([de60_f], [+0.16], s=22, marker="D", facecolor="white", edgecolor=COL_BLUE, lw=0.9, zorder=5.5)
    ax.scatter([pw60_d], [-0.18], s=18, marker="s", facecolor="white", edgecolor=COL_FINDING, lw=0.80, zorder=5)

    ax.set_xlim(-2.5, 82.0); ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_yticks(list(ys) + [0.0])
    ax.set_yticklabels([f"{i+1} {SHORT_LABEL[d]}" for i, d in enumerate(order)] + ["Pooled (15)"] if show_ylabels else [])
    ax.set_ylim(-0.75, ys[0] + 0.75)
    ax.set_xlabel("High-hazard exposed people reached (%)", labelpad=2.0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", linestyle="none", ms=4.0, mfc=COL_BLUE, mec="white", label="Fair-weather ≤ 60 min"),
        Line2D([0], [0], marker="o", linestyle="none", mfc="white", mec=COL_NAVY, mew=0.75, ms=3.7, label="Fair-weather ≤ 30 min"),
        Line2D([0], [0], marker="s", linestyle="none", mfc="white", mec=COL_FINDING, mew=0.80, ms=3.6, label="Design flood ≤ 60 min"),
        Line2D([0], [0], marker="D", linestyle="none", mfc="white", mec=COL_BLUE, mew=0.85, ms=3.7, label="Dam-equal pooled"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.02, 1.008), ncol=2, frameon=False,
              columnspacing=0.65, handlelength=0.9, handletextpad=0.25, fontsize=5.0)


def main():
    order = canonical_dam_order()
    fig = plt.figure(figsize=(183.0 / 25.4, 205.0 / 25.4), facecolor="white")

    ax_a = fig.add_axes([0.145, 0.545, 0.388, 0.388])
    ax_b = fig.add_axes([0.578, 0.545, 0.388, 0.388])
    ax_c = fig.add_axes([0.145, 0.055, 0.388, 0.388])
    ax_d = fig.add_axes([0.578, 0.055, 0.388, 0.388])

    draw_panel_a_exposure_forest(ax_a, order, show_ylabels=True)
    draw_panel_b_growth_forest(ax_b, order, show_ylabels=False)
    draw_panel_c_wagstaff_forest(ax_c, order, show_ylabels=True)
    draw_panel_d_warning_forest(ax_d, order, show_ylabels=False)

    fig.canvas.draw()
    pa, pb, pc, pd = ax_a.get_position(), ax_b.get_position(), ax_c.get_position(), ax_d.get_position()
    fig.text(0.012, pa.y1 + 0.036, "a", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.532, pb.y1 + 0.036, "b", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.012, pc.y1 + 0.036, "c", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.532, pd.y1 + 0.036, "d", fontsize=9.0, fontweight="bold", va="bottom", ha="left")

    pdf_path = OUT_DIR / "figS3_per_dam_forests.pdf"
    png_path = OUT_DIR / "figS3_per_dam_forests.png"
    art_png = ART_DIR / "figS3_per_dam_forests.png"
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=300)
    fig.savefig(art_png, format="png", dpi=300)
    from PIL import Image
    Image.open(png_path).convert("L").save(ART_DIR / "figS3_per_dam_forests_grey.png")

    n_probs = nature_audit.audit(fig, "figS3_per_dam_forests", pdf_path=pdf_path, max_non_tick_words=140)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (nature_audit issues={n_probs})")


if __name__ == "__main__":
    main()
