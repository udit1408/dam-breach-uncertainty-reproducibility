#!/usr/bin/env python3
"""Figure 5 (Community socioeconomic deprivation inequality) for Nature Water.

Distinct 2 x 2 print layout (183 mm x 146 mm):
  a, Exposure across village deprivation quintiles Q1 (most deprived) to Q5 (least deprived).
  b, Single overlaid dual concentration curves (Core hazard zone vs Arrival <= 60 min).
  c, Two-dimensional equity quadrant (Core Wagstaff W vs <= 60 min Wagstaff W, 13 dams).
  d, Pooled WLS regression separating physical geometry from deprivation predictors.

Audited automatically with nature_audit.audit() and figcheck.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solver" / "src"))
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
    "legend.fontsize": 5.3,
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

COL_I1 = "#1b2a4a"        # Core hazard zone / mixed
COL_I2 = "#D55E00"        # Reached <= 60 min / Design flood (#D55E00)
COL_BLUE = "#2171b5"      # Fair-weather (#2171b5)
COL_FINDING = "#D55E00"   # Design flood (#D55E00)
COL_GREY = "#94a3b8"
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
    rows = []
    for d in DAMS_ALL:
        rf = {int(r["run"]): r for r in csv.DictReader(open(EV2 / f"{d}_F.csv"))}
        ens_f = [r for i, r in rf.items() if i >= 0 and r["status"] == "ok"]
        v_f = float(np.median([float(r["V_Mm3"]) for r in ens_f]))
        rows.append((v_f, d))
    rows.sort()
    return [d for _, d in rows]


def load_curves():
    cache_file = CACHE_DIR / "fig5_curves_v2.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    raise FileNotFoundError(f"Missing required cache: {cache_file}")


def draw_panel_a_quintiles(ax, data):
    """Panel a: Core exposure across deprivation quintiles Q1 (most) to Q5 (least)."""
    xs = np.arange(5)
    yg = np.array(data["quintile_ghsl_pct"])
    yw = np.array(data["quintile_wp_pct"])
    lo10, lo25 = np.array(data["quintile_ghsl_p10"]), np.array(data["quintile_ghsl_p25"])
    hi75, hi90 = np.array(data["quintile_ghsl_p75"]), np.array(data["quintile_ghsl_p90"])
    avg_g = float(data["valley_avg_ghsl_pct"])

    ax.axhline(avg_g, color="#475569", lw=0.78, ls="--", zorder=1.5)
    tavg = ax.text(4.48, avg_g + 0.25, f"Mean {avg_g:.1f}%", fontsize=5.2, color="#475569",
                   ha="right", va="bottom", zorder=7)
    tavg._labels_line = "any"

    dam_mat = np.array(data["per_dam_q_ghsl"], float)
    rng = np.random.default_rng(11)
    for qi in range(5):
        vals = dam_mat[:, qi]
        fin = np.isfinite(vals)
        vals_in = vals[fin & (vals <= 7.5)]
        ax.scatter(qi - 0.14 + rng.uniform(-0.10, 0.10, len(vals_in)), vals_in,
                   s=9.0, facecolor="#94a3b8", edgecolor="none", alpha=0.42, zorder=2)
        vals_hi = vals[fin & (vals > 7.5)]
        if len(vals_hi):
            x_hi = qi - 0.14 + (np.linspace(-0.08, 0.08, len(vals_hi)) if len(vals_hi) > 1 else np.array([0.0]))
            ax.scatter(x_hi, np.full(len(vals_hi), 7.36), s=13.0, marker="^",
                       facecolor="#64748b", edgecolor="white", lw=0.35, alpha=0.85, zorder=3.5)

    for qi in range(5):
        ax.plot([qi - 0.14, qi - 0.14], [lo10[qi], hi90[qi]], color="#fb923c", lw=1.15, zorder=4)
        ax.plot([qi - 0.14, qi - 0.14], [lo25[qi], hi75[qi]], color=COL_I2, lw=2.8, zorder=4.5)
    ax.scatter(xs - 0.14, yg, s=28, marker="o", facecolor=COL_I2, edgecolor="white", lw=0.5, zorder=5)
    ax.scatter(xs + 0.14, yw, s=24, marker="D", facecolor="white", edgecolor=COL_I1, lw=0.90, zorder=5)

    tq3 = ax.text(1.70, yg[2], f"{yg[2]:.1f}%", fontsize=5.2, fontweight="bold",
                  color="#9a3412", ha="right", va="center", zorder=7)
    tq3._labels_line = "any"

    ax.set_xticks(xs)
    ax.set_xticklabels(["Q1\n(most)", "Q2", "Q3", "Q4", "Q5\n(least)"], fontsize=5.8)
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(0.0, 7.65)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_ylabel("Population in core zone (%)", labelpad=2.2)
    ax.set_xlabel("Village deprivation quintile", labelpad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", lw=0.42, zorder=0)
    lh_a = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=COL_I2, markeredgecolor="white", ms=4.3, label="GHSL"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=COL_I1, markeredgewidth=0.9, ms=4.0, label="WorldPop"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="#94a3b8", markeredgecolor="none", ms=3.5, label="Valleys"),
    ]
    ax.legend(handles=lh_a, loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncol=3, frameon=False,
              borderpad=0.0, columnspacing=0.65, handlelength=0.9, handletextpad=0.22, fontsize=5.0)


def draw_panel_b_concentration(ax, data, pool_f):
    """Panel b: Single overlaid dual concentration curves (Core vs <= 60 min)."""
    gx = np.array(data["grid_x"]) * 100.0
    ax.plot([0, 100], [0, 100], color="#334155", lw=0.80, ls="--", zorder=2)
    teq = ax.text(72.0, 68.5, "Equality", fontsize=5.1, color="#475569",
                  rotation=45, transform_rotates_text=True, ha="center", va="top", zorder=6)
    teq._labels_line = "any"

    # Inter-valley IQR shaded envelope + ultra-faint traces so pooled n.s. spread is crystal clear
    dam_curves = np.array(list(data["cc_i1_dams"].values()), float) * 100.0
    p25_v, p75_v = np.percentile(dam_curves, [25, 75], axis=0)
    ax.fill_between(gx, p25_v, p75_v, color="#e2e8f0", alpha=0.68, edgecolor="none", zorder=1.0)
    for curve in dam_curves:
        ax.plot(gx, curve, color="#cbd5e1", lw=0.35, alpha=0.35, zorder=1.2)

    w1 = float(STATS["portfolio"]["F"]["inequality"]["W_core_exp_wtd"])
    w2 = float(STATS["portfolio"]["F"]["inequality"]["W_r60_exp_wtd"])

    ax.fill_between(gx, np.array(data["cc_i1_p25"]) * 100.0, np.array(data["cc_i1_p75"]) * 100.0,
                    color=COL_I1, alpha=0.16, edgecolor="none", zorder=2.5)
    ax.plot(gx, np.array(data["cc_i1_pool"]) * 100.0, color=COL_I1, lw=1.60, ls="-",
            label=f"Core ($W_{{exp}}$ = −{abs(w1):.2f}, n.s.)", zorder=4)

    ax.fill_between(gx, np.array(data["cc_i2_p25"]) * 100.0, np.array(data["cc_i2_p75"]) * 100.0,
                    color=COL_I2, alpha=0.18, edgecolor="none", zorder=2.8)
    ax.plot(gx, np.array(data["cc_i2_pool"]) * 100.0, color=COL_I2, lw=1.60, ls="--",
            label=f"≤ 60 min ($W_{{exp}}$ = −{abs(w2):.2f}, n.s.)", zorder=4.5)

    t_note = ax.text(4.0, 94.0, "Higher exposure,\npoorer villages", fontsize=5.1,
                     color=COL_I1, ha="left", va="top", zorder=7)
    t_note2 = ax.text(96.0, 6.0, "Higher exposure,\nwealthier villages", fontsize=4.9,
                      color="#64748b", ha="right", va="bottom", zorder=7)
    t_note._labels_line = "any"; t_note2._labels_line = "any"

    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Cumulative pop. (most to least deprived, %)", labelpad=2.0)
    ax.set_ylabel("Cumulative exposed population (%)", labelpad=2.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.015), ncol=2, frameon=False,
              borderpad=0.0, columnspacing=0.55, handlelength=1.25, handletextpad=0.22, fontsize=4.85)


def draw_panel_c_quadrant(ax, order, pool_f):
    """Panel c: 2D equity quadrant scatter comparing Core W vs <= 60 min W."""
    rect_poor = mpatches.Rectangle((-0.72, -0.92), 0.72, 0.92, facecolor="#fef3c7", alpha=0.50, edgecolor="none", zorder=0)
    ax.add_patch(rect_poor)
    ax.axvline(0.0, color="#334155", lw=0.75, ls="--", zorder=2)
    ax.axhline(0.0, color="#334155", lw=0.75, ls="--", zorder=2)

    pts = {}
    for d in order:
        si = STATS["dams"][d]["inequality"]
        w1 = si.get("F_W_core")
        w2 = si.get("F_W_r60")
        pop = float(json.loads((INS / f"zones_{d}_F.json").read_text())["E"]["ghsl2025"]["people_core"])
        if w1 is None or w2 is None or not (np.isfinite(w1) and np.isfinite(w2)):
            continue
        pts[d] = (float(w1), float(w2), pop)
        sz = 18.0 + 55.0 * np.sqrt(pop / 34000.0)
        both_poor = (w1 < 0) and (w2 < 0)
        col = COL_I2 if both_poor else COL_I1
        ax.scatter([w1], [w2], s=sz, marker="o", facecolor=col, edgecolor="white", lw=0.55, alpha=0.90, zorder=5)

    w1p = float(STATS["portfolio"]["F"]["inequality"]["W_core_ghsl"])
    w2p = float(STATS["portfolio"]["F"]["inequality"]["W_r60_ghsl"])
    ax.scatter([w1p], [w2p], s=42, marker="D", facecolor=COL_I2, edgecolor="#111111", lw=0.85, zorder=7)
    ln_p = ax.plot([w1p, -0.35], [w2p, -0.38], color="#94a3b8", lw=0.45, zorder=6)[0]
    tp = ax.text(-0.36, -0.38, f"Pooled (−{abs(w1p):.2f}, −{abs(w2p):.2f})", fontsize=4.9,
                 fontweight="bold", color="#111111", ha="right", va="center", zorder=8)
    tp._labels_line = ln_p

    if "munjiyasar" in pts:
        mw1, mw2, _ = pts["munjiyasar"]
        ln_m = ax.plot([mw1, -0.10], [mw2, 0.34], color="#94a3b8", lw=0.45, zorder=6)[0]
        tm = ax.text(-0.11, 0.36, "Munjiyasar", fontsize=4.95, color="#1f2937", ha="right", va="bottom", zorder=8)
        tm._labels_line = ln_m

    if "thorali" in pts:
        tw1, tw2, _ = pts["thorali"]
        ln_t = ax.plot([tw1, -0.30], [tw2, -0.16], color="#94a3b8", lw=0.45, zorder=6)[0]
        tt = ax.text(-0.31, -0.16, "Thorali", fontsize=4.95, color="#1f2937", ha="right", va="center", zorder=8)
        tt._labels_line = ln_t

    labels = {
        "dholi":      (+0.05, +0.02, "left",   "bottom", "Dholi"),
        "kantala":    (-0.04, -0.02, "right",  "top",    "Kantala"),
        "dijio":      (+0.04, -0.01, "left",   "top",    "Dijio"),
        "goma":       (-0.04, +0.06, "right",  "bottom", "Goma"),
        "chimanabai": (-0.04, -0.04, "right",  "top",    "Chimanabai"),
        "rupavati":   (-0.04, +0.02, "right",  "bottom", "Rupavati"),
    }
    for d, (dx, dy, ha, va, txt) in labels.items():
        if d in pts:
            w1, w2, _ = pts[d]
            tl = ax.text(w1 + dx, w2 + dy, txt, fontsize=4.95, color="#1f2937", ha=ha, va=va, zorder=8)
            tl._labels_line = "any"

    tq = ax.text(-0.69, -0.88, "More deprived\n(both zones)", fontsize=5.0, color="#9a3412",
                 fontweight="bold", ha="left", va="bottom", zorder=7)
    tq2 = ax.text(0.55, 0.54, "Less deprived\n(both zones)", fontsize=4.85, color="#475569",
                  ha="right", va="top", zorder=7)
    tq._labels_line = "any"; tq2._labels_line = "any"

    ax.set_xlim(-0.72, 0.58)
    ax.set_ylim(-0.92, 0.58)
    ax.set_xticks([-0.6, -0.3, 0.0, 0.3])
    ax.set_yticks([-0.8, -0.4, 0.0, 0.4])
    ax.set_xlabel(r"Core-zone Wagstaff index, $\mathit{W}$", labelpad=2.0)
    ax.set_ylabel(r"Arrival $\leq$ 60 min Wagstaff index, $\mathit{W}$", labelpad=2.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_I2, markeredgecolor="white", ms=4.2, label="Poorer-skewed"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_I1, markeredgecolor="white", ms=4.2, label="Mixed / wealthier"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=COL_I2, markeredgecolor="#111111", ms=4.0, label="Pooled"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.02, 1.020), ncol=3, frameon=False,
              borderpad=0.0, columnspacing=0.82, handlelength=0.9, handletextpad=0.24, fontsize=4.80)


def draw_panel_d_regression(ax, pool_f, pool_d):
    """Panel d: WLS regression separating physical geometry from social predictors (percentage points)."""
    terms = [
        ("deprivation", "Deprivation (least→most)", 100.0),
        ("hand", "Height above river (+10 m)", 1000.0),
        ("river_km", "River distance (+5 km)", 500.0),
        ("town", "Town vs village", 100.0),
    ]
    ys = np.arange(len(terms))[::-1]
    ax.axvline(0.0, color="#334155", lw=0.75, ls="--", zorder=2)

    for i, y in enumerate(ys):
        if i % 2 == 1:
            ax.axhspan(y - 0.45, y + 0.45, color="#f8fafc", zorder=0)

    z50, z90 = 0.6745, 1.6449
    for (k, _, sc), y in zip(terms, ys):
        cf_g = float(pool_f["I3"]["ghsl"]["coef"][k]) * sc
        sf_g = float(pool_f["I3"]["ghsl"]["se"][k]) * sc
        pf_g = float(pool_f["I3"]["ghsl"]["p"][k])
        cf_w = float(pool_f["I3"]["worldpop"]["coef"][k]) * sc

        cd_g = float(pool_d["I3"]["ghsl"]["coef"][k]) * sc
        sd_g = float(pool_d["I3"]["ghsl"]["se"][k]) * sc
        pd_g = float(pool_d["I3"]["ghsl"]["p"][k])

        # Fair-weather = BLUE (#2171b5) matching Figs 1 & 3
        ax.scatter([cf_w], [y + 0.23], s=14, marker="D", facecolor="white", edgecolor=COL_BLUE, lw=0.80, zorder=5)
        ax.plot([cf_g - z90 * sf_g, cf_g + z90 * sf_g], [y + 0.08, y + 0.08], color="#93c5fd", lw=1.1, zorder=4)
        ax.plot([cf_g - z50 * sf_g, cf_g + z50 * sf_g], [y + 0.08, y + 0.08], color=COL_BLUE, lw=2.4, zorder=4.5)
        ax.scatter([cf_g], [y + 0.08], s=21, marker="o", facecolor=COL_BLUE, edgecolor="white", lw=0.45, zorder=5)

        # Design flood = VERMILION (#D55E00) matching Figs 1 & 3
        ax.plot([cd_g - z90 * sd_g, cd_g + z90 * sd_g], [y - 0.17, y - 0.17], color="#fb923c", lw=1.1, zorder=4)
        ax.plot([cd_g - z50 * sd_g, cd_g + z50 * sd_g], [y - 0.17, y - 0.17], color=COL_FINDING, lw=2.4, zorder=4.5)
        ax.scatter([cd_g], [y - 0.17], s=20, marker="s", facecolor=COL_FINDING, edgecolor="white", lw=0.45, zorder=5)

        if k == "river_km":
            fmt_p = lambda pv: (f"{pv:.4f}" if pv < 0.001 else f"{pv + 1e-9:.3f}")
            tsig = ax.text(cd_g - z90 * sd_g - 0.35, y - 0.17, rf"$\mathit{{P}} = {fmt_p(pd_g)}$", fontsize=5.0,
                           color=COL_FINDING, ha="right", va="center", zorder=7)
            tsig2 = ax.text(0.40, y + 0.08, rf"$\mathit{{P}} = {fmt_p(pf_g)}$", fontsize=5.0,
                            color=COL_BLUE, ha="left", va="center", zorder=7)
            tsig._labels_line = "any"; tsig2._labels_line = "any"

    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab, _ in terms], fontsize=5.7)
    ax.set_ylim(-0.55, 3.55)
    ax.set_xlim(-9.5, 11.2)
    ax.set_xticks([-8, -4, 0, 4, 8])
    ax.set_xlabel("Effect on exposed share (pp)", labelpad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=COL_BLUE, ms=4.1, markeredgecolor="white", markeredgewidth=0.4, label="Fair-weather"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=COL_BLUE, markeredgewidth=0.80, ms=3.8, label="WorldPop"),
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor=COL_FINDING, ms=3.9, markeredgecolor="white", markeredgewidth=0.4, label="Design flood"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.03, 1.015), ncol=3, frameon=False,
              columnspacing=0.75, handlelength=0.9, handletextpad=0.22, fontsize=5.0)


def main():
    order = canonical_dam_order()
    data = load_curves()
    pool_f = json.loads((INS / "inequality_pooled_F.json").read_text())
    pool_d = json.loads((INS / "inequality_pooled_D.json").read_text())

    fig = plt.figure(figsize=(183.0 / 25.4, 146.0 / 25.4), facecolor="white")

    ax_a = fig.add_axes([0.082, 0.555, 0.398, 0.375])
    ax_b = fig.add_axes([0.578, 0.555, 0.398, 0.375])
    ax_c = fig.add_axes([0.082, 0.080, 0.398, 0.360])
    ax_d = fig.add_axes([0.625, 0.080, 0.351, 0.360])

    draw_panel_a_quintiles(ax_a, data)
    draw_panel_b_concentration(ax_b, data, pool_f)
    draw_panel_c_quadrant(ax_c, order, pool_f)
    draw_panel_d_regression(ax_d, pool_f, pool_d)

    fig.canvas.draw()
    pa, pb, pc, pd = ax_a.get_position(), ax_b.get_position(), ax_c.get_position(), ax_d.get_position()
    fig.text(0.012, pa.y1 + 0.018, "a", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.495, pb.y1 + 0.018, "b", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.012, pc.y1 + 0.025, "c", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.495, pd.y1 + 0.025, "d", fontsize=9.0, fontweight="bold", va="bottom", ha="left")

    pdf_path = OUT_DIR / "fig5_inequality.pdf"
    png_path = OUT_DIR / "fig5_inequality.png"
    art_png = ART_DIR / "fig5_inequality.png"
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=300)
    fig.savefig(art_png, format="png", dpi=300)
    from PIL import Image
    Image.open(png_path).convert("L").save(ART_DIR / "fig5_inequality_grey.png")

    n_probs = nature_audit.audit(fig, "fig5_inequality", pdf_path=pdf_path)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (nature_audit issues={n_probs})")


if __name__ == "__main__":
    main()
