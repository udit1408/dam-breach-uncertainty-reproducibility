#!/usr/bin/env python3
"""Figure 4 (Post-1975 settlement growth & CEM counterfactual) for the manuscript.

Distinct 2 x 2 print layout (183 mm x 146 mm):
  a, Indexed 1975-2025 population trajectories (Hazard zone vs CEM-matched control).
  b, Counterfactual 1:1 growth scatter across all 15 dams (Control vs Hazard multiple).
  c, Pre- vs post-commissioning event study around completion year (5 post-1975 dams).
  d, Standardized mean difference (SMD) covariate balance Love plot before vs after CEM.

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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solver" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import insight_common as ic
import insight_change as ich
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

COL_FINDING = "#D55E00"   # Core hazard zone
COL_CTRL = "#52606d"      # CEM-matched exterior control
COL_UNMATCH = "#9fb3c8"   # Unmatched district background
COL_NAVY = "#1b2a4a"      # Secondary / G <= 1 accent
COL_BLUE = "#2171b5"
COL_TEAL = "#2a9d8f"
COL_BAND = "#eef2f6"

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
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
AFTER_DAMS = [
    ("wanakbori", 1980, "Wanakbori (1980)"),
    ("ingorala", 1985, "Ingorala (1985)"),
    ("dijio", 1986, "Dijio (1986)"),
    ("dholi", 1995, "Dholi (1995)"),
    ("und_iii", 1999, "Und III (1999)"),
]
ALL_EPOCHS = (1975, 1980, 1985, 1990, 1995, 2000, 2010, 2020, 2025)
CORE_EPOCHS = (1975, 1990, 2000, 2010, 2020, 2025)


def canonical_dam_order():
    rows = []
    for d in DAMS_ALL:
        rf = {int(r["run"]): r for r in csv.DictReader(open(EV2 / f"{d}_F.csv"))}
        ens_f = [r for i, r in rf.items() if i >= 0 and r["status"] == "ok"]
        v_f = float(np.median([float(r["V_Mm3"]) for r in ens_f]))
        rows.append((v_f, d))
    rows.sort()
    return [d for _, d in rows]


def load_trajectories():
    cache_file = CACHE_DIR / "fig4_trajectories_v2.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    raise FileNotFoundError(f"Missing required cache: {cache_file}")


def draw_panel_a_trajectories(ax, data):
    """Panel a: Pooled 1975-2025 population index (1975 = 1.0)."""
    eps = np.array(data["core_epochs"], float)
    z = np.array([data["zone_core"][str(int(e))] for e in eps])
    c = np.array([data["ctrl_core"][str(int(e))] for e in eps])
    u = np.array([data["unm_core"][str(int(e))] for e in eps])
    z_idx, c_idx, u_idx = z / z[0], c / c[0], u / u[0]

    ax.fill_between(eps, data["ctrl_idx_p10"], data["ctrl_idx_p90"], color=COL_CTRL, alpha=0.12, edgecolor="none", zorder=2)
    ax.fill_between(eps, data["ctrl_idx_p25"], data["ctrl_idx_p75"], color=COL_CTRL, alpha=0.22, edgecolor="none", zorder=2.2)
    ax.fill_between(eps, data["zone_idx_p10"], data["zone_idx_p90"], color=COL_FINDING, alpha=0.14, edgecolor="none", zorder=3)
    ax.fill_between(eps, data["zone_idx_p25"], data["zone_idx_p75"], color=COL_FINDING, alpha=0.26, edgecolor="none", zorder=3.2)

    ax.plot(eps, u_idx, color=COL_UNMATCH, lw=1.05, ls=":", label="District background", zorder=3.5)
    ax.plot(eps, c_idx, color=COL_CTRL, lw=1.35, ls="--", marker="s", ms=2.6, label="Matched safe land", zorder=4)
    ax.plot(eps, z_idx, color=COL_FINDING, lw=1.60, ls="-", marker="o", ms=2.9, label="Core hazard zone", zorder=5)

    t1 = ax.text(2026.0, c_idx[-1], f"{c_idx[-1]:.2f}×", fontsize=5.7, color=COL_CTRL, fontweight="bold", va="center", ha="left")
    t2 = ax.text(2026.0, z_idx[-1] + 0.055, f"{z_idx[-1]:.2f}×", fontsize=5.7, color=COL_FINDING, fontweight="bold", va="center", ha="left")
    t1._labels_line = "any"; t2._labels_line = "any"

    ax.set_xlim(1973.5, 2032.5)
    ax.set_xticks([1975, 1990, 2000, 2010, 2025])
    ax.set_ylim(0.92, max(c_idx[-1], u_idx[-1]) * 1.14)
    ax.set_ylabel("Population growth (1975 = 1×)", labelpad=2.2)
    ax.set_xlabel("Year", labelpad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)
    lh_a = [
        Line2D([0], [0], color=COL_CTRL, lw=1.35, ls="--", marker="s", ms=2.8, label="Matched safe land"),
        Line2D([0], [0], color=COL_FINDING, lw=1.55, ls="-", marker="o", ms=3.0, label="Core hazard zone"),
        Line2D([0], [0], color=COL_UNMATCH, lw=1.15, ls=":", label="District background"),
    ]
    ax.legend(handles=lh_a, loc="upper left", frameon=False,
              borderpad=0.0, labelspacing=0.22, handlelength=1.4, handletextpad=0.30, fontsize=5.15)


def draw_panel_b_counterfactual_scatter(ax, order):
    """Panel b: 1975-2025 hazard-zone vs matched-control growth multiple across 15 dams (locked N = 1,471)."""
    g_pool = float(STATS["portfolio"]["F"]["growth"]["G_pop_pw"])

    from matplotlib.patches import Polygon
    tri = Polygon([(0.55, 0.55), (22.0, 0.55), (22.0, 22.0)], closed=True, facecolor="#f1f5f9", edgecolor="none", alpha=0.80, zorder=0)
    ax.add_patch(tri)
    xs_grid = np.geomspace(0.55, 22.0, 100)
    ax.plot(xs_grid, xs_grid, color="#334155", lw=0.90, ls="--", zorder=2)

    t_diag = ax.text(5.8, 6.7, "Equal growth (1:1)", fontsize=5.1, color="#475569",
                     ha="center", va="bottom", rotation=45, transform_rotates_text=True, zorder=7)
    t_diag._labels_line = "any"

    pts = {}
    for d in order:
        sg = STATS["dams"][d]["growth"]
        cj = json.loads((INS / f"change_{d}_F.json").read_text())["C"]["POP"]
        zg = float(sg["F_zone_x"])
        cg = float(sg["F_ctrl_x"])
        g_val = float(sg["F_G_pop"])
        sb = bool(sg["small_base"])
        pop1 = float(cj["sums"]["zone1"])
        pts[d] = (cg, zg, g_val, sb, pop1)

        sz = 18.0 + 38.0 * np.sqrt(pop1 / 34000.0)
        if g_val > 1.0:
            col_edge, col_face = COL_FINDING, COL_FINDING
        else:
            col_edge, col_face = COL_NAVY, ("white" if sb else COL_NAVY)
        if sb:
            ax.scatter([cg], [zg], s=sz, marker="o", facecolor="white", edgecolor=col_edge, lw=1.05, zorder=5)
        else:
            ax.scatter([cg], [zg], s=sz, marker="o", facecolor=col_face, edgecolor="white", lw=0.50, alpha=0.90, zorder=5)

    # Clear leader-backed labels for the 3 faster-than-control dams + clean extreme labels (zero misattribution)
    leader_labels = {
        "ingorala":   (1.06, 2.95, "left", "bottom", "Ingorala"),
        "munjiyasar": (1.42, 4.30, "center", "bottom", "Munjiyasar"),
        "kantala":    (2.45, 5.40, "center", "bottom", "Kantala"),
    }
    for d, (tx, ty, ha, va, txt) in leader_labels.items():
        cg, zg, _, _, _ = pts[d]
        ln = ax.plot([cg, tx if ha == "center" else tx + 0.10], [zg, ty * 0.96], color="#94a3b8", lw=0.45, zorder=6)[0]
        t = ax.text(tx, ty, txt, fontsize=5.05, fontweight="bold", color="#9a3412", ha=ha, va=va, zorder=8)
        t._labels_line = ln

    direct_labels = {
        "ravana":  (11.3, 6.2, "left", "top", "Ravana"),
        "goma":    (6.62, 4.55, "center", "bottom", "Goma"),
        "und_iii": (15.73, 2.55, "center", "top", "Und III"),
        "bela":    (3.90, 0.73, "left", "center", "Bela"),
    }
    for d, (tx, ty, ha, va, txt) in direct_labels.items():
        t = ax.text(tx, ty, txt, fontsize=5.05, color="#1f2937", ha=ha, va=va, zorder=8)
        t._labels_line = "any"

    t_call = ax.text(0.04, 0.94, rf"Pooled ratio $\mathit{{G}}$ = {g_pool:.2f}" + "\n(12 of 15 slower)", transform=ax.transAxes,
                     fontsize=5.35, fontweight="bold", color=COL_NAVY, ha="left", va="top", zorder=8)
    t_call._labels_line = "any"

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.85, 22.0)
    ax.set_ylim(0.58, 18.0)
    ax.set_xticks([1, 2, 5, 10, 20])
    ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_yticks([1, 2, 5, 10])
    ax.set_yticklabels(["1", "2", "5", "10"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Matched safe-land growth (1975–2025, ×)", labelpad=2.0)
    ax.set_ylabel("Hazard zone growth (1975–2025, ×)", labelpad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_FINDING, markeredgecolor="white", ms=4.2, label="Faster than safe land"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_NAVY, markeredgecolor="white", ms=4.2, label="Slower than safe land"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COL_NAVY, markeredgewidth=0.95, ms=3.9, label="Small 1975 base"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(-0.03, 1.020), ncol=3, frameon=False,
              borderpad=0.0, columnspacing=0.82, handlelength=0.85, handletextpad=0.22, fontsize=4.70)


def draw_panel_c_after(ax, data):
    """Panel c: Pre- vs post-commissioning trajectory across 5 post-1975 dams normalized at t = 0."""
    eps = np.array(data["all_epochs"], float)
    ax.axvspan(-26.0, 0.0, color="#f1f5f9", zorder=0)
    ax.axvline(0.0, color="#334155", lw=0.80, ls="--", zorder=2)
    ax.axhline(1.0, color="#64748b", lw=0.70, ls=":", zorder=2)

    styles = {
        "ingorala":  (COL_FINDING, "-",  1.75, "s", "Ingorala (1985)",  6,  0.00, "center"),
        "dijio":     (COL_TEAL,    "-",  1.15, "^", "Dijio (1986)",     4,  0.00, "center"),
        "dholi":     (COL_NAVY,    "-",  1.15, "D", "Dholi (1995)",     4, +0.065, "bottom"),
        "wanakbori": (COL_BLUE,    "-",  1.15, "o", "Wanakbori (1980)", 4,  0.00, "center"),
        "und_iii":   ("#94a3b8",   "--", 1.05, "v", "Und III (1999)*",  3.5, -0.095, "top"),
    }
    for d, yr, _ in AFTER_DAMS:
        ser = data["after_series"][d]
        z = np.array([ser["zone"][str(int(e))] for e in eps])
        c = np.array([ser["ctrl"][str(int(e))] for e in eps])
        idx0 = int(np.searchsorted(eps, float(yr), side="right") - 1)
        g_t = (z / max(z[idx0], 1e-9)) / (c / max(c[idx0], 1e-9))
        dt = eps - float(yr)
        col, ls, lw, mk, lab, zo, dy_txt, va_txt = styles[d]
        vis_m = g_t <= 1.62
        ax.plot(dt[vis_m], g_t[vis_m], color=col, lw=lw, ls=ls, marker=mk, ms=2.5, zorder=zo)
        if not vis_m.all():
            # Off-scale early 1975 point on small-base Und III (<200 core residents in 1975)
            ti = ax.text(dt[0] + 1.2, 1.56, f"↑{g_t[0]:.1f}×", fontsize=4.6, color="#64748b", ha="left", va="top", zorder=8)
            ti._labels_line = "any"
        if d == "und_iii":
            # Anchor from (-14, 1.402) across empty upper space to (+2.2, 1.38) clear of t=0 and curves
            anchor_idx = 2
            tx_x, tx_y = 2.2, 1.38
            ln_a = ax.plot([dt[anchor_idx], tx_x], [g_t[anchor_idx], tx_y], color="#94a3b8", lw=0.45, zorder=7)[0]
            tl = ax.text(
                tx_x + 0.6, tx_y, lab,
                fontsize=4.9, color="#475569", ha="left", va="center", zorder=8,
            )
            tl._labels_line = ln_a
        elif d == "dholi":
            # Place label in clean whitespace at right of Dholi endpoint
            tx_x, tx_y = 40.2, 0.91
            ln_a = ax.plot([dt[-1], tx_x], [g_t[-1], tx_y], color="#94a3b8", lw=0.45, zorder=7)[0]
            tl = ax.text(
                tx_x + 1.2, tx_y, lab,
                fontsize=4.9, color=col, ha="left", va="center", zorder=8,
            )
            tl._labels_line = ln_a
        else:
            tl = ax.text(
                dt[-1] + 1.4, g_t[-1] + dy_txt, lab,
                fontsize=5.0, fontweight=("bold" if d == "ingorala" else "normal"),
                color=("#9a3412" if d == "ingorala" else col),
                ha="left", va=va_txt, zorder=8,
            )
            tl._labels_line = "any"

    tb = ax.text(-13.0, 1.63, "Pre-dam", fontsize=5.3, color="#475569", ha="center", va="top")
    ta = ax.text(18.0, 1.63, "Post-commissioning", fontsize=5.3, color="#475569", ha="center", va="top")
    tb._labels_line = "any"; ta._labels_line = "any"

    ax.set_xlim(-25.5, 63.0)
    ax.set_xticks([-20, -10, 0, 10, 20, 30, 40])
    ax.set_ylim(0.50, 1.68)
    ax.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4, 1.6])
    ax.set_xlabel("Years relative to commissioning", labelpad=2.0)
    ax.set_ylabel("Relative growth ratio (t = 0 as 1×)", labelpad=2.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e5e7eb", lw=0.42, zorder=0)


def draw_panel_d_balance(ax, data):
    """Panel d: Covariate balance Love plot (SMD before vs after matching)."""
    covs = [
        ("hand", "Height above river"),
        ("slope", "Terrain slope"),
        ("road_km", "Road distance"),
        ("town_km", "Town distance"),
        ("pop1975", "1975 population"),
    ]
    ys = np.arange(len(covs))[::-1]
    ax.axvspan(-0.1, 0.1, color=COL_BAND, zorder=1)
    ax.axvline(0.0, color="#334155", lw=0.75, ls="--", zorder=2)

    for i, y in enumerate(ys):
        if i % 2 == 1:
            ax.axhspan(y - 0.45, y + 0.45, color="#f8fafc", zorder=0)

    for (k, _), y in zip(covs, ys):
        u = data["smd_unm"][k]
        m = data["smd_cem"][k]
        ax.plot([u["p10"], u["p90"]], [y + 0.14, y + 0.14], color="#cbd5e1", lw=1.05, zorder=3)
        ax.plot([u["p25"], u["p75"]], [y + 0.14, y + 0.14], color=COL_UNMATCH, lw=2.3, zorder=3.5)
        ax.scatter([u["med"]], [y + 0.14], s=20, marker="o", facecolor="white", edgecolor="#64748b", lw=0.85, zorder=4)

        ax.plot([m["p10"], m["p90"]], [y - 0.14, y - 0.14], color="#fb923c", lw=1.05, zorder=5)
        ax.plot([m["p25"], m["p75"]], [y - 0.14, y - 0.14], color=COL_FINDING, lw=2.4, zorder=5.5)
        ax.scatter([m["med"]], [y - 0.14], s=22, marker="o", facecolor=COL_FINDING, edgecolor="white", lw=0.50, zorder=6)

    tb_tol = ax.text(0.14, 4.44, "±0.1", fontsize=4.8, color="#475569", ha="left", va="top", zorder=7)
    tb_tol._labels_line = "any"

    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in covs], fontsize=5.8)
    ax.set_ylim(-0.55, 4.55)
    ax.set_xlim(-1.15, 1.72)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax.set_xlabel("Standardized difference (hazard − control)", labelpad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#e5e7eb", lw=0.42, zorder=0)

    lh = [
        Line2D([0], [0], marker="o", color=COL_UNMATCH, markerfacecolor="white", markeredgecolor="#64748b",
               lw=1.6, markeredgewidth=0.8, ms=4.0, label="Before matching"),
        Line2D([0], [0], marker="o", color=COL_FINDING, lw=1.8, ms=4.0, markeredgecolor="white",
               markeredgewidth=0.4, label="After matching"),
    ]
    ax.legend(handles=lh, loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=2, frameon=False,
              columnspacing=0.9, handlelength=1.2, handletextpad=0.28, fontsize=5.3)


def main():
    order = canonical_dam_order()
    data = load_trajectories()

    fig = plt.figure(figsize=(183.0 / 25.4, 146.0 / 25.4), facecolor="white")

    # Distinct balanced 2 x 2 grid
    ax_a = fig.add_axes([0.082, 0.555, 0.398, 0.375])
    ax_b = fig.add_axes([0.578, 0.555, 0.398, 0.375])
    ax_c = fig.add_axes([0.082, 0.080, 0.398, 0.360])
    ax_d = fig.add_axes([0.625, 0.080, 0.351, 0.360])

    draw_panel_a_trajectories(ax_a, data)
    draw_panel_b_counterfactual_scatter(ax_b, order)
    draw_panel_c_after(ax_c, data)
    draw_panel_d_balance(ax_d, data)

    fig.canvas.draw()
    pa, pb, pc, pd = ax_a.get_position(), ax_b.get_position(), ax_c.get_position(), ax_d.get_position()
    fig.text(0.012, pa.y1 + 0.018, "a", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.495, pb.y1 + 0.018, "b", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.012, pc.y1 + 0.025, "c", fontsize=9.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.495, pd.y1 + 0.025, "d", fontsize=9.0, fontweight="bold", va="bottom", ha="left")

    pdf_path = OUT_DIR / "fig4_settlement_growth.pdf"
    png_path = OUT_DIR / "fig4_settlement_growth.png"
    art_png = ART_DIR / "fig4_settlement_growth.png"
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=300)
    fig.savefig(art_png, format="png", dpi=300)
    from PIL import Image
    Image.open(png_path).convert("L").save(ART_DIR / "fig4_settlement_growth_grey.png")

    n_probs = nature_audit.audit(fig, "fig4_settlement_growth", pdf_path=pdf_path)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path} (nature_audit issues={n_probs})")


if __name__ == "__main__":
    main()
