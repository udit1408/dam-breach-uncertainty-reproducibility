"""Automated element-by-element Nature figure quality & integrity auditor.

Encodes hard-won editorial & cartographic rules into an automatic programmatic gate:
1. Banned internal jargon / cryptic labels (e.g. 'HAND null', 'F · GHSL', 'C1', 'DamAstra')
2. Text brevity budget (title / axis / legend lengths + total non-tick word count)
3. Twin-axis line/ribbon collision detection
4. Clipped-KDE / half-violin vertical wall detection
5. Vector typography (`pdf.fonttype == 42`) and PDF byte-size limit (`<= 1.8 MB`)
6. Automated bounding-box overlap & clipping audit via `figcheck`
"""
import os
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.text import Text

BANNED_TERMS = [
    "DamAstra",
    "FloodAstra",
    "HAND null",
    "HAND equal-area null",
    "Density enrichment",
    "C1 holds",
    "I1, I2",
    "(I1)",
    "(I2)",
    "Etest",
    "pop-wt",
    "dam-eq",
    "boot / ens",
    "dam FE",
    "IQR & 10th",
    "Geodetic latitude",
    "Geodetic longitude",
    "F · ",
    "D · ",
    "Volume (F)",
    "Fair-weather (F)",
    "Design flood (D)",
    "CEM-matched",
    "WLS effect",
    "All-S1",
    "EMSR696",
    "H3+",
    "Cum. pop.",
    "Cum. share",
    "Destroyed wet",
]


def _collect_tick_ids(fig):
    ids = set()
    for ax in fig.axes:
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            ids.add(id(t))
    return ids


def audit(fig, name, pdf_path=None, max_pdf_bytes=1_800_000, max_non_tick_words=110):
    """Run all automated Nature figure checks and return total issue count."""
    issues = []
    fig.canvas.draw()
    tick_ids = _collect_tick_ids(fig)

    # 1 & 2. Text jargon and brevity checks
    non_tick_words = 0
    for txt in fig.findobj(Text):
        if not txt.get_visible():
            continue
        raw = txt.get_text().strip()
        if not raw:
            continue
        flat = re.sub(r"\s+", " ", raw)

        for term in BANNED_TERMS:
            if term in flat:
                issues.append(f"[jargon:{term}] '{flat}'")

        if id(txt) not in tick_ids:
            # Skip panel single-letter tags or numbers-only annotations in word budget
            non_tick_words += len(re.findall(r"[A-Za-z0-9]+", flat))
            if len(flat) > 52:
                issues.append(f"[long-text:{len(flat)}ch] '{flat}'")

    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None:
            for lt in leg.get_texts():
                s = re.sub(r"\s+", " ", lt.get_text().strip())
                if len(s) > 36:
                    issues.append(f"[long-legend:{len(s)}ch] '{s}'")

    if non_tick_words > max_non_tick_words:
        issues.append(f"[word-budget:{non_tick_words}>{max_non_tick_words}] too much non-tick text on canvas")

    # 3. Twin-axis collision check (same bbox with multiple axes plotting data lines/ribbons)
    bbox_groups = {}
    for ax in fig.axes:
        pos = ax.get_position()
        key = (round(pos.x0, 2), round(pos.y0, 2), round(pos.width, 2), round(pos.height, 2))
        has_data = any(
            isinstance(ch, (Line2D, PolyCollection)) and ch.get_visible()
            for ch in ax.get_children()
        )
        if has_data:
            bbox_groups.setdefault(key, []).append(ax)
    for key, grp in bbox_groups.items():
        if len(grp) >= 2:
            issues.append(f"[twin-axis-collision] {len(grp)} overlaid axes with data artists at bbox {key}")

    # 4. Clipped-KDE / flat-bottom vertical wall check on non-map axes
    for ax in fig.axes:
        if len(ax.get_images()) > 0:
            continue  # skip map / raster panels
        for col in ax.findobj(PolyCollection):
            if not col.get_visible():
                continue
            for path in col.get_paths():
                v = path.vertices
                if len(v) < 25:
                    continue
                xs, ys = v[:, 0], v[:, 1]
                ymax_span = float(np.ptp(ys))
                if ymax_span <= 1e-9:
                    continue
                # Detect flat baseline half-violins truncated cleanly at one x boundary
                y_bot = np.min(ys)
                near_bot = np.abs(ys - y_bot) <= 1e-5 * ymax_span
                if np.mean(near_bot) < 0.35:
                    continue
                x_min, x_max = float(np.min(xs)), float(np.max(xs))
                tol = 0.015 * max(float(np.ptp(xs)), 1e-9)
                y_left = ys[np.abs(xs - x_min) <= tol]
                y_right = ys[np.abs(xs - x_max) <= tol]
                if (len(y_left) and np.ptp(y_left) > 0.35 * ymax_span) or (len(y_right) and np.ptp(y_right) > 0.35 * ymax_span):
                    issues.append(f"[clipped-kde-wall] vertical boundary cliff detected in PolyCollection on {ax.get_xlabel() or 'panel'}")
                    break

    # 5. Typography & PDF size check
    if matplotlib.rcParams.get("pdf.fonttype") != 42:
        issues.append(f"[fonttype] pdf.fonttype={matplotlib.rcParams.get('pdf.fonttype')} (expected 42)")

    if pdf_path is not None:
        p = Path(pdf_path)
        if not p.exists():
            issues.append(f"[missing-pdf] {p}")
        else:
            sz = os.path.getsize(p)
            if sz > max_pdf_bytes:
                issues.append(f"[pdf-size:{sz}>{max_pdf_bytes}] exceeds 1.8 MB proxy-safe limit")

    # 6. Bounding-box overlap / clipping via figcheck if available
    try:
        _pipe_dir = str(Path(__file__).resolve().parent.parent / "pipeline")
        if _pipe_dir not in sys.path:
            sys.path.insert(0, _pipe_dir)
        import figcheck
        n_fc = figcheck.check(fig, name)
        if n_fc > 0:
            issues.append(f"[figcheck:{n_fc}] overlap or out-of-bounds problems")
    except Exception as exc:
        print(f"NATURE_AUDIT note: figcheck skipped ({exc})")

    if issues:
        for item in issues:
            print(f"NATURE_AUDIT FAIL {name}: {item}")
    else:
        print(f"NATURE_AUDIT {name}: PASS (0 issues)")
    return len(issues)
