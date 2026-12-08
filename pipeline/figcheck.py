"""Overlap checks for a finished matplotlib figure (docs/FIGURE_RULES.md, section 8). check(fig, name) prints every problem and returns their number:
  - two visible texts overlap (tick labels, axis labels, annotations, legend entries, panel letters);
  - a text overlaps a legend it does not belong to;
  - a text runs outside the figure;
  - on plots (axes without images), a text sits on a data line or marker it does not label (line vertices, densified, inside the text box).
On maps (axes with images) the raster is exempt (names carry a halo by rule) but lines and outlines (rivers, boxes, quadrangles) are checked;
a text that deliberately follows a line (a river name) is marked t._labels_line = 'any'."""
import numpy as np
from matplotlib.text import Text
from matplotlib.lines import Line2D
from matplotlib.legend import Legend


def _undrawn_ticks(fig):
    """Tick labels whose tick lies outside the axis's view: matplotlib keeps them (visible, with stale positions) but does not draw them."""
    out = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval()); eps = 1e-9 * max(abs(lo), abs(hi), 1.0)
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - eps <= tk.get_loc() <= hi + eps: out.update((tk.label1, tk.label2))
    return out


def _texts(fig):
    out = []; skip = _undrawn_ticks(fig)
    for t in fig.findobj(Text):
        if t in skip or not t.get_visible() or not t.get_text().strip(): continue
        if t.get_alpha() == 0: continue
        leg = next((l for l in fig.findobj(Legend) if t in l.get_texts() or t is l.get_title()), None)
        out.append((t, leg))
    return out


def check(fig, name='figure', pad=1.0):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.bbox.width, fig.bbox.height; probs = []
    T = []
    for t, leg in _texts(fig):
        try: bb = t.get_window_extent(r)
        except Exception: continue
        if bb.width < 1 or bb.height < 1: continue
        if t.axes is not None and t.get_clip_on() and t.axes.bbox is not None and not t.axes.bbox.overlaps(bb): continue      # clipped away
        T.append((t, leg, bb.expanded(1.0, 1.0)))
    for i in range(len(T)):
        ti, li, bi = T[i]
        if bi.x0 < -pad or bi.y0 < -pad or bi.x1 > W + pad or bi.y1 > H + pad: probs.append('outside the figure: %r' % ti.get_text())
        for j in range(i + 1, len(T)):
            tj, lj, bj = T[j]
            if bi.overlaps(bj):
                inter = min(bi.x1, bj.x1) - max(bi.x0, bj.x0), min(bi.y1, bj.y1) - max(bi.y0, bj.y0)
                if inter[0] > pad and inter[1] > pad: probs.append('texts overlap: %r / %r' % (ti.get_text(), tj.get_text()))
        for leg in fig.findobj(Legend):
            if leg is li: continue
            lb = leg.get_window_extent(r)
            if lb.overlaps(bi) and (min(lb.x1, bi.x1) - max(lb.x0, bi.x0)) > pad and (min(lb.y1, bi.y1) - max(lb.y0, bi.y0)) > pad: probs.append('text on a legend: %r' % ti.get_text())
    for ax in fig.axes:
        if not ax.get_visible(): continue
        from matplotlib.patches import Patch as _P
        objs = list(ax.get_lines()) + [p_ for p_ in ax.patches if p_.get_visible() and p_.get_edgecolor()[3] > 0 and p_.get_linewidth() > 0]
        for ln in objs:
            if not ln.get_visible() or ln.get_label().startswith('_child') and False: continue
            if isinstance(ln, Line2D): xy = ln.get_xydata(); tr = ln.get_transform()
            else: xy = ln.get_path().vertices; tr = ln.get_patch_transform() + ln.get_transform() if hasattr(ln, 'get_patch_transform') else ln.get_transform(); tr = ln.get_transform()
            if len(xy) == 0: continue
            if len(xy) > 1:                                                   # densify so a text between two vertices is still caught
                seg = np.linspace(0, 1, 12)[:, None, None]; xy = (xy[:-1][None] * (1 - seg) + xy[1:][None] * seg).reshape(-1, 2)
            try: P = tr.transform(xy)
            except Exception: continue
            if getattr(ln, 'get_clip_on', lambda: True)(): ab = ax.bbox; P = P[(P[:, 0] >= ab.x0) & (P[:, 0] <= ab.x1) & (P[:, 1] >= ab.y0) & (P[:, 1] <= ab.y1)]
            if len(P) == 0: continue
            for t, leg, bb in T:
                if leg is not None or t.axes is not ax: continue
                if getattr(t, '_labels_line', None) is ln or getattr(t, '_labels_line', None) == 'any': continue
                if t in ax.get_xticklabels() or t in ax.get_yticklabels() or t is ax.xaxis.label or t is ax.yaxis.label: continue
                inside = (P[:, 0] > bb.x0 + pad) & (P[:, 0] < bb.x1 - pad) & (P[:, 1] > bb.y0 + pad) & (P[:, 1] < bb.y1 - pad)
                if inside.any(): probs.append('text on a line/outline: %r' % t.get_text())
            for leg in ax.findobj(Legend):
                if leg.axes is not ax: continue
                lb = leg.get_window_extent(r)
                inside = (P[:, 0] > lb.x0 + pad) & (P[:, 0] < lb.x1 - pad) & (P[:, 1] > lb.y0 + pad) & (P[:, 1] < lb.y1 - pad)
                if inside.any(): probs.append('legend on a data line (%s)' % (ln.get_label() if not str(ln.get_label()).startswith('_') else 'unlabelled line'))
    probs = sorted(set(probs))
    for p in probs: print('FIGCHECK %s: %s' % (name, p))
    print('FIGCHECK %s: %s' % (name, 'clean' if not probs else '%d problem(s)' % len(probs)))
    return len(probs)
