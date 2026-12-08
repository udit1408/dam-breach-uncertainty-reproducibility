"""Two-way submerged broad-crested weir between a reservoir level and 2D cells (HEC-RAS SA/2D connection without breach).

    Q = C * L * Hup^1.5 * f(Hdn / Hup),   Hup = max(zres, zcell) - crest,  Hdn = max(min(zres, zcell) - crest, 0);  positive = reservoir -> cell
The submergence factor f is NOT from a published table: its points between 0.92 and 0.96 are read from HEC-RAS 7.0.1 output (Chimanabai ground bar,
flow / (C L H^1.5) at the 30-min samples); f = 1 below 0.75 and 0 at 1.0 are the physical ends, linear between. Verify on a second dam.
The exchange is capped so one step cannot carry the cell past the reservoir level (keeps the drowned regime stable)."""
import mlx.core as mx
from ..breach.engine import OGEE_HEAD, OGEE_COEF, OGEE_SUB_S, OGEE_SUB_F

SUB_S = (0.0, 0.75, 0.92, 0.93, 0.94, 0.96, 1.0)
SUB_F = (1.0, 1.0, 0.637, 0.613, 0.587, 0.539, 0.0)


def submergence_factor(s):
    f = mx.full(s.shape, SUB_F[-1])
    for i in range(len(SUB_S) - 1):
        s0, s1, f0, f1 = SUB_S[i], SUB_S[i + 1], SUB_F[i], SUB_F[i + 1]
        f = mx.where((s >= s0) & (s < s1), f0 + (f1 - f0) * (s - s0) / (s1 - s0), f)
    return f


def _table(x, xs, ys):
    f = mx.where(x < xs[0], ys[0], ys[-1])
    for i in range(len(xs) - 1):
        f = mx.where((x >= xs[i]) & (x < xs[i + 1]), ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i]), f)
    return f


def weir_exchange(zres, zcell, crest, C, length, cell_area, dt, relax=0.25, design_head=None):
    """Flow (m3/s) per segment, positive from the reservoir into the cell."""
    hr = zres - crest; hc = zcell - crest
    hup = mx.maximum(mx.maximum(hr, hc), 0.0); hdn = mx.maximum(mx.minimum(hr, hc), 0.0)
    s = mx.where(hup > 1e-4, hdn / mx.maximum(hup, 1e-4), 0.0)
    if design_head is None:
        q = C * length * hup * mx.sqrt(hup) * submergence_factor(s)
    else:                                     # ogee crest: coefficient follows the head, tail water by the measured ogee table
        q = C * length * hup * mx.sqrt(hup) * _table(hup / design_head, OGEE_HEAD, OGEE_COEF) * _table(s, OGEE_SUB_S, OGEE_SUB_F)
    # the head difference that can drive flow: levels above the crest only
    dz = mx.maximum(hr, 0.0) - mx.maximum(hc, 0.0)
    q = mx.minimum(q, relax * cell_area * mx.abs(dz) / dt)
    return mx.where(dz >= 0, q, -q)
