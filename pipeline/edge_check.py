"""Is the flood held by the edge of the model rather than by the terrain? SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar.
A model area's edge is a wall except along its outlet lines. Where the flood reaches the edge and the ground just outside is LOWER than the water
standing inside, real water would flow on; in the model it piles up and runs along the wall (Jaspara-Mandava, 2026-12-04: 6.9 km of edge on
coastal flats at -8 m held water 2.2 m deep and drew a false high-hazard band). Found nowhere by the earlier checks: the outlet lay on its line
and water left through it.

held_by_edge(outline, outlets, xc, yc, real, wmax, zmin, terrain, cell, lines=(dam line, other connections))  -> after a run: stretches where the maximum water level stands above
    the ground just outside the edge (depth > 0.3 m and level > outside ground + 0.1 m), as polylines with their length.
low_edges(outline, outlets, terrain, cell, level)  -> before a run, from the terrain only: stretches of closed edge whose ground inside and outside
    both lie below LEVEL (e.g. the lowest ground at the outlet + 2 m): where a flood reaching them would be held by the wall.
Edges facing the reservoir (outside point in the storage-area outline, `reservoir=`) are left out: the embankment holds the water there.
The dam line and other connection lines are open edges too (water crosses them), so they are left out like the outlets.
Only numpy, matplotlib and damastra.meshbuild: usable from any checkout."""
import numpy as np


def _walk(outline, step):
    from damastra.meshbuild import _closed
    o = _closed(np.asarray(outline, float)); seg = np.diff(o, axis=0); L = np.hypot(*seg.T); keep = L > 1e-9; o0, seg, L = o[:-1][keep], seg[keep], L[keep]
    s = np.concatenate([[0.0], np.cumsum(L)]); d = np.arange(0.5 * step, s[-1], step); i = np.searchsorted(s, d, side='right') - 1
    p = o0[i] + ((d - s[i]) / L[i])[:, None] * seg[i]; n = np.column_stack([-seg[i, 1], seg[i, 0]]) / L[i][:, None]
    from matplotlib.path import Path as MP
    inside = MP(o).contains_points(p + 1.0 * n); n[inside] *= -1.0           # n points OUT of the area
    return p, n, d


def _closed_edge(p, outlets, cell):
    from damastra.meshbuild import distance_to_line
    near = np.zeros(len(p), bool)
    for ol in outlets:
        if len(ol) >= 2: near |= distance_to_line(p, np.asarray(ol, float))[0] < 1.5 * cell
    return ~near


def _faces_reservoir(p, n, cell, reservoir):
    """Edge points whose outside lies in (or within 2 cells of) the reservoir's storage-area outline: there the dam embankment, often missing from
    the DEM, holds the water, not the model's edge (found on the first survey: stretches 0.2-0.7 km from the dam on six dams)."""
    if reservoir is None or len(reservoir) < 3: return np.zeros(len(p), bool)
    from matplotlib.path import Path as MP
    from damastra.meshbuild import _closed, distance_to_line
    r = _closed(np.asarray(reservoir, float)); q = p + cell * n
    return MP(r).contains_points(q) | (distance_to_line(q, r)[0] < 2 * cell)


def _stretches(p, flag, step):
    """Runs of flagged points -> list of (polyline, length m)."""
    out = []; i = 0
    while i < len(flag):
        if flag[i]:
            j = i
            while j + 1 < len(flag) and flag[j + 1]: j += 1
            out.append((p[i:j + 1], (j - i + 1) * step)); i = j + 1
        else: i += 1
    return out


def held_by_edge(outline, outlets, xc, yc, real, wmax, zmin, terrain, cell, step=None, lines=(), reservoir=None):
    from scipy.spatial import cKDTree
    from damastra.meshbuild import Raster
    step = step or 0.5 * cell; p, n, d = _walk(outline, step); closed = _closed_edge(p, list(outlets) + list(lines), cell)
    dem = Raster(terrain, bilinear=True); zo = dem.sample(p[:, 0] + cell * n[:, 0], p[:, 1] + cell * n[:, 1])
    idx = np.flatnonzero(real); k = idx[cKDTree(np.column_stack([xc, yc])[idx]).query(p - 0.5 * cell * n)[1]]
    wl = wmax[k]; dep = wl - zmin[k]
    flag = closed & np.isfinite(zo) & (dep > 0.3) & (wl > zo + 0.1) & ~_faces_reservoir(p, n, cell, reservoir)
    st = _stretches(p, flag, step); L = float(flag.sum() * step)
    return dict(length_m=L, stretches=st, perimeter_m=float(len(p) * step), max_depth=float(dep[flag].max()) if flag.any() else 0.0,
                median_excess=float(np.median((wl - zo)[flag])) if flag.any() else 0.0)


def low_edges(outline, outlets, terrain, cell, level, step=None, lines=(), reservoir=None):
    from damastra.meshbuild import Raster
    step = step or 0.5 * cell; p, n, d = _walk(outline, step); closed = _closed_edge(p, list(outlets) + list(lines), cell); dem = Raster(terrain, bilinear=True)
    zi = dem.sample(p[:, 0] - cell * n[:, 0], p[:, 1] - cell * n[:, 1]); zo = dem.sample(p[:, 0] + cell * n[:, 0], p[:, 1] + cell * n[:, 1])
    flag = closed & np.isfinite(zi) & np.isfinite(zo) & (zi < level) & (zo < level) & ~_faces_reservoir(p, n, cell, reservoir)
    return dict(length_m=float(flag.sum() * step), stretches=_stretches(p, flag, step), perimeter_m=float(len(p) * step))
