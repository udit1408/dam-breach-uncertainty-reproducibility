"""Level-dependent cell storage ("subgrid" volume curves), as in HEC-RAS 2D cell volume-elevation tables.

The conserved quantity is w = V / A (volume per plan area). Each cell has a monotone curve w(H), H = depth above the
cell's lowest ground. The existing explicit step is run on the mean depth w with an effective bed b = z_low + H(w) - w, so
the water level b + w is the level the cell's own table gives and a face passes flow over the mean depth (a first version that ran the
step on H over the lowest ground let nearly empty cells give away more than they held, and failed on Chimanabai). Faces still use the step's own
geometry, not HEC's face tables.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass(frozen=True)
class SubgridCurves:
    """Piecewise-linear H(w) per cell, in the hinge form H(w) = sum_j s_j * clip(w - w_j, 0, dw_j) + s_top * max(w - w_top, 0)."""
    w_lo: Any        # (n, K)  segment start w_j
    dw: Any          # (n, K)  segment length (> 0)
    slope: Any       # (n, K)  dH/dw in the segment
    slope_top: Any   # (n,)    slope above the table (1.0: plain tank)
    w_top: Any       # (n,)

    def H_of_w(self, w: Any, xp: Any) -> Any:
        x = xp.maximum(w, 0.0)[:, None]
        seg = xp.clip(x - self.w_lo, 0.0, self.dw)
        return xp.sum(self.slope * seg, axis=1) + self.slope_top * xp.maximum(w - self.w_top, 0.0)

    def w_of_H(self, H: Any, xp: Any) -> Any:
        """Inverse (for initial conditions): piecewise-linear interpolation, host-side friendly."""
        raise NotImplementedError("use SubgridCurves.w_of_H_host")

    def w_of_H_host(self, H: np.ndarray) -> np.ndarray:
        w_lo, dw, slope = (np.asarray(a, np.float64) for a in (self.w_lo, self.dw, self.slope))
        Hseg = slope * dw
        H_lo = np.cumsum(Hseg, axis=1) - Hseg
        out = np.zeros(H.shape[0])
        for i in range(H.shape[0]):
            k = int(np.searchsorted(H_lo[i] + Hseg[i], H[i]))
            if k >= w_lo.shape[1]:
                out[i] = float(self.w_top[i]) + (H[i] - (H_lo[i, -1] + Hseg[i, -1])) / float(self.slope_top[i])
            else:
                out[i] = w_lo[i, k] + (H[i] - H_lo[i, k]) / slope[i, k]
        return out


def curves_from_tables(elev_tables: list[tuple[np.ndarray, np.ndarray]], z_low: np.ndarray, area: np.ndarray,
                       K: int = 24) -> SubgridCurves:
    """Build per-cell curves from (elevation, volume m3) tables (HEC 'Cells Volume Elevation'), cell area (m2) and lowest ground."""
    n = len(elev_tables)
    w_lo = np.zeros((n, K)); dw = np.ones((n, K)); slope = np.ones((n, K)); w_top = np.zeros(n)
    frac = (np.arange(K + 1) / K) ** 2                                  # nodes denser near the lowest ground
    for i, (E, V) in enumerate(elev_tables):
        E = np.asarray(E, np.float64); V = np.asarray(V, np.float64)
        if E.size < 2 or area[i] <= 0:
            continue
        Hn = np.maximum(E - z_low[i], 0.0); wn = V / area[i]
        Hq = frac * Hn[-1]; wq = np.interp(Hq, Hn, wn)
        wq = np.maximum.accumulate(wq); wq[1:] = np.maximum(wq[1:], wq[:-1] + 1e-9)    # strictly increasing
        w_lo[i] = wq[:-1]; dw[i] = np.diff(wq); slope[i] = np.diff(Hq) / dw[i]; w_top[i] = wq[-1]
    return SubgridCurves(w_lo.astype(np.float32), dw.astype(np.float32), slope.astype(np.float32),
                         np.ones(n, np.float32), w_top.astype(np.float32))


def to_backend(c: SubgridCurves, xp: Any) -> SubgridCurves:
    return SubgridCurves(xp.array(c.w_lo), xp.array(c.dw), xp.array(c.slope), xp.array(c.slope_top), xp.array(c.w_top))


def step_subgrid(state_w: Any, topology: Any, forcing: Any, timestep_s: float, curves: SubgridCurves, z_low: Any, xp: Any,
                 step_fn: Any, **kw):
    """One step on the subgrid storage (version 2).

    The step sees the conserved mean depth w = V/A as its depth (so a face passes flow over the cell's mean depth, and a
    nearly empty cell can never give away more than it holds) and an effective bed b = z_low + H(w) - w, so that the
    water level b + w equals the level the cell's own volume table gives. Mass is conserved exactly in w; nothing is clamped
    into existence. Returns (new state in w, level above z_low H(w'), diag).
    """
    from dataclasses import replace
    w = state_w.h_m
    b_eff = z_low + curves.H_of_w(w, xp) - w
    s1, diag = step_fn(state_w, replace(topology, bed_elevation_m=b_eff), forcing, timestep_s, **kw)
    return s1, curves.H_of_w(s1.h_m, xp), diag
