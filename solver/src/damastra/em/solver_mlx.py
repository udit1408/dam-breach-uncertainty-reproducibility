"""MLX (Metal GPU) explicit forward-backward stepper of the DamAstra EM scheme: the same equations as EMSolverRef(scheme='fb') on the whole mesh (no wet-region
restriction; dry cells and faces carry zero flow by construction).

State: cell WATER VOLUME Om (m3, float32) and face-normal velocity u (m/s). Volumes are updated directly from the fluxes, so mass is conserved to float32 rounding of Om;
the level z is looked up from the volume table when needed. All scatter operations use `.at[].add` (accumulating duplicates).
Face water level: 'depth' (default since 2026-12-01: HEC-RAS's reading, the upper cell's level reduced on steep drops, so that hazard classes match HEC-RAS), 'control' (physics rule: real water depth at the face and a critical-flow cap; exact on the known answers), 'max' (the earlier rule: higher cell with a critical-depth limit on the slope), friction depth = face-table hydraulic radius, Kramer-Stelling advection, donor-limited flux, normal-depth outflow on flagged boundary faces; closed otherwise.
"""
from __future__ import annotations
import numpy as np
import mlx.core as mx
from .mesh import PolyMesh, row_interp


def _interp(x, xp, fp):
    K = xp.shape[1]
    idx = mx.clip(mx.sum((x[:, None] >= xp).astype(mx.int32), axis=1) - 1, 0, K - 2)[:, None]
    x0 = mx.take_along_axis(xp, idx, 1)[:, 0]; x1 = mx.take_along_axis(xp, idx + 1, 1)[:, 0]
    f0 = mx.take_along_axis(fp, idx, 1)[:, 0]; f1 = mx.take_along_axis(fp, idx + 1, 1)[:, 0]
    up = x1 > x0
    t = mx.where(up, (x - x0) / mx.where(up, x1 - x0, 1.0), 0.0)
    return mx.where(x < xp[:, 0], fp[:, 0], f0 + t * (f1 - f0))


def _slope(x, xp, fp):
    K = xp.shape[1]
    idx = mx.clip(mx.sum((x[:, None] >= xp).astype(mx.int32), axis=1) - 1, 0, K - 2)[:, None]
    x0 = mx.take_along_axis(xp, idx, 1)[:, 0]; x1 = mx.take_along_axis(xp, idx + 1, 1)[:, 0]
    f0 = mx.take_along_axis(fp, idx, 1)[:, 0]; f1 = mx.take_along_axis(fp, idx + 1, 1)[:, 0]
    up = x1 > x0
    s = mx.where(up, (f1 - f0) / mx.where(up, x1 - x0, 1.0), 0.0)
    return mx.where(x < xp[:, 0], 0.0, s)


def _locate(x, xp):
    """Row-wise position of x in the table levels xp: (index of the lower point as a column, fraction, below-table flag, usable-segment flag).
    One search serves every column of the same table."""
    idx = mx.clip(mx.sum((x[:, None] >= xp).astype(mx.int32), axis=1) - 1, 0, xp.shape[1] - 2)[:, None]
    x0 = mx.take_along_axis(xp, idx, 1)[:, 0]; x1 = mx.take_along_axis(xp, idx + 1, 1)[:, 0]
    up = x1 > x0; dx = mx.where(up, x1 - x0, 1.0)
    return idx, mx.where(up, (x - x0) / dx, 0.0), x < xp[:, 0], up, dx


def _value(loc, fp):
    idx, t, below = loc[0], loc[1], loc[2]
    f0 = mx.take_along_axis(fp, idx, 1)[:, 0]; f1 = mx.take_along_axis(fp, idx + 1, 1)[:, 0]
    return mx.where(below, fp[:, 0], f0 + t * (f1 - f0))


class EMStepperMLX:
    def __init__(self, mesh: PolyMesh, normal_depth_faces=None, normal_depth_slope: float = 0.0, g: float = 9.80665, fric_depth: str = 'faceR', h_dry: float = 0.001, face_rule: str = 'depth', spill: float = 2.0 / 3.0,
                 sea_faces=None, sea_level=0.0):
        m = mesh; self.g = g; self.mesh = m; self.h_dry = h_dry; self.spill = spill; self.face_rule = face_rule; self.lower_depth = (0.981, -0.373, 0.30, 2.11); self.fric_depth = fric_depth       # 'mean' | 'max' | 'hybrid' (mean where both cells hold water, the wet side's depth at a dry front)
        f32 = mx.float32
        self.nc = m.nc
        ki = np.nonzero(m.fr >= 0)[0]; kb = np.nonzero(m.fr < 0)[0]
        self.ki, self.kb = ki, kb
        self.fl = mx.array(m.fl[ki].astype(np.int32)); self.fr = mx.array(m.fr[ki].astype(np.int32))
        self.nx = mx.array(m.nx[ki], dtype=f32); self.ny = mx.array(m.ny[ki], dtype=f32); self.dxn = mx.array(m.dxn[ki], dtype=f32)
        self.fz = mx.array(m.face_z[ki], dtype=f32); self.fA = mx.array(m.face_A[ki], dtype=f32); self.fn = mx.array(m.face_n[ki], dtype=f32)
        zt = np.maximum.accumulate(m.face_z[ki], axis=1); At = np.maximum.accumulate(m.face_A[ki], axis=1)
        M = np.concatenate([np.zeros((len(ki), 1)), np.cumsum(0.5 * (At[:, 1:] + At[:, :-1]) * np.diff(zt, axis=1), axis=1)], axis=1)
        self.fM = mx.array(M, dtype=f32)                                          # integral of the face area from its lowest point
        self.fAinv = mx.array(At + np.arange(At.shape[1])[None, :] * 1e-5, dtype=f32)
        Wt = np.where(np.diff(zt, axis=1) > 0, np.diff(At, axis=1) / np.where(np.diff(zt, axis=1) > 0, np.diff(zt, axis=1), 1.0), 0.0)
        Wt = np.maximum.accumulate(Wt, axis=1)                                     # wetted width of each table step; its increments = width of ground at each level
        self.fdW = mx.array(np.concatenate([Wt[:, :1], np.diff(Wt, axis=1), np.zeros((len(ki), 1))], axis=1), dtype=f32)
        self.fz0 = self.fz[:, 0]; self.fP = mx.array(m.face_P[ki], dtype=f32)
        self.cz = mx.array(m.cell_z, dtype=f32); self.cv = mx.array(m.cell_vol, dtype=f32); self.area = mx.array(m.area, dtype=f32)
        self.bottom = self.cz[:, 0]
        # inverse table: strictly increasing volumes
        cvm = np.maximum.accumulate(m.cell_vol, axis=1) + np.arange(m.cell_vol.shape[1])[None, :] * 1e-6
        self.cv_inv = mx.array(cvm, dtype=f32)
        # boundary faces (closed, or normal depth)
        self.bl = mx.array(m.fl[kb].astype(np.int32)); self.bnx = mx.array(m.nx[kb], dtype=f32); self.bny = mx.array(m.ny[kb], dtype=f32)
        self.bz = mx.array(m.face_z[kb], dtype=f32); self.bA = mx.array(m.face_A[kb], dtype=f32); self.bP = mx.array(m.face_P[kb], dtype=f32); self.bn = mx.array(m.face_n[kb], dtype=f32)
        nd = np.zeros(m.nf, bool)
        if normal_depth_faces is not None: nd[np.asarray(normal_depth_faces)] = True
        self.bnd = mx.array(nd[kb].astype(np.float32)); self.S_nd = normal_depth_slope
        self.sqS = mx.array(np.sqrt(np.asarray(normal_depth_slope, float)[kb]).astype(np.float32)) if np.ndim(normal_depth_slope) else float(normal_depth_slope) ** 0.5     # one slope, or one per face (several outlet lines)
        self.nbnd = int(nd[kb].sum())
        # sea faces (a fixed water level outside, e.g. mean sea level): Manning flow driven by the level difference between the cell and the sea, out or in,
        # capped so that no cell drains below the sea level and none is filled above it through the boundary: water at sea level stays exactly still.
        sf = np.zeros(m.nf, bool); zs = np.zeros(m.nf)
        if sea_faces is not None and len(sea_faces):
            sf[np.asarray(sea_faces)] = True; zs[np.asarray(sea_faces)] = np.asarray(sea_level, float) if np.ndim(sea_level) else float(sea_level)
        self.nsea = int(sf[kb].sum())
        if self.nsea:
            self.bsf = mx.array(sf[kb].astype(np.float32)); self.bzs = mx.array(zs[kb].astype(np.float32))
            self.bdx = mx.array(np.maximum(m.dxn[kb], 1.0).astype(np.float32))
            cells = np.unique(m.fl[kb][sf[kb]]); zc = np.full(m.nc, -1e9); np.maximum.at(zc, m.fl[kb][sf[kb]], zs[kb][sf[kb]])
            self.sea_cells = mx.array(cells.astype(np.int32)); self.sea_zc = mx.array(zc[cells].astype(np.float32))
            jb = np.nonzero(sf[kb])[0]; first = {}
            for j in jb: first.setdefault(int(m.fl[kb][j]), int(j))
            self.sea_face_of_cell = mx.array(np.array([first[int(c_)] for c_ in cells], np.int32))     # one sea face per sea cell: its level is the cell's sea level
            self.sea_cz = mx.array(m.cell_z[cells], dtype=f32); self.sea_cv = mx.array(m.cell_vol[cells], dtype=f32)
        mx.eval(self.fl, self.fr, self.cz, self.cv, self.cv_inv, self.fz, self.fA, self.bz)
        self._cstep = mx.compile(self._step)                     # built once; the mesh arrays are constants of the program

    def step(self, Om, u, dt: float, Q, zsea=None):
        return self._cstep(Om, u, mx.array(dt, dtype=mx.float32), Q, None, zsea)

    def _avg_level(self, zl, zr):
        """Face level for 'avg': the higher cell level; where the lower side is below the face's lowest point, the level whose face area equals the
        area averaged along a straight water line between the two cells (measured with cases/step_test, uneven faces)."""
        zu, zd = mx.maximum(zl, zr), mx.minimum(zl, zr)
        loc = _locate(zu, self.fz); i = loc[0]
        z_i = mx.take_along_axis(self.fz, i, 1)[:, 0]; A_i = mx.take_along_axis(self.fA, i, 1)[:, 0]; M_i = mx.take_along_axis(self.fM, i, 1)[:, 0]
        h = mx.maximum(zu - z_i, 0.0); A_u = _value(loc, self.fA)
        Mu = M_i + h * 0.5 * (A_i + A_u)
        Aeff = mx.where(zu > self.fz0, Mu, 0.0) / mx.maximum(zu - zd, 1e-9)
        locA = _locate(Aeff, self.fAinv)
        return mx.where(zd < self.fz0, _value(locA, self.fz), zu)

    def _depth_level(self, zl, zr):
        """Face level for 'depth' (HEC-RAS match): the face's lowest point plus min(H, Hb^2 / (2 drop)), with H the upper level above that lowest point, Hb the
        water depth of the upper cell (upper level above its bottom) and drop the level difference between the two cells. So the face carries the full upper
        level until the drop exceeds about half the depth, then less and less; one continuous rule, also when the lower level is above the lip. Measured from
        HEC-RAS 7.0.1's own cell water balance (Ingorala, 5-min output); the manual does not state it. Very uneven faces fit less well."""
        zu, zd = mx.maximum(zl, zr), mx.minimum(zl, zr)
        left = zl >= zr; zb = mx.where(left, self.bottom[self.fl], self.bottom[self.fr])
        H = mx.maximum(zu - self.fz0, 0.0); Hb = mx.maximum(zu - zb, 0.0)
        d = Hb * Hb / (2.0 * mx.maximum(zu - zd, 1e-9))
        if self.lower_depth is not None:
            # the receiving cell matters too: depth x 0.981 x (lower cell's water depth / H)^-0.373, so a shallow lower cell passes more and a deep one
            # less. Measured on HEC-RAS's saved Ingorala edges (error on withheld edges halved in 6 of 6 splits), confirmed on its step test and on
            # dams not used for the fit. Outside the measured range of the ratio (0.30-2.11) the nearest end value is used.
            k_, p_, lo_, hi_ = self.lower_depth
            hd = zd - mx.where(left, self.bottom[self.fr], self.bottom[self.fl])
            d = d * k_ * mx.power(mx.clip(hd / mx.maximum(H, 1e-6), lo_, hi_), p_)
        return self.fz0 + mx.minimum(H, d)

    def _control_level(self, zl, zr, hm):
        """Face level for 'control' (physics, the default): the face's lowest point plus the water depth really present at the face.
        That depth is the water depth above the face's lowest point averaged along the straight water line between the two cell centres: the mean of the two
        levels where the lower one is above the lowest point ((H + e) / 2), H^2 / (2 drop) where it is below. On sloping ground this turns the flat level of a
        cell into the depth of the sheet of water on it, so uniform flow runs at normal depth on gentle and steep slopes alike. It is never less than the mean
        water depth of the upper cell (volume / plan area) nor more than H: above a step with a level bed the face carries the full depth, and the
        critical-flow cap in _step is what limits it."""
        zu, zd = mx.maximum(zl, zr), mx.minimum(zl, zr); left = zl >= zr
        hup = mx.where(left, hm[self.fl], hm[self.fr])
        H = mx.maximum(zu - self.fz0, 0.0); e = zd - self.fz0
        line = mx.where(e >= 0, 0.5 * (H + e), H * H / (2.0 * mx.maximum(zu - zd, 1e-9)))
        return self.fz0 + mx.minimum(H, mx.maximum(line, hup))

    def _face_level(self, zl, zr, hm=None):
        if self.face_rule == 'control': return self._control_level(zl, zr, hm)
        if self.face_rule == 'depth': return self._depth_level(zl, zr)
        if self.face_rule == 'avg': return self._avg_level(zl, zr)
        if self.face_rule == 'max': return mx.maximum(zl, zr)
        return mx.where(mx.minimum(zl, zr) > self.fz0, 0.5 * (zl + zr), mx.maximum(zl, zr))

    def level_at(self, Om, cells):
        """Level in a few cells only (for connections), without looking up the whole mesh."""
        cvi, cz, v = self.cv_inv[cells], self.cz[cells], Om[cells]
        idx = mx.clip(mx.sum((v[:, None] >= cvi).astype(mx.int32), axis=1) - 1, 0, cvi.shape[1] - 2)[:, None]
        f0 = mx.take_along_axis(cvi, idx, 1)[:, 0]; f1 = mx.take_along_axis(cvi, idx + 1, 1)[:, 0]
        x0 = mx.take_along_axis(cz, idx, 1)[:, 0]; x1 = mx.take_along_axis(cz, idx + 1, 1)[:, 0]
        up = f1 > f0
        t = mx.where(up, (v - f0) / mx.where(up, f1 - f0, 1.0), 0.0)
        return mx.where(v <= cvi[:, 0], cz[:, 0], x0 + t * (x1 - x0))

    def level(self, Om):
        K = self.cv_inv.shape[1]
        idx = mx.clip(mx.sum((Om[:, None] >= self.cv_inv).astype(mx.int32), axis=1) - 1, 0, K - 2)[:, None]
        f0 = mx.take_along_axis(self.cv_inv, idx, 1)[:, 0]; f1 = mx.take_along_axis(self.cv_inv, idx + 1, 1)[:, 0]
        x0 = mx.take_along_axis(self.cz, idx, 1)[:, 0]; x1 = mx.take_along_axis(self.cz, idx + 1, 1)[:, 0]
        up = f1 > f0
        t = mx.where(up, (Om - f0) / mx.where(up, f1 - f0, 1.0), 0.0)
        return mx.where(Om <= self.cv_inv[:, 0], self.cz[:, 0], x0 + t * (x1 - x0))

    def boundary_speed(self, z):
        """Outflow speed (m/s) on every boundary face at cell levels z: normal-depth flow / face area on flagged faces, zero on closed ones."""
        zb = z[self.bl]; locb = _locate(zb, self.bz)
        Ab = mx.maximum(_value(locb, self.bA), 0.0); Pb = _value(locb, self.bP); nb = _value(locb, self.bn)
        Rb = mx.where(Pb > 0, Ab / mx.where(Pb > 0, Pb, 1.0), 0.0)
        ub = mx.where(Rb > 0, mx.power(mx.maximum(Rb, 1e-12), 2.0 / 3.0) / mx.maximum(nb, 1e-6), 0.0) * self.sqS
        return mx.where((self.bnd > 0) & (zb - self.bottom[self.bl] > self.h_dry), ub, 0.0)

    def volume_from_level(self, z):
        return _interp(mx.maximum(z, self.bottom), self.cz, self.cv)

    def flux(self, Om, u):
        """Face flows A*u (m3/s, left to right) at the current state, for output."""
        z = self.level(Om); zl, zr = z[self.fl], z[self.fr]
        zf = self._face_level(zl, zr, Om / mx.maximum(self.area, 1.0))
        return _interp(zf, self.fz, self.fA) * u

    def _step(self, Om, u, dt, Q, src=None, zsea=None):
        """src = (Qs, Vsx, Vsy): an optional momentum source: Qs (m3/s, >= 0) is the part of Q that enters each cell with velocity (Vsx, Vsy) (a jet from a breach); it
        joins the inflow momentum flux of the advection term like water arriving over a face. None: mass only (as before)."""
        g = self.g; nc = self.nc
        z = self.level(Om)
        zl, zr = z[self.fl], z[self.fr]
        zmax = mx.maximum(zl, zr)
        zf = self._face_level(zl, zr, Om / mx.maximum(self.area, 1.0))
        loc = _locate(zf, self.fz)
        A = _value(loc, self.fA); nman = _value(loc, self.fn)
        if self.fric_depth == 'faceR': P = _value(loc, self.fP); Rf = mx.where(P > 0, A / mx.where(P > 0, P, 1.0), 0.0)
        locc = _locate(z, self.cz); ic = locc[0]
        Aw = mx.where(locc[2] | ~locc[3], 0.0, (mx.take_along_axis(self.cv, ic + 1, 1)[:, 0] - mx.take_along_axis(self.cv, ic, 1)[:, 0]) / locc[4])
        h = mx.where(Aw > 1e-6, Om / mx.where(Aw > 1e-6, Aw, 1.0), 0.0)
        hl, hr = h[self.fl], h[self.fr]
        hbar = 0.5 * (hl + hr)                                          # advection depth: mean of the two cells' h = Omega / wetted area
        # friction depth: 'mean' = hbar, 'faceR' = hydraulic radius A / P of the face table, 'max' / 'hybrid' = cell-depth variants
        if self.fric_depth == 'faceR': hfr = Rf
        elif self.fric_depth == 'max': hfr = mx.maximum(hl, hr)
        elif self.fric_depth == 'hybrid': hfr = mx.where(mx.minimum(hl, hr) > 0.05, hbar, mx.maximum(hl, hr))
        else: hfr = hbar
        # boundary faces: area at the cell level; normal-depth outflow
        zb = z[self.bl]
        locb = _locate(zb, self.bz)
        Ab = mx.maximum(_value(locb, self.bA), 0.0)
        Pb = _value(locb, self.bP); nb = _value(locb, self.bn)
        Rb = mx.where(Pb > 0, Ab / mx.where(Pb > 0, Pb, 1.0), 0.0)
        Kb = mx.where(Rb > 0, Ab * mx.power(mx.maximum(Rb, 1e-12), 2.0 / 3.0) / mx.maximum(nb, 1e-6), 0.0)
        Qb = Kb * self.sqS * self.bnd
        ub = mx.where((self.bnd > 0) & (Ab > 0), Qb / mx.where(Ab > 0, Ab, 1.0), 0.0)
        if self.nsea:
            bzs = self.bzs if zsea is None else zsea                          # zsea: the sea level on every boundary face this step (a tide); else the fixed level
            sea_zc = self.sea_zc if zsea is None else bzs[self.sea_face_of_cell]
            zup = mx.maximum(zb, bzs); locs = _locate(zup, self.bz)       # the face carries the higher of the two levels (cell or sea)
            As = mx.maximum(_value(locs, self.bA), 0.0); Ps = _value(locs, self.bP); ns = _value(locs, self.bn)
            Rs = mx.where(Ps > 0, As / mx.where(Ps > 0, Ps, 1.0), 0.0)
            Ks = mx.where(Rs > 0, As * mx.power(mx.maximum(Rs, 1e-12), 2.0 / 3.0) / mx.maximum(ns, 1e-6), 0.0)
            dzs = zb - bzs
            Qs = Ks * mx.sqrt(mx.abs(dzs) / self.bdx)                            # Manning, driven by the level difference
            Hs = mx.maximum(zup - self.bz[:, 0], 0.0)                            # never more than critical flow through the face (q = (2/3)^1.5 sqrt(g) H^1.5 per width)
            Qs = mx.minimum(Qs, (2.0 / 3.0) ** 1.5 * g ** 0.5 * As * mx.sqrt(Hs)) * mx.sign(dzs) * self.bsf     # + out of the model, - in from the sea
            Qs = mx.where((dzs > 0) & (zb - self.bottom[self.bl] <= self.h_dry), 0.0, Qs)
            # volume caps per sea cell, BEFORE the flow enters the momentum: out no more than the water above the sea level, in no more than the room below it
            zr0 = mx.zeros((nc,), dtype=mx.float32)
            Vs = _interp(mx.maximum(sea_zc, self.sea_cz[:, 0]), self.sea_cz, self.sea_cv); Oc = Om[self.sea_cells]
            qo = zr0.at[self.bl].add(mx.maximum(Qs, 0.0))[self.sea_cells]; qi = zr0.at[self.bl].add(mx.maximum(-Qs, 0.0))[self.sea_cells]
            fo = mx.where(qo * dt > mx.maximum(Oc - Vs, 0.0), mx.maximum(Oc - Vs, 0.0) / mx.maximum(qo * dt, 1e-12), 1.0)
            fi = mx.where(qi * dt > mx.maximum(Vs - Oc, 0.0), mx.maximum(Vs - Oc, 0.0) / mx.maximum(qi * dt, 1e-12), 1.0)
            Fo = mx.ones((nc,), dtype=mx.float32).at[self.sea_cells].multiply(fo); Fi = mx.ones((nc,), dtype=mx.float32).at[self.sea_cells].multiply(fi)
            Qs = mx.where(Qs > 0, Qs * Fo[self.bl], Qs * Fi[self.bl])
            ub = ub + mx.where((self.bsf > 0) & (As > 0), Qs / mx.where(As > 0, As, 1.0), 0.0)
            Ab = mx.where(self.bsf > 0, As, Ab)                              # sea faces enter the velocity fit with their own area and (capped) flow
        # cell velocities (weighted least squares over interior and boundary faces)
        z0 = mx.zeros((nc,), dtype=mx.float32)
        w = A; nx, ny = self.nx, self.ny
        a11 = z0.at[self.fl].add(w * nx * nx).at[self.fr].add(w * nx * nx).at[self.bl].add(Ab * self.bnx * self.bnx)
        a22 = z0.at[self.fl].add(w * ny * ny).at[self.fr].add(w * ny * ny).at[self.bl].add(Ab * self.bny * self.bny)
        a12 = z0.at[self.fl].add(w * nx * ny).at[self.fr].add(w * nx * ny).at[self.bl].add(Ab * self.bnx * self.bny)
        b1 = z0.at[self.fl].add(w * nx * u).at[self.fr].add(w * nx * u).at[self.bl].add(Ab * self.bnx * ub)
        b2 = z0.at[self.fl].add(w * ny * u).at[self.fr].add(w * ny * u).at[self.bl].add(Ab * self.bny * ub)
        det = a11 * a22 - a12 * a12
        ok = det > 1e-9 * mx.maximum(a11 * a22, 1e-30)
        d = mx.where(ok, det, 1.0)
        # singular (all wet faces parallel): minimum-norm solution V = M b / tr(M)^2 (rank one, M^+ = M / tr^2) keeps the component the faces DO fix, instead of zeroing both
        tr = a11 + a22; trs = mx.where(tr > 1e-30, tr * tr, 1.0)
        Vx = mx.where(ok, (a22 * b1 - a12 * b2) / d, (a11 * b1 + a12 * b2) / trs); Vy = mx.where(ok, (a11 * b2 - a12 * b1) / d, (a12 * b1 + a22 * b2) / trs)
        # friction acts with the FULL speed at the face: normal component u and the tangential one from the two cell velocities
        ut = 0.5 * ((Vx[self.fl] + Vx[self.fr]) * (-self.ny) + (Vy[self.fl] + Vy[self.fr]) * self.nx)
        speed = mx.sqrt(u * u + ut * ut)
        # a barely wet face has very strong friction, never none: the friction depth is floored at h_dry
        cf = g * nman * nman * speed / mx.power(mx.maximum(hfr, max(self.h_dry, 1e-4)), 4.0 / 3.0)
        Qk = A * u
        upc = mx.where(u >= 0, self.fl, self.fr)
        VuX, VuY = Vx[upc], Vy[upc]
        QmL = mx.minimum(Qk, 0.0); QmR = mx.minimum(-Qk, 0.0)
        S = z0.at[self.fl].add(QmL).at[self.fr].add(QmR)
        Mx = z0.at[self.fl].add(QmL * VuX).at[self.fr].add(QmR * VuX)
        My = z0.at[self.fl].add(QmL * VuY).at[self.fr].add(QmR * VuY)
        if src is not None:
            Qs, Vsx, Vsy = src; S = S - Qs; Mx = Mx - Qs * Vsx; My = My - Qs * Vsy
        den = mx.maximum(hbar, 1e-3)
        AL = self.area[self.fl]; AR = self.area[self.fr]
        Ae = 0.5 * (Mx[self.fl] * nx + My[self.fl] * ny) / (den * AL) + 0.5 * (Mx[self.fr] * nx + My[self.fr] * ny) / (den * AR)
        Ai = -0.5 * S[self.fl] / (den * AL) - 0.5 * S[self.fr] / (den * AR)
        wet = (A > 0) & (hbar > 1e-4)
        Ae = mx.where(wet, Ae, 0.0); Ai = mx.where(wet, Ai, 0.0)
        if self.face_rule in ('control', 'depth', 'avg'): dz = zr - zl                 # HEC-RAS keeps the two-point slope on a drop
        else:
            # water spilling over a face passes through critical depth on the lip: neither level counts below lip + 2/3 of the head over the lip
            lim = self.fz0 + self.spill * mx.maximum(zmax - self.fz0, 0.0)
            dz = mx.maximum(zr, lim) - mx.maximum(zl, lim)
        unew = mx.where(A > 0, (u - dt * Ae - dt * g * dz / self.dxn) / (1.0 + dt * (cf + Ai)), 0.0)
        if self.h_dry > 0: unew = mx.where(mx.where(unew >= 0, hl, hr) > self.h_dry, unew, 0.0)      # a cell shallower than h_dry gives no water
        if self.face_rule == 'control':
            # where water falls off a lip (the lower level is below the face's lowest point) the face passes no more than critical flow for the total head
            # arriving at it (level of the upper cell + its velocity head), summed over the face's ground profile: q = (2/3)^1.5 sqrt(g) E^1.5 per unit
            # width. This is the weir / free-overfall control. On a bed without a lip the equations pass through critical flow by themselves (exact
            # dam-break solutions, tests/em/test_em_dambreak.py), and a cap there holds the water back.
            up2 = mx.where(unew >= 0, self.fl, self.fr); E = zmax + (Vx[up2] * Vx[up2] + Vy[up2] * Vy[up2]) / (2.0 * g)
            qcap = (2.0 / 3.0) ** 1.5 * g ** 0.5 * mx.sum(self.fdW * mx.power(mx.maximum(E[:, None] - self.fz, 0.0), 1.5), axis=1)
            ucap = mx.where(A > 0, qcap / mx.where(A > 0, A, 1.0), 0.0)
            unew = mx.where(mx.minimum(zl, zr) < self.fz0, mx.clip(unew, -ucap, ucap), unew)
        flux = A * unew
        # donor limiter and volume update
        donor = mx.where(flux >= 0, self.fl, self.fr)
        out = z0.at[donor].add(dt * mx.abs(flux)).at[self.bl].add(dt * Qb)
        if self.nsea: out = out.at[self.bl].add(dt * mx.maximum(Qs, 0.0))     # water leaving to the sea counts in what a cell can give
        avail = Om + dt * Q
        fac = mx.where(out > avail, mx.where(out > 0, avail / mx.where(out > 0, out, 1.0), 0.0), 1.0)
        lim = mx.where(flux >= 0, fac[self.fl], fac[self.fr])
        flux = flux * lim; unew = unew * lim                              # the velocity kept is the one that actually moved the water (was the unlimited one)
        Qb = Qb * fac[self.bl]
        if self.nsea:
            Qs = mx.where(Qs > 0, Qs * fac[self.bl], Qs)                    # the cell's own limit on what it can give this step
            Qb = Qb + Qs
        Om_new = Om + dt * Q
        Om_new = Om_new.at[self.fl].add(-dt * flux).at[self.fr].add(dt * flux).at[self.bl].add(-dt * Qb)
        return mx.maximum(Om_new, 0.0), unew, Qb.sum(), z
