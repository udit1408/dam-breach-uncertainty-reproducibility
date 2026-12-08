"""NumPy reference of the HEC-RAS 2D SWE-EM scheme (staggered, theta-implicit, subgrid tables), restricted to the wet region.

Unknowns: cell water surface z (nc), face-normal velocity u (nf). Equations (Hydraulic Reference Manual v6.6, eqs. 178-187, 200-208):

    [Omega(z^{n+1}) - Omega^n] / dt + sum_k s_ik A_k u_k^{n+theta} = Q_i
    u_k^{n+1} = ( u_k^n - dt A_e,k - dt g (z_R^{n+theta} - z_L^{n+theta}) / dxN_k ) / (1 + dt (c_f,k + A_i,k))
    c_f = g n^2 |u^n| / R^{4/3};  z^{n+theta} = (1-theta) z^n + theta z^{n+1};  A_k, R_k, n_k from the face tables at the face water surface;
    A_e, A_i = Kramer-Stelling momentum-conservative advection (explicit and implicit parts), upwind cell velocities from weighted least squares.

Solved as F(Z) = 0 by Newton (Jacobian diag(A_wet) + Psi, Psi the face-coupling Laplacian) with a backtracking line search. Only the wet cells plus three rings
of neighbours are solved each step (a front cannot move further in one step at CFL <= 1); the rest stay as they are. Boundary faces are closed (u = 0) or
normal depth (outflow Q = K sqrt(S)). Sources enter as cell inflows Q_i (m3/s).

ASSUMPTIONS not stated in the manual: face water surface = the higher of the two cell levels; equal centre-to-face distances in the advection weights.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from .mesh import PolyMesh, row_interp, row_slope, row_inverse


class EMSolverRef:
    def __init__(self, mesh: PolyMesh, theta: float = 1.0, g: float = 9.80665, normal_depth_faces=None, normal_depth_slope: float = 0.0,
                 newton_tol: float = 1e-3, max_newton: int = 30, volume_tol_m3: float = 5e-2, advection: bool = True, rings: int = 3, scheme: str = 'implicit', face_level: str = 'max', friction: str = 'faceR'):
        self.m = mesh; self.theta = theta; self.g = g; self.tol = newton_tol; self.max_newton = max_newton; self.vol_tol = volume_tol_m3
        self.advection = advection; self.rings = rings; self.scheme = scheme; self.face_level = face_level   # 'mean' (fits HEC-RAS's own flood state) | 'max' (donor)
        self.friction = friction       # 'faceR' (default): c_f = g n^2 |V| / R^(4/3), R = face-table hydraulic radius, face level = higher cell (manual; best fit to HEC-RAS's state) | 'hbar': mean cell depth
        self.interior = np.nonzero(mesh.fr >= 0)[0]
        self.bnd = np.nonzero(mesh.fr < 0)[0]
        nd = np.zeros(mesh.nf, bool)
        if normal_depth_faces is not None: nd[np.asarray(normal_depth_faces)] = True
        self.nd = nd; self.S_nd = normal_depth_slope
        self.cell_bottom = mesh.cell_z[:, 0].copy()
        self.z = self.cell_bottom.copy(); self.u = np.zeros(mesh.nf)
        self.last_newton = 0; self.last_active_cells = 0

    # ------------------------------------------------------------------ active region
    def _active(self, Q):
        m = self.m
        vol = row_interp(self.z, m.cell_z, m.cell_vol)
        act = (vol > 0.01) | (Q > 0)                                       # holds water (or is fed)
        # a normal-depth boundary cell is active when wet (already covered); dilate
        k = self.interior
        for _ in range(self.rings):
            # accumulate over ALL faces of a cell (fancy-index |= keeps only the last duplicate, which dropped neighbours on real meshes)
            cnt = np.bincount(m.fl[k], weights=act[m.fr[k]].astype(float), minlength=m.nc) + np.bincount(m.fr[k], weights=act[m.fl[k]].astype(float), minlength=m.nc)
            act = act | (cnt > 0)
        return act

    def _zf(self, zl, zr, kf):
        mx = np.maximum(zl, zr)
        if self.face_level == 'max': return mx
        mean = 0.5 * (zl + zr)
        if self.face_level == 'mean': return mean
        # hybrid: the average where both cells are above the face's lowest point; the wet side's level otherwise (dry front)
        return np.where(np.minimum(zl, zr) > self.m.face_z[kf, 0], mean, mx)

    # ------------------------------------------------------------------ pieces (all on local index spaces)
    def _drop(self, z, L, R, kf):
        """Water-level difference that drives a face. Water spilling over its lip passes through critical depth, so neither level counts below
        lip + 2/3 of the head over the lip."""
        z0 = self.m.face_z[kf, 0]
        lim = z0 + (2.0 / 3.0) * np.maximum(np.maximum(z[L], z[R]) - z0, 0.0)
        return np.maximum(z[R], lim) - np.maximum(z[L], lim)

    def _face_state(self, kf, z_th_l, L, R, u_n, ia=None, ut=None):
        m = self.m
        zf = self._zf(z_th_l[L], z_th_l[R], kf)
        zt, At, Pt, nt = m.face_z[kf], m.face_A[kf], m.face_P[kf], m.face_n[kf]
        A = row_interp(zf, zt, At); P = row_interp(zf, zt, Pt); n = row_interp(zf, zt, nt)
        Rh = np.where(P > 0, A / np.where(P > 0, P, 1.0), 0.0)
        if self.friction == 'hbar' and ia is not None:
            cz, cv = m.cell_z[ia], m.cell_vol[ia]
            Om = row_interp(z_th_l, cz, cv); Aw = row_slope(z_th_l, cz, cv)
            h = np.where(Aw > 1e-6, Om / np.where(Aw > 1e-6, Aw, 1.0), 0.0)
            Rh = 0.5 * (h[L] + h[R])
        cf = np.where(Rh > 1e-6, self.g * n ** 2 * (np.abs(u_n) if ut is None else np.hypot(u_n, ut)) / np.maximum(Rh, 1e-6) ** (4.0 / 3.0), 0.0)
        return A, Rh, cf

    def _boundary(self, kb, zl_of_face):
        """Normal-depth outflow at boundary faces kb (global ids) given the water surface of their cell."""
        m = self.m
        zt, At, Pt, nt = m.face_z[kb], m.face_A[kb], m.face_P[kb], m.face_n[kb]
        A = row_interp(zl_of_face, zt, At); P = row_interp(zl_of_face, zt, Pt); n = row_interp(zl_of_face, zt, nt)
        Rh = np.where(P > 0, A / np.where(P > 0, P, 1.0), 0.0)
        K = np.where(Rh > 0, A * Rh ** (2.0 / 3.0) / np.maximum(n, 1e-6), 0.0)
        return A, K * np.sqrt(self.S_nd)

    def _advection(self, zn_l, un_k, kf, L, R, ia, nloc, kb, Lb):
        """Kramer-Stelling momentum-conservative advection at the active interior faces: explicit part A_e and implicit part A_i."""
        m = self.m
        zf = self._zf(zn_l[L], zn_l[R], kf)
        zt, At = m.face_z[kf], m.face_A[kf]
        Ak = row_interp(zf, zt, At)
        # boundary faces of active cells enter the cell-velocity fit (closed: u = 0; normal depth: outflow velocity)
        Ab, Qb = self._boundary(kb, zn_l[Lb]) if kb.size else (np.zeros(0), np.zeros(0))
        ub = np.where(self.nd[kb] & (Ab > 0), Qb / np.where(Ab > 0, Ab, 1.0), 0.0) if kb.size else np.zeros(0)
        Ab = np.where(Ab > 0, Ab, 0.0)
        # weighted least squares cell velocity (eq. 176), weights = face areas
        a11 = np.zeros(nloc); a22 = np.zeros(nloc); a12 = np.zeros(nloc); b1 = np.zeros(nloc); b2 = np.zeros(nloc)
        def acc(cells, w, nx, ny, un):
            np.add.at(a11, cells, w * nx * nx); np.add.at(a22, cells, w * ny * ny); np.add.at(a12, cells, w * nx * ny)
            np.add.at(b1, cells, w * nx * un); np.add.at(b2, cells, w * ny * un)
        acc(L, Ak, m.nx[kf], m.ny[kf], un_k); acc(R, Ak, m.nx[kf], m.ny[kf], un_k)
        if kb.size: acc(Lb, Ab, m.nx[kb], m.ny[kb], ub)
        det = a11 * a22 - a12 ** 2
        ok = det > 1e-9 * np.maximum(a11 * a22, 1e-30)
        d = np.where(ok, det, 1.0)
        Vx = np.where(ok, (a22 * b1 - a12 * b2) / d, 0.0); Vy = np.where(ok, (a11 * b2 - a12 * b1) / d, 0.0)
        ut = 0.5 * ((Vx[L] + Vx[R]) * (-m.ny[kf]) + (Vy[L] + Vy[R]) * m.nx[kf])           # tangential velocity at the face, for friction
        Qk = Ak * un_k
        up = np.where(un_k >= 0, L, R)
        VuX, VuY = Vx[up], Vy[up]
        QmL = np.minimum(Qk, 0.0); QmR = np.minimum(-Qk, 0.0)               # inflow into the left / right cell through the face
        S = np.zeros(nloc); Mx = np.zeros(nloc); My = np.zeros(nloc)
        np.add.at(S, L, QmL); np.add.at(S, R, QmR)
        np.add.at(Mx, L, QmL * VuX); np.add.at(Mx, R, QmR * VuX)
        np.add.at(My, L, QmL * VuY); np.add.at(My, R, QmR * VuY)
        cz, cv = m.cell_z[ia], m.cell_vol[ia]
        Om = row_interp(zn_l, cz, cv); Aw = row_slope(zn_l, cz, cv)
        h = np.where(Aw > 1e-6, Om / np.where(Aw > 1e-6, Aw, 1.0), 0.0)     # h_i = Omega_i / A_i^W (manual)
        hbar = 0.5 * (h[L] + h[R])
        den = np.maximum(hbar, 1e-3)
        AL = m.area[ia][L]; AR = m.area[ia][R]                               # cell HORIZONTAL (plan) areas as the manual defines A_L, A_R
        Ae = 0.5 * (Mx[L] * m.nx[kf] + My[L] * m.ny[kf]) / (den * AL) + 0.5 * (Mx[R] * m.nx[kf] + My[R] * m.ny[kf]) / (den * AR)
        Ai = -0.5 * S[L] / (den * AL) - 0.5 * S[R] / (den * AR)
        wet = (Ak > 0) & (hbar > 1e-4)
        return np.where(wet, Ae, 0.0), np.where(wet, Ai, 0.0), ut

    # ------------------------------------------------------------------ one time step
    def step(self, dt: float, Q_cell: np.ndarray | None = None):
        if self.scheme == 'fb':
            return self._step_fb(dt, Q_cell)
        m = self.m; th = self.theta; g = self.g
        Qall = np.zeros(m.nc) if Q_cell is None else Q_cell
        act = self._active(Qall)
        ia = np.nonzero(act)[0]; nloc = ia.size; self.last_active_cells = nloc
        pos = -np.ones(m.nc, int); pos[ia] = np.arange(nloc)
        both = act[m.fl[self.interior]] & act[m.fr[self.interior]]
        kf = self.interior[both]; L = pos[m.fl[kf]]; R = pos[m.fr[kf]]
        kb = self.bnd[act[m.fl[self.bnd]]]; Lb = pos[m.fl[kb]]
        kbn = kb[self.nd[kb]]; Lbn = pos[m.fl[kbn]]
        cz, cv = m.cell_z[ia], m.cell_vol[ia]
        bottom = self.cell_bottom[ia]
        zn = self.z[ia].copy(); un = self.u[kf].copy(); Q = Qall[ia]
        Om_n = row_interp(zn, cz, cv)
        if self.advection:
            Ae, Ai, ut = self._advection(zn, un, kf, L, R, ia, nloc, kb, Lb)
        else:
            Ae = np.zeros(kf.size); Ai = np.zeros(kf.size)
            ut = self._advection(zn, un, kf, L, R, ia, nloc, kb, Lb)[2]

        def evaluate(Zc):
            z_th = (1 - th) * zn + th * Zc
            A, Rh, cf = self._face_state(kf, z_th, L, R, un, ia, ut)
            cf = cf + Ai
            Gp = dt * g / ((1 + dt * cf) * m.dxn[kf])
            wet = A > 0
            Fk = (un - dt * Ae) / (1 + dt * cf)
            unew = np.where(wet, -Gp * self._drop(z_th, L, R, kf) + Fk, 0.0)
            utheta = th * unew + (1 - th) * un
            flux = A * utheta
            res = row_interp(Zc, cz, cv) - Om_n
            np.add.at(res, L, dt * flux); np.add.at(res, R, -dt * flux)
            if kbn.size:
                _, Qb = self._boundary(kbn, Zc[Lbn]); np.add.at(res, Lbn, dt * Qb)
            res -= dt * Q
            return res, A, Gp, wet, unew, utheta, z_th

        Z = zn.copy()
        res, A, Gp, wet, unew, utheta, z_th = evaluate(Z)
        it = 0
        for it in range(self.max_newton):
            ck = np.where(wet, th ** 2 * dt * A * Gp, 0.0)
            diag = row_slope(Z, cz, cv)
            np.add.at(diag, L, ck); np.add.at(diag, R, ck)
            # d(flux)/dz through the face area: A(z_face) with z_face = the higher (donor) cell level; d A / dz = face width
            zfc = self._zf(z_th[L], z_th[R], kf); Wd = row_slope(zfc, m.face_z[kf], m.face_A[kf])
            cA = dt * Wd * th * utheta
            if self.face_level in ('max', 'hybrid'):
                donor = np.where(z_th[L] >= z_th[R], L, R)
                rows = np.concatenate([L, R, L, R]); cols = np.concatenate([R, L, donor, donor]); vals = np.concatenate([-ck, -ck, cA, -cA])
            else:                                                          # mean: each cell carries half of d(area)/dz
                rows = np.concatenate([L, R, L, L, R, R]); cols = np.concatenate([R, L, L, R, L, R])
                vals = np.concatenate([-ck, -ck, 0.5 * cA, 0.5 * cA, -0.5 * cA, -0.5 * cA])
            Jm = sp.coo_matrix((vals, (rows, cols)), shape=(nloc, nloc)).tocsr()
            J = Jm + sp.diags(diag)
            active = diag > 1e-9
            dZ = np.zeros(nloc)
            if active.any():
                idx = np.nonzero(active)[0]
                dZ[idx] = spla.spsolve(J[idx][:, idx].tocsc(), -res[idx])
            if np.max(np.abs(dZ)) < self.tol and np.max(np.abs(res[active])) < self.vol_tol:
                break
            r0 = float(np.sqrt(np.sum(res[active] ** 2))); alpha = 1.0
            for _ in range(8):
                Zt = np.maximum(Z + alpha * dZ, bottom)
                rt, At, Gt, wt, ut, uth, zth = evaluate(Zt)
                if float(np.sqrt(np.sum(rt[active] ** 2))) < r0 * (1.0 - 1e-4 * alpha) or alpha < 0.02:
                    break
                alpha *= 0.5
            Z, res, A, Gp, wet, unew, utheta, z_th = Zt, rt, At, Gt, wt, ut, uth, zth
        self.last_newton = it + 1
        unew = evaluate(Z)[4]
        self.z[ia] = Z
        self.u[:] = 0.0; self.u[kf] = unew
        return self.z, self.u

    def _step_fb(self, dt, Q_cell):
        """Explicit forward-backward step on the same spatial scheme: u^{n+1} from the old levels, then volumes from u^{n+1}.
        No matrix solve. Stable for c dt / dx <~ 1 (about 3-4 s on 60 m cells with a 10 m deep reservoir front). Outflow from a cell is limited
        to the volume it holds, so nothing goes negative and mass is conserved exactly."""
        m = self.m; g = self.g
        Qall = np.zeros(m.nc) if Q_cell is None else Q_cell
        act = self._active(Qall)
        ia = np.nonzero(act)[0]; nloc = ia.size; self.last_active_cells = nloc
        pos = -np.ones(m.nc, int); pos[ia] = np.arange(nloc)
        both = act[m.fl[self.interior]] & act[m.fr[self.interior]]
        kf = self.interior[both]; L = pos[m.fl[kf]]; R = pos[m.fr[kf]]
        kb = self.bnd[act[m.fl[self.bnd]]]; Lb = pos[m.fl[kb]]
        kbn = kb[self.nd[kb]]; Lbn = pos[m.fl[kbn]]
        cz, cv = m.cell_z[ia], m.cell_vol[ia]
        zn = self.z[ia].copy(); un = self.u[kf].copy(); Q = Qall[ia]
        Om_n = row_interp(zn, cz, cv)
        if self.advection:
            Ae, Ai, ut = self._advection(zn, un, kf, L, R, ia, nloc, kb, Lb)
        else:
            Ae = np.zeros(kf.size); Ai = np.zeros(kf.size)
            ut = self._advection(zn, un, kf, L, R, ia, nloc, kb, Lb)[2]
        A, Rh, cf = self._face_state(kf, zn, L, R, un, ia, ut)
        cf = cf + Ai
        wet = A > 0
        unew = np.where(wet, (un - dt * Ae - dt * g * self._drop(zn, L, R, kf) / m.dxn[kf]) / (1 + dt * cf), 0.0)
        flux = A * unew                                                  # m3/s from L to R, with the new velocity
        Qb = np.zeros(0)
        if kbn.size:
            _, Qb = self._boundary(kbn, zn[Lbn])
        # donor limiter: a cell cannot give away more than it holds
        out = np.zeros(nloc)
        np.add.at(out, np.where(flux >= 0, L, R), dt * np.abs(flux))
        if kbn.size: np.add.at(out, Lbn, dt * Qb)
        avail = Om_n + dt * Q
        fac = np.where(out > avail, np.where(out > 0, avail / np.where(out > 0, out, 1.0), 0.0), 1.0)
        flux = flux * np.where(flux >= 0, fac[L], fac[R])
        if kbn.size: Qb = Qb * fac[Lbn]
        Om_new = Om_n + dt * Q
        np.add.at(Om_new, L, -dt * flux); np.add.at(Om_new, R, dt * flux)
        if kbn.size: np.add.at(Om_new, Lbn, -dt * Qb)
        Om_new = np.maximum(Om_new, 0.0)
        Znew = row_inverse(Om_new, cz, cv)
        self.z[ia] = Znew
        self.u[:] = 0.0; self.u[kf] = unew
        self.last_newton = 1
        return self.z, self.u

    def volume(self):
        m = self.m
        return float(row_interp(self.z, m.cell_z, m.cell_vol).sum())

    def _boundary_outflow(self, z):
        """Total normal-depth outflow rate (m3/s) over all normal-depth boundary faces, and per-face (global ids)."""
        m = self.m
        kb = np.nonzero(self.nd & (m.fr < 0))[0]
        if kb.size == 0: return kb, np.zeros(0)
        _, Qb = self._boundary(kb, z[m.fl[kb]])
        return kb, Qb
