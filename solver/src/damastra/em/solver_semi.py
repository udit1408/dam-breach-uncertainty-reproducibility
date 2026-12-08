"""Semi-implicit (theta = 1) time step on the same spatial scheme as the explicit solvers, as HEC-RAS does: velocities are eliminated into continuity and
all water levels are solved together, Omega(Z) + T Z = b. Face areas and friction are re-evaluated in an outer loop; for fixed faces the system is a
convex-volume plus symmetric M-matrix problem and Newton on it converges (Casulli's nested Newton). Volumes are then updated from the fluxes (with a
donor limit), so mass is conserved whatever the iteration tolerance."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from .mesh import row_interp, row_inverse, row_slope
from .solver_ref import EMSolverRef


class EMSolverSemi(EMSolverRef):
    def __init__(self, mesh, *a, outer: int = 2, tol: float = 1e-4, **k):
        super().__init__(mesh, *a, **k)
        self.outer, self.tol_z = outer, tol
        self.vol = np.zeros(mesh.nc); self.worst_residual = 0.0; self.newton_total = 0

    def set_level(self, z):
        self.z = np.maximum(z, self.cell_bottom); self.vol = row_interp(self.z, self.m.cell_z, self.m.cell_vol)

    def step(self, dt: float, Q_cell: np.ndarray | None = None):
        m, g = self.m, self.g
        Qall = np.zeros(m.nc) if Q_cell is None else Q_cell
        vol = self.vol
        act = (vol > 0.01) | (Qall > 0)
        k = self.interior
        for _ in range(self.rings):
            cnt = np.bincount(m.fl[k], weights=act[m.fr[k]].astype(float), minlength=m.nc) + np.bincount(m.fr[k], weights=act[m.fl[k]].astype(float), minlength=m.nc)
            act = act | (cnt > 0)
        ia = np.nonzero(act)[0]; n = ia.size; self.last_active_cells = n
        if n == 0: return self.z, self.u
        pos = -np.ones(m.nc, int); pos[ia] = np.arange(n)
        both = act[m.fl[k]] & act[m.fr[k]]
        kf = k[both]; L = pos[m.fl[kf]]; R = pos[m.fr[kf]]
        kb = self.bnd[act[m.fl[self.bnd]]]; Lb = pos[m.fl[kb]]
        kbn = kb[self.nd[kb]]; Lbn = pos[m.fl[kbn]]
        cz, cv = m.cell_z[ia], m.cell_vol[ia]
        zn = self.z[ia]; un = self.u[kf]; Q = Qall[ia]; V0 = vol[ia]
        Ae, Ai, ut = self._advection(zn, un, kf, L, R, ia, n, kb, Lb) if self.advection else (np.zeros(kf.size), np.zeros(kf.size), np.zeros(kf.size))
        dx = m.dxn[kf]; area = m.area[ia]
        Qb = self._boundary(kbn, zn[Lbn])[1] if kbn.size else np.zeros(0)
        base = V0 + dt * Q
        if kbn.size: np.subtract.at(base, Lbn, np.minimum(dt * Qb, np.maximum(V0[Lbn], 0.0)))
        Z = zn.copy()
        for _ in range(self.outer):
            A, _, cf = self._face_state(kf, Z, L, R, un, ia, ut)
            D = 1.0 / (1.0 + dt * (cf + Ai)); wet = A > 0
            corr = self._drop(Z, L, R, kf) - (Z[R] - Z[L])               # the spill limit, lagged
            F = np.where(wet, D * (un - dt * Ae - dt * g * corr / dx), 0.0)
            G = np.where(wet, D * dt * g / dx, 0.0)
            c = dt * A * G
            rhs = base.copy()
            np.subtract.at(rhs, L, dt * A * F); np.add.at(rhs, R, dt * A * F)
            T = sp.coo_matrix((np.concatenate([c, c, -c, -c]), (np.concatenate([L, R, L, R]), np.concatenate([L, R, R, L]))), shape=(n, n)).tocsr()
            for it in range(30):
                res = row_interp(Z, cz, cv) + T @ Z - rhs
                dry_and_content = (Z <= cz[:, 0] + 1e-9) & (res > 0)          # at the floor and wanting to go lower: held
                res_f = np.where(dry_and_content, 0.0, res)
                diag = np.maximum(row_slope(np.maximum(Z, cz[:, 0] + 1e-6), cz, cv), 1e-4 * area)
                J = (T + sp.diags(diag)).tocsr()
                M = sp.diags(1.0 / J.diagonal())
                dZ, _info = spla.cg(J, -res_f, rtol=1e-6, atol=0.0, maxiter=400, M=M)
                Znew = np.maximum(Z + np.clip(dZ, -2.0, 2.0), cz[:, 0])
                step_max = np.abs(Znew - Z).max(); Z = Znew; self.newton_total += 1
                if step_max < self.tol_z: break
            self.worst_residual = max(self.worst_residual, float(np.abs(res_f / area).max()))
        u = np.where(wet, F - G * (Z[R] - Z[L]), 0.0)
        flux = A * u
        donor = np.where(flux >= 0, L, R)
        out = np.bincount(donor, weights=dt * np.abs(flux), minlength=n)
        avail = np.maximum(base, 0.0)
        fac = np.where(out > avail, np.where(out > 0, avail / np.where(out > 0, out, 1.0), 0.0), 1.0)
        flux = flux * fac[donor]
        Vn = base.copy(); np.subtract.at(Vn, L, dt * flux); np.add.at(Vn, R, dt * flux)
        Vn = np.maximum(Vn, 0.0)
        self.vol[ia] = Vn
        self.z[ia] = row_inverse(Vn, cz, cv)
        self.u[:] = 0.0; self.u[kf] = np.where(self.vol[ia][donor] + out[donor] > 1e-3 * area[donor], u, 0.0)
        return self.z, self.u
