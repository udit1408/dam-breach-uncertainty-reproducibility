"""Maximum velocity, maximum depth x velocity and arrival time per cell, computed the SAME way for HEC-RAS and DamAstra:
from the level and the face-normal velocities at the same instants (HEC-RAS's output times), interior faces only.
Cell velocity = area-weighted least squares of the face-normal velocities. Peaks between output instants are missed by both alike."""
import numpy as np
from damastra.em import row_interp

H_WET = 0.05                                                              # m: a cell counts as flooded (as in score_case.py)


class Hazard:
    def __init__(self, mesh):
        m = self.m = mesh; self.k = np.nonzero(m.fr >= 0)[0]
        self.fl, self.fr = m.fl[self.k], m.fr[self.k]
        self.vmax = np.zeros(m.nc); self.dvmax = np.zeros(m.nc); self.arr = np.full(m.nc, np.nan)

    def add(self, t_h, z, u):
        """t_h: time (hours); z: cell levels (m.nc); u: face-normal velocity on every face of the mesh (m.nf), positive left to right."""
        m, k, fl, fr = self.m, self.k, self.fl, self.fr
        z = np.maximum(np.asarray(z, float), m.cell_z[:, 0]); depth = z - m.cell_z[:, 0]
        A = row_interp(np.maximum(z[fl], z[fr]), m.face_z[k], m.face_A[k]); nx, ny, uk = m.nx[k], m.ny[k], np.asarray(u, float)[k]
        s = lambda v: np.bincount(fl, v, m.nc) + np.bincount(fr, v, m.nc)
        a11, a22, a12, b1, b2 = s(A * nx * nx), s(A * ny * ny), s(A * nx * ny), s(A * nx * uk), s(A * ny * uk)
        det = a11 * a22 - a12 * a12; ok = det > 1e-9 * np.maximum(a11 * a22, 1e-30); d = np.where(ok, det, 1.0)
        speed = np.where(ok & (depth >= H_WET), np.hypot((a22 * b1 - a12 * b2) / d, (a11 * b2 - a12 * b1) / d), 0.0)
        self.vmax = np.maximum(self.vmax, speed); self.dvmax = np.maximum(self.dvmax, depth * speed)
        self.arr[np.isnan(self.arr) & (depth >= H_WET)] = t_h


# CWC hazard classes H1..H6 (CDSO_GUD_DS_05 Table 5-5), as the programme's reports compute them (extract_flood_fields.py):
# from each cell's maximum depth and the maximum |velocity| of any of its faces over the whole run; limits inclusive; 0 = dry.
CWC_LIMITS = ((0.30, 0.30, 2.00), (0.60, 0.50, 2.00), (0.60, 1.20, 2.00), (1.00, 2.00, 2.00), (4.00, 4.00, 4.00))   # D*V, D, V


def cwc_class(depth, velocity):
    depth, velocity = np.asarray(depth), np.asarray(velocity); dv = depth * velocity
    wet = np.isfinite(depth) & np.isfinite(velocity) & (depth >= H_WET)
    out = np.where(wet, 6, 0).astype(np.int16); free = wet.copy()
    for cls, (dvm, dm, vm) in enumerate(CWC_LIMITS, 1):
        k = free & (dv <= dvm) & (depth <= dm) & (velocity <= vm); out[k] = cls; free &= ~k
    return out


def cell_face_max(mesh, v_face):
    """Largest |face value| on the faces of each cell."""
    out = np.zeros(mesh.nc); a = np.abs(np.asarray(v_face, float))
    np.maximum.at(out, mesh.fl, a); k = mesh.fr >= 0; np.maximum.at(out, mesh.fr[k], a[k])
    return out


def hec_face_velocity(c):
    """The same cell velocity from the accepted HEC-RAS result's summary of maximum face velocity."""
    S = 'Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/2D Flow Areas/%s/Maximum Face Velocity' % c.area_name
    v = np.abs(np.asarray(c.f[S][0], float)); fc = c.geom['Faces Cell Indexes'][:]; out = np.zeros(c.ncell)
    for side in (0, 1):
        i = fc[:, side]; k = (i >= 0) & (i < c.ncell) & np.isfinite(v); np.maximum.at(out, i[k], v[k])
    return out


def hec_hazard(c):
    """The same three quantities from an accepted HEC-RAS result (c: Case with HEC-RAS's mesh)."""
    m = c.mesh; hz = Hazard(m)
    wse = c.u['2D Flow Areas/%s/Water Surface' % c.area_name]; fv = c.u['2D Flow Areas/%s/Face Velocity' % c.area_name]
    for i in range(1, len(c.th)):
        hz.add(c.th[i], wse[i][:m.nc], fv[i].astype(float)[m.face_id] * m.face_sign)
    return hz
