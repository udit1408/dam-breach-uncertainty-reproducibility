"""Polygon mesh with subgrid hydraulic tables (cells and faces), as HEC-RAS 2D stores them.

Cell i: plan area, volume table Omega_i(z) (piecewise linear in z, zero below the cell bottom).
Face k: left/right cell (right = -1 on a boundary face), unit normal pointing left->right, length, normal distance between the
cell centres dxN, and tables A_k(z) (vertical flow area), P_k(z) (wetted perimeter), n_k(z) (Manning n).
Tables are stored as padded arrays with the same number of points per row (nondecreasing z).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def row_interp(x: np.ndarray, xp: np.ndarray, fp: np.ndarray, extrapolate_top: bool = True) -> np.ndarray:
    """Per-row piecewise-linear interpolation: x (n,), xp (n,K) nondecreasing, fp (n,K). Below xp[:,0] -> fp[:,0]; above the top ->
    linear extension with the last segment's slope (extrapolate_top) or held."""
    n, K = xp.shape
    idx = np.clip((x[:, None] >= xp).sum(axis=1) - 1, 0, K - 2)
    r = np.arange(n)
    x0, x1 = xp[r, idx], xp[r, idx + 1]; f0, f1 = fp[r, idx], fp[r, idx + 1]
    dx = np.where(x1 > x0, x1 - x0, 1.0)
    t = (x - x0) / dx
    t = np.where(x1 > x0, t, 0.0)
    below = x < xp[:, 0]
    if not extrapolate_top:
        t = np.minimum(t, 1.0)
    out = f0 + t * (f1 - f0)
    return np.where(below, fp[:, 0], out)


def row_slope(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    n, K = xp.shape
    idx = np.clip((x[:, None] >= xp).sum(axis=1) - 1, 0, K - 2)
    r = np.arange(n)
    dx = xp[r, idx + 1] - xp[r, idx]
    s = np.where(dx > 0, (fp[r, idx + 1] - fp[r, idx]) / np.where(dx > 0, dx, 1.0), 0.0)
    return np.where(x < xp[:, 0], 0.0, s)


def row_inverse(y: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Inverse of a per-row monotone table fp(xp): returns x with fp(x) = y (clamped to the table bottom; extended linearly above the top)."""
    n, K = fp.shape
    f = np.maximum.accumulate(fp, axis=1) + np.arange(K)[None, :] * 1e-9            # strictly increasing
    idx = np.clip((y[:, None] >= f).sum(axis=1) - 1, 0, K - 2)
    r = np.arange(n)
    f0, f1 = f[r, idx], f[r, idx + 1]; x0, x1 = xp[r, idx], xp[r, idx + 1]
    t = np.where(f1 > f0, (y - f0) / np.where(f1 > f0, f1 - f0, 1.0), 0.0)
    return np.where(y <= f[:, 0], xp[:, 0], x0 + t * (x1 - x0))


def pad_tables(info, vals, cols, K, top_slope=None):
    """Pad each table to K points. Above the last real point (the highest ground in the cell / on the face) the whole cell or face is wet, so
    the table is EXTENDED linearly with slope = plan area (cells) or face length (faces): volume or area growing with level."""
    out = [np.zeros((info.shape[0], K)) for _ in cols]
    for i, (s, n) in enumerate(info):
        if n < 1:
            continue
        seg = vals[s:s + n]
        m = min(n, K)
        if n > K:                                                   # keep first points, resample the rest evenly (rare)
            sel = np.unique(np.concatenate([np.arange(K // 2), np.linspace(K // 2, n - 1, K - K // 2).astype(int)]))
            seg = seg[sel]; m = len(sel)
        step = 0.5 * np.arange(1, K - m + 1)                         # extend the level in 0.5 m steps
        for j, c in enumerate(cols):
            out[j][i, :m] = seg[:m, c]
            if c == 0:
                out[j][i, m:] = seg[m - 1, 0] + step
            elif c == 1:
                out[j][i, m:] = seg[m - 1, 1] + float(top_slope[i]) * step
            else:
                out[j][i, m:] = seg[m - 1, c]                        # wetted perimeter / Manning n held
    return out


@dataclass
class PolyMesh:
    xc: np.ndarray; yc: np.ndarray; area: np.ndarray                       # (nc,)
    cell_z: np.ndarray; cell_vol: np.ndarray                                # (nc,Kc)  Omega(z) tables
    fl: np.ndarray; fr: np.ndarray                                          # (nf,)  left / right cell; fr = -1 on boundary faces
    nx: np.ndarray; ny: np.ndarray; flen: np.ndarray; dxn: np.ndarray       # (nf,)
    face_z: np.ndarray; face_A: np.ndarray; face_P: np.ndarray; face_n: np.ndarray   # (nf,Kf)
    face_id: np.ndarray | None = None                                          # index of each face in the source file (HEC)
    face_sign: np.ndarray | None = None                                        # +1 if our normal equals the source normal, -1 if flipped (multiply source face velocities by it)

    @property
    def nc(self): return self.xc.shape[0]
    @property
    def nf(self): return self.fl.shape[0]

    def cell_volume(self, z): return row_interp(z, self.cell_z, self.cell_vol)
    def cell_wet_area(self, z): return row_slope(z, self.cell_z, self.cell_vol)
    def face_area(self, k_sel, z): return row_interp(z, self.face_z[k_sel], self.face_A[k_sel])
    def face_perimeter(self, k_sel, z): return row_interp(z, self.face_z[k_sel], self.face_P[k_sel])
    def face_manning(self, k_sel, z): return row_interp(z, self.face_z[k_sel], self.face_n[k_sel])

    @classmethod
    def from_hec_hdf(cls, path: str, area_name: str = 'Perimeter 1') -> 'PolyMesh':
        import h5py
        f = h5py.File(path, 'r'); g = f[f'Geometry/2D Flow Areas/{area_name}']
        cc = g['Cells Center Coordinate'][:]; area = g['Cells Surface Area'][:].astype(float)
        fci = g['Faces Cell Indexes'][:]; nv = g['Faces NormalUnitVector and Length'][:]
        ci, cv = g['Cells Volume Elevation Info'][:], g['Cells Volume Elevation Values'][:]
        fi, fv = g['Faces Area Elevation Info'][:], g['Faces Area Elevation Values'][:]
        nc, nf = cc.shape[0], fci.shape[0]
        Kc = int(ci[:, 1].max()); Kf = int(min(fi[:, 1].max(), 64))
        cz, cvol = pad_tables(ci, cv, (0, 1), Kc, top_slope=area)
        fz, fa, fp_, fn = pad_tables(fi, fv, (0, 1, 2, 3), Kf, top_slope=nv[:, 2].astype(float))
        l, r = fci[:, 0].astype(int), fci[:, 1].astype(int)
        mn = g['Cells Minimum Elevation'][:].astype(float)
        # ghost cells: zero (or negligible) area, or no valid minimum elevation (HEC's artificial boundary cells; their faces carry no flow)
        area_ok = (area >= 1.0) & np.isfinite(mn)
        ghost = lambda a: (a < 0) | (a >= nc) | ~area_ok[np.clip(a, 0, nc - 1)]
        # a face with a ghost (zero-area) cell is a boundary face; make the real cell the left one
        swap = ghost(l) & ~ghost(r)
        l2 = np.where(swap, r, l); r2 = np.where(swap, l, r)
        nxv, nyv = nv[:, 0].astype(float), nv[:, 1].astype(float)
        nx0, ny0 = nxv.copy(), nyv.copy()                                   # the source normals, to recover the sign
        nxv = np.where(swap, -nxv, nxv); nyv = np.where(swap, -nyv, nyv)
        bnd = ghost(r2) | ghost(l2)
        r2 = np.where(bnd, -1, r2)
        dxc = np.where(bnd, 0.0, np.abs((cc[np.clip(r2, 0, nc - 1), 0] - cc[l2, 0]) * nxv + (cc[np.clip(r2, 0, nc - 1), 1] - cc[l2, 1]) * nyv))
        # boundary faces: twice the distance from the cell centre to the face is not available here; use sqrt(area) / 2 proxy
        dxc = np.where(bnd, 0.5 * np.sqrt(area[l2]), dxc)
        # face orientation sign: flip normal if it points right->left
        d = np.where(bnd[:, None], 0.0, np.column_stack([cc[np.clip(r2, 0, nc - 1), 0] - cc[l2, 0], cc[np.clip(r2, 0, nc - 1), 1] - cc[l2, 1]]))
        flip = (~bnd) & ((d[:, 0] * nxv + d[:, 1] * nyv) < 0)
        nxv = np.where(flip, -nxv, nxv); nyv = np.where(flip, -nyv, nyv)
        keep = ~(ghost(l2) & ghost(r2))                                     # drop faces between two ghost cells
        return cls(cc[:, 0], cc[:, 1], area, cz, cvol, l2[keep], r2[keep], nxv[keep], nyv[keep], nv[keep, 2].astype(float), dxc[keep],
                   fz[keep], fa[keep], fp_[keep], fn[keep], np.nonzero(keep)[0], np.sign(nxv * nx0 + nyv * ny0)[keep])


def grid_mesh_with_terrain(NX: int, NY: int, dx: float, terrain, K: int = 24, nsub: int = 8) -> PolyMesh:
    """Rectangular cells dx x dx; terrain(x, y) -> ground level; tables built from an nsub x nsub sample per cell and nsub per face."""
    xs = (np.arange(NX) + 0.5) * dx; ys = (np.arange(NY) + 0.5) * dx
    X, Y = np.meshgrid(xs, ys, indexing='ij'); xc, yc = X.ravel(), Y.ravel(); nc = NX * NY
    off = np.linspace(-0.5, 0.5, nsub) * dx                  # samples include the cell edges, so face minima are never below the cell minimum
    ox, oy = np.meshgrid(off, off, indexing='ij')
    cz = np.zeros((nc, K)); cvol = np.zeros((nc, K))
    zsub = np.array([terrain(xc[i] + ox.ravel(), yc[i] + oy.ravel()) for i in range(nc)])
    for i in range(nc):
        lo, hi = zsub[i].min(), zsub[i].max() + 40.0
        z = lo + (np.arange(K) / (K - 1)) ** 2 * (hi - lo)
        cz[i] = z; cvol[i] = [np.maximum(zz - zsub[i], 0.0).sum() * (dx / nsub) ** 2 for zz in z]
    cid = lambda i, j: i * NY + j
    fl, fr, nxl, nyl, flen, dxn = [], [], [], [], [], []
    ftab = []
    def add(l, r, nx_, ny_, px, py, tx, ty):
        t = np.linspace(-0.5, 0.5, nsub)
        zp = terrain(px + t * dx * tx, py + t * dx * ty)
        fl.append(l); fr.append(r); nxl.append(nx_); nyl.append(ny_); flen.append(dx); ftab.append(zp)
        dxn.append(dx if r >= 0 else 0.5 * dx)
    for i in range(NX):
        for j in range(NY):
            if i + 1 < NX: add(cid(i, j), cid(i + 1, j), 1.0, 0.0, xs[i] + dx / 2, ys[j], 0.0, 1.0)
            else: add(cid(i, j), -1, 1.0, 0.0, xs[i] + dx / 2, ys[j], 0.0, 1.0)            # east boundary
            if j + 1 < NY: add(cid(i, j), cid(i, j + 1), 0.0, 1.0, xs[i], ys[j] + dx / 2, 1.0, 0.0)
            else: add(cid(i, j), -1, 0.0, 1.0, xs[i], ys[j] + dx / 2, 1.0, 0.0)            # north boundary
            if i == 0: add(cid(i, j), -1, -1.0, 0.0, xs[i] - dx / 2, ys[j], 0.0, 1.0)       # west boundary
            if j == 0: add(cid(i, j), -1, 0.0, -1.0, xs[i], ys[j] - dx / 2, 1.0, 0.0)       # south boundary
    nf = len(fl); fz = np.zeros((nf, K)); fa = np.zeros((nf, K)); fp_ = np.zeros((nf, K)); fn = np.full((nf, K), 0.035)
    for k in range(nf):
        zp = ftab[k]; lo, hi = zp.min(), zp.max() + 40.0
        z = lo + (np.arange(K) / (K - 1)) ** 2 * (hi - lo); fz[k] = z
        fa[k] = [np.maximum(zz - zp, 0.0).sum() * dx / nsub for zz in z]
        fp_[k] = [(zz > zp).sum() * dx / nsub + 0.0 for zz in z]
    return PolyMesh(xc, yc, np.full(nc, dx * dx), cz, cvol, np.array(fl), np.array(fr), np.array(nxl), np.array(nyl),
                    np.array(flen, float), np.array(dxn, float), fz, fa, fp_, fn)
