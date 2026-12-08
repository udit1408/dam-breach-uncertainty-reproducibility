"""Build a DamAstra mesh from inputs only: terrain raster, land-cover raster with its roughness table, the 2D area outline, the cell points on a regular
grid, the boundary line and the connection lines. Cells are grid squares cut by the outline; ground and roughness are sampled finely inside each cell and
along each face, giving the volume table of every cell and the area / wetted-length / roughness table of every face."""
from __future__ import annotations
import numpy as np
from matplotlib.path import Path
from .em.mesh import PolyMesh


class Raster:
    """One or more rasters. bilinear=True reads the surface between pixel centres the way HEC-RAS reads terrain: each square of four centres is split into four
    triangles meeting at its middle (the mean of the two ways of halving it); HEC-RAS's stored face profiles match it to 0.015 mm (Codex, 2026-12-01; plain
    bilinear was up to 0.19 m out on Ingorala). Otherwise the pixel value (land cover)."""

    def __init__(self, paths, bilinear: bool = False):
        self.bilinear = bilinear
        import rasterio
        self.parts = []
        for p in paths:
            with rasterio.open(p) as r:
                self.parts.append((r.read(1), ~r.transform, r.nodata))

    def sample(self, x, y, fill=np.nan):
        out = np.full(x.shape, fill, dtype=np.float64)
        for a, inv, nod in self.parts:
            if self.bilinear:
                u = inv.a * x + inv.b * y + inv.c - 0.5; w = inv.d * x + inv.e * y + inv.f - 0.5
                i0 = np.floor(u).astype(np.int64); j0 = np.floor(w).astype(np.int64); fu = u - i0; fw = w - j0
                ok = (i0 >= 0) & (j0 >= 0) & (i0 < a.shape[1] - 1) & (j0 < a.shape[0] - 1)
                i = np.clip(i0, 0, a.shape[1] - 2); j = np.clip(j0, 0, a.shape[0] - 2)
                v00, v10, v01, v11 = (a[j + dj, i + di].astype(np.float64) for dj, di in ((0, 0), (0, 1), (1, 0), (1, 1)))
                if nod is not None: ok &= (v00 != nod) & (v10 != nod) & (v01 != nod) & (v11 != nod)
                d1 = np.where(fu >= fw, v00 + (v10 - v00) * fu + (v11 - v10) * fw, v00 + (v11 - v01) * fu + (v01 - v00) * fw)
                d2 = np.where(fu + fw <= 1, v00 + (v10 - v00) * fu + (v01 - v00) * fw, v11 + (v01 - v11) * (1 - fu) + (v10 - v11) * (1 - fw))
                v = 0.5 * (d1 + d2)
                out = np.where(ok & ~np.isfinite(out), v, out)
                continue
            col = np.floor(inv.a * x + inv.b * y + inv.c).astype(np.int64); row = np.floor(inv.d * x + inv.e * y + inv.f).astype(np.int64)
            ok = (col >= 0) & (row >= 0) & (col < a.shape[1]) & (row < a.shape[0])
            v = np.where(ok, a[np.clip(row, 0, a.shape[0] - 1), np.clip(col, 0, a.shape[1] - 1)], 0).astype(np.float64)
            if nod is not None: ok &= v != nod
            out = np.where(ok & ~np.isfinite(out) if np.isnan(fill) else ok, v, out)
        return out


def _tables(z, inside, weight, n, K, with_perimeter):
    """Tables from samples (rows = elements). z: elevations, inside: sample belongs to the element, weight: area or length of each sample.
    Returns levels (rows, K), integral of depth (volume or area), and for faces wetted length and mean roughness of the wet samples."""
    z = np.where(inside, z, np.inf); w = np.where(inside, np.broadcast_to(weight, z.shape), 0.0)
    order = np.argsort(z, axis=1); zs = np.take_along_axis(z, order, 1); ws = np.take_along_axis(w, order, 1)
    ns = None if n is None else np.take_along_axis(n, order, 1)
    cnt = inside.sum(axis=1); rows = z.shape[0]
    lv = np.zeros((rows, K)); V = np.zeros((rows, K)); P = np.zeros((rows, K)); nn = np.zeros((rows, K))
    fin = np.where(np.isfinite(zs), zs, 0.0); zero = np.zeros((rows, 1))
    cw = np.concatenate([zero, np.cumsum(ws, axis=1)], axis=1); cwz = np.concatenate([zero, np.cumsum(ws * fin, axis=1)], axis=1)
    cwn = None if ns is None else np.concatenate([zero, np.cumsum(ws * ns, axis=1)], axis=1)
    r = np.arange(rows); top = np.maximum(cnt - 1, 0)
    pick = np.round(np.linspace(0, 1, K - 1)[None, :] * top[:, None]).astype(int)
    lv[:, :K - 1] = np.where(cnt[:, None] > 0, np.take_along_axis(fin, pick, 1), 0.0)
    lv[:, K - 1] = lv[:, K - 2] + 1.0
    for k in range(1, K):
        lv[:, k] = np.maximum(lv[:, k], lv[:, k - 1] + 1e-3)
        below = np.minimum((zs < lv[:, k:k + 1]).sum(axis=1), cnt)
        V[:, k] = cw[r, below] * lv[:, k] - cwz[r, below]
        if with_perimeter:
            P[:, k] = cw[r, below]
            nn[:, k] = np.where(P[:, k] > 0, cwn[r, below] / np.maximum(P[:, k], 1e-12), 0.0)
    if with_perimeter:
        nn[:, 0] = nn[:, 1]
    V[cnt == 0] = 0.0
    return lv, V, P, nn


def _closed(o):
    o = np.asarray(o, float); return o if np.array_equal(o[0], o[-1]) else np.vstack([o, o[:1]])


def build(terrain: Raster, manning, outline: np.ndarray, points: np.ndarray, cell: float, sub: int = 24, face_sub: int = 120, KC: int = 40, KF: int = 24, outlet: np.ndarray | None = None, voronoi: bool = False):
    """manning(x, y) -> Manning n. Returns (mesh, face midpoints, outlet face indices); cell i is points[i].
    A cell is the part of the outline nearer to its point than to any other (edge cells reach the outline). Faces along the outline beside the outlet
    line follow the outline itself, one per cell."""
    outline = _closed(outline)
    nc = len(points); path = Path(outline)
    if voronoi:
        from scipy.spatial import cKDTree
        tree = cKDTree(points); hs = tree.query(points, k=2)[0][:, 1]                  # local spacing = distance to the nearest other point
        area, cz, cv, fl, fr, nx, ny, mid, hl, dxf = _voronoi_parts(terrain, path, outline, points, tree, hs, sub, KC); nf = len(fl)
    else:
        hs = np.full(nc, float(cell))
        off = np.linspace(-0.5, 0.5, sub + 1) * cell
        ox, oy = np.meshgrid(off, off); w1 = np.ones(sub + 1); w1[0] = w1[-1] = 0.5
        ws = np.outer(w1, w1).ravel() * (cell / sub) ** 2                    # trapezoid weights: edge samples count half, corners a quarter
        ox, oy = ox.ravel() * (1 - 1e-9), oy.ravel() * (1 - 1e-9)
        cz = np.zeros((nc, KC)); cv = np.zeros((nc, KC)); area = np.zeros(nc)
        for s in range(0, nc, 4000):
            p = points[s:s + 4000]
            X = p[:, 0:1] + ox[None, :]; Y = p[:, 1:2] + oy[None, :]
            zz = terrain.sample(X, Y)
            inside = path.contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape) & np.isfinite(zz)
            area[s:s + len(p)] = (inside * ws[None, :]).sum(axis=1)
            cz[s:s + len(p)], cv[s:s + len(p)], _, _ = _tables(zz, inside, ws[None, :], None, KC, False)
        ij = np.round((points - points[0]) / cell).astype(np.int64)
        present = {(int(i), int(j)) for i, j in ij}
        edge = np.array([any((int(i) + di, int(j) + dj) not in present for di in (-1, 0, 1) for dj in (-1, 0, 1)) for i, j in ij])
        from scipy.spatial import cKDTree
        tree = cKDTree(points)
        big = ((np.arange(2 * sub) + 0.5) / (2 * sub) * 2.0 - 1.0) * cell       # sub-square centres of a 2-cell window: unbiased on the cell borders
        bx, by = np.meshgrid(big, big); bw = np.full(bx.size, (cell / sub) ** 2)
        bx, by = bx.ravel() + 1.3e-6, by.ravel() + 0.7e-6
        ie = np.nonzero(edge)[0]
        for s in range(0, len(ie), 1000):
            k = ie[s:s + 1000]; X = points[k, 0:1] + bx[None, :]; Y = points[k, 1:2] + by[None, :]
            zz = terrain.sample(X, Y); xy = np.column_stack([X.ravel(), Y.ravel()])
            mine = tree.query(xy)[1].reshape(X.shape) == k[:, None]
            inside = mine & path.contains_points(xy).reshape(X.shape) & np.isfinite(zz)
            area[k] = (inside * bw[None, :]).sum(axis=1)
            cz[k], cv[k], _, _ = _tables(zz, inside, bw[None, :], None, KC, False)
        # faces of the grid squares: interior (two cells) and boundary (one cell)
        index = {(int(i), int(j)): k for k, (i, j) in enumerate(ij)}
        fl, fr, nx, ny, mid = [], [], [], [], []
        for k, (i, j) in enumerate(ij):
            for di, dj in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                nb = index.get((int(i) + di, int(j) + dj))
                if nb is not None and (di < 0 or dj < 0): continue
                if nb is not None and (edge[k] or edge[nb]): continue     # beside a gap in the lattice the true edge is not the 60 m square side: built below
                fl.append(k); fr.append(-1 if nb is None else nb); nx.append(di); ny.append(dj); mid.append(points[k] + 0.5 * cell * np.array([di, dj]))
        hl = [cell] * len(fl); dxf = [cell if r_ >= 0 else 0.5 * cell for r_ in fr]
        # Cells beside a gap in the lattice reach across it (a cell is the part of the outline nearest its point), so their shared edges are the edges
        # of those nearest-point regions: longer than a square side, and also between cells that are not lattice neighbours (as in HEC-RAS's mesh).
        if edge.any():
            from scipy.spatial import Voronoi
            near = np.unique(np.concatenate(tree.query_ball_point(points[edge], 2.6 * cell))); sub_pts = points[near]
            lo, hi = outline.min(axis=0) - 2 * cell, outline.max(axis=0) + 2 * cell; span = float(np.hypot(*(hi - lo)))
            ghost = np.array([[lo[0] - 50 * span, lo[1] - 50 * span], [hi[0] + 50 * span, lo[1] - 50 * span], [hi[0] + 50 * span, hi[1] + 50 * span], [lo[0] - 50 * span, hi[1] + 50 * span]])
            vor = Voronoi(np.vstack([sub_pts, ghost]))
            for (a_, b_), rv in zip(vor.ridge_points, vor.ridge_vertices):
                if a_ >= len(near) or b_ >= len(near) or min(rv) < 0: continue
                ka, kb = int(near[a_]), int(near[b_])
                if not (edge[ka] or edge[kb]): continue
                v0, v1 = vor.vertices[rv[0]], vor.vertices[rv[1]]; d_ = v1 - v0; L = float(np.hypot(*d_))
                if L < 1e-3 * cell: continue                                  # diagonal neighbours of a full square meet in a point
                # the part of this edge inside the outline (clipped to the outline's box first; found at about 1 m spacing)
                t0, t1 = 0.0, 1.0
                for ax in (0, 1):
                    if abs(d_[ax]) < 1e-12:
                        if not (lo[ax] <= v0[ax] <= hi[ax]): t1 = -1.0
                        continue
                    ta, tb = sorted(((lo[ax] - v0[ax]) / d_[ax], (hi[ax] - v0[ax]) / d_[ax])); t0, t1 = max(t0, ta), min(t1, tb)
                if t1 <= t0: continue
                ns_ = int(min(max(np.ceil((t1 - t0) * L), 8), 20000)); tt = t0 + (np.arange(ns_) + 0.5) / ns_ * (t1 - t0)
                ins = path.contains_points(v0[None, :] + tt[:, None] * d_[None, :])
                if not ins.any(): continue
                w_ = np.nonzero(ins)[0]; half = 0.5 / ns_ * (t1 - t0); ta, tb = tt[w_[0]] - half, tt[w_[-1]] + half
                if (tb - ta) * L < 0.05 * cell: continue                      # HEC-RAS's '2D Face Min Length Ratio' of 0.05
                nrm = points[kb] - points[ka]; dist = float(np.hypot(*nrm)); nrm = nrm / dist
                fl.append(ka); fr.append(kb); nx.append(nrm[0]); ny.append(nrm[1]); mid.append(v0 + 0.5 * (ta + tb) * d_); hl.append((tb - ta) * L); dxf.append(dist)
        fl, fr = np.array(fl), np.array(fr); nx, ny = np.array(nx, float), np.array(ny, float); mid = np.array(mid); nf = len(fl); hl = np.array(hl, float); dxf = np.array(dxf, float)
    t = np.linspace(-0.5, 0.5, face_sub + 1) * (1 - 1e-9); ds1 = np.full(face_sub + 1, 1.0 / face_sub); ds1[0] = ds1[-1] = 0.5 / face_sub
    fz = np.zeros((nf, KF)); fa = np.zeros((nf, KF)); fp = np.zeros((nf, KF)); fn = np.zeros((nf, KF)); flen = np.zeros(nf)
    for s in range(0, nf, 8000):
        m = mid[s:s + 8000]
        tl = t[None, :] * hl[s:s + 8000][:, None]; ds = ds1[None, :] * hl[s:s + 8000][:, None]        # each edge sampled over its own length
        X = m[:, 0:1] + (-ny[s:s + 8000])[:, None] * tl; Y = m[:, 1:2] + nx[s:s + 8000][:, None] * tl
        zz = terrain.sample(X, Y)
        inside = path.contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape) & np.isfinite(zz)
        bnd = fr[s:s + 8000] < 0
        inside[bnd] = np.isfinite(zz[bnd])                            # an outer edge keeps its whole length (the outline cuts the cell, not the edge)
        flen[s:s + len(m)] = (inside * ds).sum(axis=1)
        fz[s:s + len(m)], fa[s:s + len(m)], fp[s:s + len(m)], fn[s:s + len(m)] = _tables(zz, inside, ds, manning(X, Y), KF, True)
    fn[:] = manning(mid[:, 0], mid[:, 1])[:, None]                       # one roughness per face, from the land cover at its midpoint (HEC-RAS: 100 % of faces)
    nd_new = []; nd_line_of = {}
    outlets = [] if outlet is None else ([np.asarray(o_, float) for o_ in outlet] if isinstance(outlet, (list, tuple)) else [np.asarray(outlet, float)])     # a list (lines of any lengths) or one line as an array
    ex = {}
    for li, outlet in enumerate(outlets):
        # the outline beside the outlet line, cut into the stretch belonging to each cell
        L_out = np.hypot(*np.diff(outlet, axis=0).T).sum()
        # the outlet is the stretch of the outline between the feet of the outlet line's two ends, on the side its middle lies (the line may be drawn
        # well away from the outline, so 'outline within 1.5 cells of the line' missed part of it: 55 of 93 faces on Kantala)
        seg_o = np.hypot(*np.diff(outlet, axis=0).T); so = np.concatenate([[0.0], np.cumsum(seg_o)])
        mid_o = np.array([[np.interp(0.5 * L_out, so, outlet[:, 0]), np.interp(0.5 * L_out, so, outlet[:, 1])]])
        P_out = float(np.hypot(*np.diff(outline, axis=0).T).sum())
        sA, sB, sM = (float(distance_to_line(q_, outline)[1][0]) for q_ in (outlet[:1], outlet[-1:], mid_o))
        a_lo, a_hi = min(sA, sB), max(sA, sB); inner = a_lo <= sM <= a_hi; s_seg = 0.0
        for a_, b_ in zip(outline[:-1], outline[1:]):
            d_ = b_ - a_; L = float(np.hypot(*d_))
            if L < 1e-6: continue
            u_ = d_ / L; nrm = np.array([u_[1], -u_[0]])
            if path.contains_point(0.5 * (a_ + b_) + 2.0 * nrm): nrm = -nrm
            n1 = max(int(L), 1); step = L / n1; q = a_ + (np.arange(n1) + 0.5)[:, None] * step * u_
            s_q = s_seg + (np.arange(n1) + 0.5) * step; s_seg += L
            pick = ((s_q > a_lo) & (s_q < a_hi)) if inner else ((s_q < a_lo) | (s_q > a_hi))
            if not pick.any(): continue
            owner = tree.query(q - 1.0 * nrm)[1]
            for c_ in np.unique(owner[pick]):
                sel = pick & (owner == c_)
                ex.setdefault(int(c_), []).append((q[sel], np.full(sel.sum(), step), nrm)); nd_line_of[int(c_)] = li
    if True:
        for c_, parts in ex.items():
            q = np.concatenate([p_[0] for p_ in parts]); w = np.concatenate([p_[1] for p_ in parts])
            nrm = sum(p_[2] * p_[1].sum() for p_ in parts); nrm = nrm / np.hypot(*nrm)
            zz = terrain.sample(q[:, 0] - 0.01 * nrm[0], q[:, 1] - 0.01 * nrm[1])[None, :]
            tz, ta, tp, tn = _tables(zz, np.isfinite(zz), w[None, :], manning(q[None, :, 0], q[None, :, 1]), KF, True)
            keep_old = ~((fl == c_) & (fr < 0) & (nx * nrm[0] + ny * nrm[1] > 0.3))       # the grid edges this stretch replaces
            fl, fr, nx, ny, mid, flen, fz, fa, fp, fn, dxf = (v_[keep_old] for v_ in (fl, fr, nx, ny, mid, flen, fz, fa, fp, fn, dxf))
            dxf = np.append(dxf, 0.5 * hs[c_]); fl = np.append(fl, c_); fr = np.append(fr, -1); nx = np.append(nx, nrm[0]); ny = np.append(ny, nrm[1]); mid = np.vstack([mid, q.mean(axis=0)])
            tn[:] = manning(np.array([q[:, 0].mean()]), np.array([q[:, 1].mean()]))[0]
            flen = np.append(flen, w.sum()); fz = np.vstack([fz, tz]); fa = np.vstack([fa, ta]); fp = np.vstack([fp, tp]); fn = np.vstack([fn, tn])
            nd_new.append(c_)
    nf = len(fl)
    real = area >= 1.0
    fl_ok = real[fl]; fr_ok = np.where(fr >= 0, real[np.clip(fr, 0, nc - 1)], False)
    swap = ~fl_ok & fr_ok
    l2 = np.where(swap, fr, fl); r2 = np.where(swap, fl, fr); nx = np.where(swap, -nx, nx); ny = np.where(swap, -ny, ny)
    r2 = np.where((r2 >= 0) & real[np.clip(r2, 0, nc - 1)], r2, -1)
    keep = real[l2] & (flen > 0)
    dxn = np.where(r2 >= 0, dxf, 0.5 * hs[l2])                             # distance between the two cell points, along the edge normal
    k = np.nonzero(keep)[0]
    nd = np.nonzero((r2[k] < 0) & np.isin(l2[k], nd_new) & (np.abs(nx[k]) + np.abs(ny[k]) > 0))[0] if nd_new else np.zeros(0, int)
    if nd_new:                                                           # only the stretch that was put there for each outlet cell (the last one)
        last = {}
        for i in nd: last[int(l2[k][i])] = i
        nd = np.array(sorted(last.values()))
    mesh = PolyMesh(points[:, 0].copy(), points[:, 1].copy(), area, cz, cv, l2[k], r2[k], nx[k], ny[k], flen[k], dxn[k], fz[k], fa[k], fp[k], fn[k],
                    np.arange(len(k)), np.ones(len(k)))
    mesh.variable = bool(voronoi)
    mesh.nd_line = np.array([nd_line_of.get(int(c_), 0) for c_ in mesh.fl[nd]], int) if len(nd) else np.zeros(0, int)     # which outlet line each outlet face belongs to
    for li, outlet in enumerate(outlets):                                  # guard (Teton, 2026-12-03): an open outline lost its closing edge and the outlet was taken on 150 km of the wrong boundary beside the dam
        flagged = float(mesh.flen[nd[mesh.nd_line == li]].sum()); drawn = float(np.hypot(*np.diff(outlet, axis=0).T).sum())
        if flagged > 2.5 * drawn + 10 * cell: raise ValueError('outlet line %d: length %.0f m is %.1f times the drawn outlet line (%.0f m): the outline probably is not closed or the outlet line is off the outline' % (li, flagged, flagged / drawn, drawn))
    return mesh, mid[k], nd


def _voronoi_parts(terrain, path, outline, points, tree, hs, sub, KC):
    """Cells and faces for any point set: a cell is the part of the outline nearer to its point than to any other (as in the lattice builder), a face is a Voronoi
    ridge between two points (perpendicular to the line joining them, so the two-point flux is orthogonal), clipped to the outline. Used for meshes whose cell size varies."""
    from scipy.spatial import Voronoi
    nc = len(points); area = np.zeros(nc); cz = np.zeros((nc, KC)); cv = np.zeros((nc, KC))
    kk = min(9, nc); Rn = tree.query(points, k=kk)[0][:, -1]                          # 8th neighbour: about 1.41 spacings on a lattice
    lo, hi = outline.min(axis=0) - 2 * hs.max(), outline.max(axis=0) + 2 * hs.max(); span = float(np.hypot(*(hi - lo)))
    ghost = np.array([[lo[0] - 50 * span, lo[1] - 50 * span], [hi[0] + 50 * span, lo[1] - 50 * span], [hi[0] + 50 * span, hi[1] + 50 * span], [lo[0] - 50 * span, hi[1] + 50 * span]])
    vor = Voronoi(np.vstack([points, ghost]))
    rv_ = [r for r in vor.regions]; pr = vor.point_region[:nc]; R = np.empty(nc)
    for i in range(nc):
        vv = rv_[pr[i]]; vv = [q for q in vv if q >= 0]
        R[i] = min(Rn[i], 1.05 * np.hypot(*(vor.vertices[vv] - points[i]).T).max()) if vv else Rn[i]
    R = np.maximum(R, 1.0); rng = np.random.default_rng(12345)
    u = ((np.arange(sub) + 0.5) / sub * 2.0 - 1.0)
    ux, uy = np.meshgrid(u, u); ux = ux.ravel() * (1 + 1e-9) + 1.3e-9; uy = uy.ravel() * (1 + 1e-9) + 0.7e-9
    for s in range(0, nc, 1500):
        p = points[s:s + 1500]; r = R[s:s + 1500, None]; sh = rng.uniform(-0.5, 0.5, (len(p), 2)) * (2.0 / sub)       # a random shift of the sample grid per cell: no alignment bias
        X = p[:, 0:1] + r * (ux[None, :] + sh[:, 0:1]); Y = p[:, 1:2] + r * (uy[None, :] + sh[:, 1:2])
        zz = terrain.sample(X, Y); xy = np.column_stack([X.ravel(), Y.ravel()])
        mine = (tree.query(xy, workers=-1)[1].reshape(X.shape) == (np.arange(s, s + len(p)))[:, None])
        inside = mine & path.contains_points(xy).reshape(X.shape) & np.isfinite(zz)
        w = np.broadcast_to((2.0 * r / sub) ** 2, X.shape)
        area[s:s + len(p)] = (inside * w).sum(axis=1)
        cz[s:s + len(p)], cv[s:s + len(p)], _, _ = _tables(zz, inside, w, None, KC, False)
    ra = np.array([r[0] for r in vor.ridge_points]); rb = np.array([r[1] for r in vor.ridge_points]); rv = np.array([[v[0], v[1]] if len(v) == 2 else [-1, -1] for v in vor.ridge_vertices])
    ok = (ra < nc) & (rb < nc) & (rv.min(axis=1) >= 0)
    ra, rb, rv = ra[ok], rb[ok], rv[ok]; v0 = vor.vertices[rv[:, 0]]; v1 = vor.vertices[rv[:, 1]]; d_ = v1 - v0; L = np.hypot(d_[:, 0], d_[:, 1])
    keep = L > 0.05 * np.minimum(hs[ra], hs[rb]); ra, rb, v0, d_, L = ra[keep], rb[keep], v0[keep], d_[keep], L[keep]       # HEC-RAS's 2D Face Min Length Ratio of 0.05
    # clip each ridge to the outline: ridges whose 9 samples are all inside are whole; the others are sampled at about 1 m
    tt9 = (np.arange(9) + 0.5) / 9; pts9 = v0[:, None, :] + tt9[None, :, None] * d_[:, None, :]
    whole = path.contains_points(pts9.reshape(-1, 2)).reshape(-1, 9).all(axis=1)
    ta = np.zeros(len(L)); tb = np.ones(len(L)); gone = np.zeros(len(L), bool)
    for i in np.nonzero(~whole)[0]:
        ns_ = int(min(max(np.ceil(L[i]), 8), 20000)); tt = (np.arange(ns_) + 0.5) / ns_
        ins = path.contains_points(v0[i][None, :] + tt[:, None] * d_[i][None, :])
        if not ins.any(): gone[i] = True; continue
        w_ = np.nonzero(ins)[0]; half = 0.5 / ns_; ta[i], tb[i] = tt[w_[0]] - half, tt[w_[-1]] + half
    Lc = (tb - ta) * L; keep = ~gone & (Lc >= 0.05 * np.minimum(hs[ra], hs[rb]))
    ra, rb, v0, d_, L, ta, tb, Lc = (x[keep] for x in (ra, rb, v0, d_, L, ta, tb, Lc))
    nrm = points[rb] - points[ra]; dist = np.hypot(nrm[:, 0], nrm[:, 1]); nrm = nrm / dist[:, None]
    mid = v0 + 0.5 * (ta + tb)[:, None] * d_
    return area, cz, cv, ra, rb, nrm[:, 0], nrm[:, 1], mid, Lc, dist


def distance_to_line(p: np.ndarray, line: np.ndarray):
    """For points p (n, 2): distance to the polyline and the station along it of the nearest spot."""
    best = np.full(len(p), np.inf); sta = np.zeros(len(p)); s0 = 0.0
    for a, b in zip(line[:-1], line[1:]):
        d = b - a; L = float(np.hypot(*d)); t = np.clip(((p - a) @ d) / max(L * L, 1e-9), 0.0, 1.0)
        dist = np.hypot(*(p - (a + t[:, None] * d)).T)
        sta = np.where(dist < best, s0 + t * L, sta); best = np.minimum(best, dist); s0 += L
    return best, sta
