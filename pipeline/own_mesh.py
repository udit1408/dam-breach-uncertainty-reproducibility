"""The DamAstra mesh of a case, built from the project's input files only (terrain, land cover, outline, cell points, boundary and connection lines).
Usage: own_mesh.py DAM   -> prints how its tables compare with HEC-RAS's."""
import sys, glob, re, pickle, numpy as np, h5py
from damastra.meshbuild import Raster, build, distance_to_line, _closed
from case import Case, RUNS, _fixed


def _xy(lines, k, n):
    v = []
    while len(v) < 2 * n:
        s = lines[k]; v += [float(s[a:a + 16]) for a in range(0, len(s), 16) if s[a:a + 16].strip()]; k += 1
    return np.array(v).reshape(-1, 2)


def inputs(c):
    g = c.g01.read_text(errors='ignore').splitlines()
    starts = [k for k, l in enumerate(g) if l.startswith('Storage Area=')] + [len(g)]
    a, b = next((a, b) for a, b in zip(starts[:-1], starts[1:]) if g[a].split('=')[1].split(',')[0].strip() == c.area_name and any(l.startswith('Storage Area Is2D=-1') for l in g[a:b]))
    def block(tag, lo, hi):
        i = next(k for k in range(lo, hi) if g[k].startswith(tag)); return _xy(g, i + 1, int(g[i].split('=')[1]))
    outline = block('Storage Area Surface Line=', a, b); points = block('Storage Area 2D Points=', a, b)
    cell = float(next(l for l in g[a:b] if l.startswith('Storage Area Point Generation Data=')).split(',')[-1])
    bc, names = [], []                                                    # EVERY outlet line of this area (Wanakbori has two; only the first was read until 2026-12-03)
    for nm_ in (k for k, l in enumerate(g) if l.startswith('BC Line Storage Area=') and l.split('=')[1].strip() == c.area_name):
        names.append(g[nm_ - 1].split('=', 1)[1].strip() if g[nm_ - 1].startswith('BC Line Name=') else '')
        i = next(k for k in range(nm_, len(g)) if g[k].startswith('BC Line Arc=')); bc.append(_xy(g, i + 1, int(g[i].split('=')[1])))
    c.bc_names = names
    bc = bc[0] if len(bc) == 1 else bc
    conns = {}
    for k, l in enumerate(g):
        if l.startswith('Connection='):
            name = l.split('=')[1].split(',')[0].strip()
            if getattr(c, 'conn_area', None) and c.conn_area.get(name) != c.area_name: continue
            j = next(x for x in range(k, len(g)) if g[x].startswith('Connection Line=')); conns[name] = _xy(g, j + 1, int(g[j].split('=')[1]))
    return outline, points, cell, bc, conns


def manning_fn(c):
    lc = c.dir / 'Land Classification'
    name = 'LandCover'                                             # some projects name it 'LandCover (1)': then the one that is not a backup
    if not (lc / (name + '.hdf')).exists():
        others = [q for q in lc.glob('*.hdf') if 'backup' not in q.name.lower()]; assert len(others) == 1, others; name = others[0].stem
    f = h5py.File(lc / (name + '.hdf'), 'r'); rm = f['Raster Map'][:]; var = f['Variables'][:]
    table = {int(r[0]): float(v[1]) for r, v in zip(rm, var)}; lut = np.full(max(table) + 1, table.get(0, 0.06))
    for k, v in table.items(): lut[k] = v
    ras = Raster([lc / (name + '.tif')])
    return lambda x, y: lut[np.clip(ras.sample(x, y, fill=0.0).astype(int), 0, len(lut) - 1)]


def connection_segments(line, outline, centres, cells, step=0.5):
    """Which cell lies behind which stretch of a connection line, as HEC-RAS does it: walk the outline of the 2D area beside the line, find the points where
    the owning cell (nearest cell point) changes, and project those junctions onto the connection line to get their stations. (Reproduces HEC-RAS's saved
    stations to millimetres; construction identified by the Codex review, 2026-12-01.) Returns (station from, station to, cell)."""
    from scipy.spatial import cKDTree
    L = float(np.hypot(*np.diff(line, axis=0).T).sum())
    sl = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    mid = np.array([[np.interp(0.5 * L, sl, line[:, 0]), np.interp(0.5 * L, sl, line[:, 1])]])
    so = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(outline, axis=0).T))]); P = so[-1]
    sA, sB, sM = (float(distance_to_line(q, outline)[1][0]) for q in (line[:1], line[-1:], mid))
    lo, hi = min(sA, sB), max(sA, sB)
    if not lo <= sM <= hi: lo, hi = hi, lo + P                          # the stretch runs through the outline's start point
    q_s = np.linspace(lo, hi, int(max(np.ceil((hi - lo) / step), 2)))
    at = lambda s_: np.column_stack([np.interp(np.mod(s_, P), so, outline[:, 0]), np.interp(np.mod(s_, P), so, outline[:, 1])])
    tree = cKDTree(centres[cells]); own = cells[tree.query(at(q_s))[1]]
    k = np.nonzero(np.diff(own))[0]
    a_, b_ = q_s[k].copy(), q_s[k + 1].copy()
    for _ in range(20):                                                  # bisect each change of owner
        m_ = 0.5 * (a_ + b_); same = cells[tree.query(at(m_))[1]] == own[k]; a_ = np.where(same, m_, a_); b_ = np.where(same, b_, m_)
    sta = distance_to_line(at(0.5 * (a_ + b_)), line)[1]
    owners = np.concatenate([own[k], own[-1:]])
    if len(sta) and (sB - sA if lo == min(sA, sB) else sA - sB) < 0:     # outline runs against the line: reverse
        sta, owners = sta[::-1], owners[::-1]
    sta = np.maximum.accumulate(sta) if len(sta) else sta
    s_lo = np.concatenate([[0.0], sta]); s_hi = np.concatenate([sta, [L]]); keep = s_hi - s_lo > 1e-3
    return s_lo[keep], s_hi[keep], owners[keep]


def source_hash(c):
    """Fingerprint of what a mesh is built from: the geometry file (spec file) in full, and the name, size and first and last MB of each terrain and
    land-cover raster. Modification times are not used: the programme copies HEC-RAS files with their old times kept (Ravana, 2026-12-04)."""
    import hashlib
    h = hashlib.sha256(); files = [Path(c.g01)] + sorted(Path(p) for p in (getattr(c, 'terrain_paths', None) or glob.glob(str(c.dir / 'Terrain' / '*.tif'))))
    files += sorted(Path(p) for p in glob.glob(str(c.dir / 'Land Classification' / '*')) if Path(p).is_file())
    g01h = Path(str(c.g01) + '.hdf')
    if g01h.exists(): files.append(g01h)
    for p in files:
        if not p.exists(): continue
        n = p.stat().st_size; h.update(('%s|%d|' % (p.name, n)).encode())
        with open(p, 'rb') as f:
            if p == Path(c.g01) or n <= 4 << 20: h.update(f.read())
            else: h.update(f.read(1 << 20)); f.seek(-(1 << 20), 2); h.update(f.read())
    return h.hexdigest()[:16]


def own_mesh(c):
    cache = RUNS / (c.key + '_mesh.pkl')
    import damastra.meshbuild as _mb
    mt = lambda p: Path(p).stat().st_mtime if p and Path(p).exists() else 0.0      # in the bundled app the library has no source files: only what exists counts
    src = source_hash(c)
    if cache.exists() and cache.stat().st_mtime > max(mt(getattr(_mb, '__file__', None)), mt(__file__)):
        o = pickle.loads(cache.read_bytes())
        if o.get('src_hash') == src: return o                          # same inputs, same code: reuse; otherwise rebuilt and overwritten below
        print('mesh cache %s was built from other inputs (%s, now %s): rebuilding' % (cache.name, o.get('src_hash', 'no fingerprint'), src))
    if hasattr(c, 'mesh_inputs'): outline, points, cell, bc, conns = c.mesh_inputs(); tifs = c.terrain_paths; man = c.manning_fn()     # spec case
    else: outline, points, cell, bc, conns = inputs(c); tifs = sorted(glob.glob(str(c.dir / 'Terrain' / '*.tif'))); man = manning_fn(c)
    if getattr(c, 'refine', False):                                      # gate 3: plan points + midpoints of Delaunay neighbours closer than 1.6 cells (half spacing, layout kept)
        from scipy.spatial import Delaunay
        from matplotlib.path import Path as _MP
        for _ in range(int(c.refine)):
            tri = Delaunay(points); e = np.vstack([tri.simplices[:, [0, 1]], tri.simplices[:, [1, 2]], tri.simplices[:, [0, 2]]]); e = np.unique(np.sort(e, axis=1), axis=0)
            L_ = np.hypot(*(points[e[:, 0]] - points[e[:, 1]]).T); e = e[L_ < 1.6 * cell]; mids = 0.5 * (points[e[:, 0]] + points[e[:, 1]])
            mids = mids[_MP(_closed(outline)).contains_points(mids)]; points = np.vstack([points, mids]); cell = 0.5 * cell
        c._voronoi = True
    if getattr(c, 'regular', False):                                     # gate 3: regular grid at factor x the plan's cell size
        from spec_case import grid_points
        cell = cell * c.cell_factor; points = grid_points(_closed(outline), cell)
    outline = _closed(outline)
    mesh, mid, nd = build(Raster(tifs, bilinear=True), man, outline, points, cell, outlet=bc, voronoi=bool(getattr(c, 'S', {}).get('variable')) or getattr(c, '_voronoi', False))     # variable: cell size varies (nested points), Voronoi cells
    centres = np.column_stack([mesh.xc, mesh.yc]); real = np.nonzero(mesh.area >= 1.0)[0]
    seg = {name: connection_segments(line, outline, centres, real) for name, line in conns.items()}     # per connection: (station from, station to, cell)
    out = dict(mesh=mesh, nd=nd, seg=seg, nd_line=getattr(mesh, 'nd_line', np.zeros(len(nd), int)), bc_names=getattr(c, 'bc_names', None), src_hash=src)
    cache.write_bytes(pickle.dumps(out))
    return out


from pathlib import Path
if __name__ == '__main__':
    import time
    c = Case(sys.argv[1]); t = time.time(); o = own_mesh(c); m = o['mesh']; h = c.mesh; n = len(m.xc)
    print('%s: built in %.0f s; %d cells (%d with area), %d faces, %d outlet faces (HEC %d)' % (c.name, time.time() - t, n, (m.area >= 1).sum(), m.nf, len(o['nd']), len(c.nd)))
    both = (m.area >= 1) & (h.area[:n] >= 1)
    print('  plan area: HEC %.3f km2, ours %.3f km2' % (h.area[:n][both].sum() / 1e6, m.area[both].sum() / 1e6))
    dz = m.cell_z[both, 0] - h.cell_z[:n][both, 0]
    print('  cell lowest ground, ours - HEC: mean %+.3f, mean |d| %.3f, 99 %% %.3f m' % (dz.mean(), np.abs(dz).mean(), np.quantile(np.abs(dz), .99)))
    for off in (0.5, 1.0, 3.0):
        lv = h.cell_z[:n][both, 0] + off
        from damastra.em import row_interp
        vh = row_interp(lv, h.cell_z[:n][both], h.cell_vol[:n][both]); vo = row_interp(lv, m.cell_z[both], m.cell_vol[both])
        print('  cell volume at bottom + %.1f m: total ours/HEC %.3f, median |relative difference| %.1f %%' % (off, vo.sum() / vh.sum(), 100 * np.median(np.abs(vo - vh) / np.maximum(vh, 1))))
    key = lambda M, i: (min(M.fl[i], M.fr[i]), max(M.fl[i], M.fr[i]))
    hi = {key(h, i): i for i in range(h.nf) if h.fr[i] >= 0 and h.fl[i] < n and h.fr[i] < n}
    pairs = np.array([(i, hi[key(m, i)]) for i in range(m.nf) if m.fr[i] >= 0 and key(m, i) in hi])
    fo, fh = pairs[:, 0], pairs[:, 1]
    d0 = m.face_z[fo, 0] - h.face_z[fh, 0]
    print('  faces matched %d: lowest point ours - HEC mean %+.3f, mean |d| %.3f m' % (len(pairs), d0.mean(), np.abs(d0).mean()))
    from damastra.em import row_interp
    for off in (0.5, 2.0):
        lv = h.face_z[fh, 0] + off; ah = row_interp(lv, h.face_z[fh], h.face_A[fh]); ao = row_interp(lv, m.face_z[fo], m.face_A[fo])
        no = row_interp(lv, m.face_z[fo], m.face_n[fo]); nh = row_interp(lv, h.face_z[fh], h.face_n[fh])
        print('  face area at lip + %.1f m: total ours/HEC %.3f, median |relative difference| %.1f %% | roughness mean ours %.4f HEC %.4f' % (off, ao.sum() / ah.sum(), 100 * np.median(np.abs(ao - ah) / np.maximum(ah, .1)), no.mean(), nh.mean()))
