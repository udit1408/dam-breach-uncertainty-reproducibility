"""DamAstra's own input module: a dam-break case from ONE spec file (JSON) and terrain rasters, no HEC-RAS project and no HEC-RAS result needed.
Usage: spec_case.py export DAM spec.json   (write the spec of an existing HEC-RAS-input case, for the round-trip test)
       run_case.py --spec spec.json NAME   (run it)
Spec (metres, one projected CRS for everything):
 name, terrain: [GeoTIFF paths], cell (m), outline [[x,y]..], points (optional [[x,y]..]; default a regular grid inside the outline), outlet [[x,y]..] (normal-depth line),
 slope (outlet friction slope), manning (number, or {raster, table}), duration_h, out_min,
 reservoir {z, V (curve, m, m3), t, q (inflow, s, m3/s), z0}, breach {line, station, width, invert, side, piping_coef, piping_level, formation_h, weir_coef, trigger, top, from_top,
 crest {station, elevation, coef, design_head}}, bars {name: {line, crest, coef, design_head}} (connections without breach, two-way weirs)."""
import json, sys, pathlib, numpy as np
from matplotlib.path import Path as MPath


def grid_points(outline, cell, margin=0.0):
    """Regular grid of cell points inside the outline (cell spacing; HEC-RAS's own generator also gives a regular grid with irregular cells at the edge)."""
    o = np.asarray(outline, float); x0, y0 = o.min(axis=0); x1, y1 = o.max(axis=0)
    gx, gy = np.meshgrid(np.arange(x0 + 0.5 * cell, x1, cell), np.arange(y0 + 0.5 * cell, y1, cell))
    P = np.column_stack([gx.ravel(), gy.ravel()]); return P[MPath(o).contains_points(P, radius=-margin)]


def nested_points(outline, cell, refine):
    """Cell points of a nested mesh (spec 'variable': true, Voronoi cells): the plain grid at `cell` outside every refine polygon, and a finer grid
    inside each. refine: list of (ring, cell_m) with ring an (n, 2) vertex array. Finer tiers first; a coarser point is dropped inside a finer zone
    and where it would crowd a finer point (nearer than 0.7 of its own spacing), the rule of teton_nested.py. With no refine polygon this is grid_points."""
    from scipy.spatial import cKDTree
    o = np.asarray(outline, float); x0, y0 = o.min(axis=0); x1, y1 = o.max(axis=0); dom = MPath(o)
    zones = sorted([(float(h), MPath(np.asarray(r, float))) for r, h in refine if float(h) < float(cell)], key=lambda t: t[0])
    tiers = [(h, (lambda P, m=m: m.contains_points(P))) for h, m in zones] + [(float(cell), lambda P: np.ones(len(P), bool))]
    pts = np.zeros((0, 2))
    for k, (h, zone) in enumerate(tiers):
        gx, gy = np.meshgrid(np.arange(x0 + 0.5 * h, x1, h), np.arange(y0 + 0.5 * h, y1, h)); P = np.column_stack([gx.ravel(), gy.ravel()])
        P = P[dom.contains_points(P)]; P = P[zone(P)]
        if k > 0 and len(pts):
            fin = np.zeros(len(P), bool)
            for hk, zk in tiers[:k]: fin |= zk(P)
            P = P[~fin]
            if len(P): P = P[cKDTree(pts).query(P)[0] >= 0.7 * h]
        pts = np.vstack([pts, P])
    return pts


class SpecCase:
    def __init__(self, spec_path):
        self.spec_path = pathlib.Path(spec_path); S = self.S = json.loads(self.spec_path.read_text())
        self.name = S['name']; self.key = S['name'].lower().replace(' ', '_'); self.area_name = 'Area'; self.dir = self.spec_path.parent
        self.g01 = self.spec_path; self.hdf = self.spec_path            # names only: cache invalidation and messages
        self.slopes = [float(v) for v in S['slope']] if isinstance(S['slope'], list) else None    # one per outlet line (several outlets), else one number
        self.slope = self.slopes[0] if self.slopes else float(S['slope']); self.breach = 'Dam'; self.bars = list(S.get('bars', {}))
        self.cells = {}; self.sec_km = np.array([1.5, 3.0, 5.0]); self.terrain_paths = [str(self.dir / p) if not str(p).startswith('/') else p for p in S['terrain']]
        self.ts = np.arange(0.0, S['duration_h'] * 3600 + 0.5, S.get('out_min', 30) * 60.0); self.th = self.ts / 3600.0
        self.bar_ogee = {k: v.get('design_head') for k, v in S.get('bars', {}).items()}

    def mesh_inputs(self):
        S = self.S; outline = np.asarray(S['outline'], float); cell = float(S['cell'])
        if not np.array_equal(outline[0], outline[-1]): outline = np.vstack([outline, outline[:1]])      # close the outline: the outlet and connection code walk consecutive vertices only, so an open outline lost its closing edge and the outlet was taken on the wrong boundary (Teton: the west edge missing, 150 km flagged incl. the dam; found by Codex 2026-12-03)
        points = np.asarray(S['points'], float) if S.get('points') else grid_points(outline, cell)
        conns = {self.breach: np.asarray(S['breach']['line'], float)}
        for k, v in S.get('bars', {}).items(): conns[k] = np.asarray(v['line'], float)
        outl = self.outlets() if self.multi_outlet else [np.asarray(S['outlet'], float)]
        if self.sea_lines(): return outline, points, cell, outl + self.sea_lines(), conns          # sea lines are flagged like outlets, then split off (use_own_mesh)
        return outline, points, cell, outl if self.multi_outlet else outl[0], conns

    @property
    def multi_outlet(self):
        """outlet is one line [[x, y], ..] or several [[[x, y], ..], ..] (then slope is a list, one per line, in the same order)."""
        o = self.S['outlet']; return bool(o) and isinstance(o[0][0], (list, tuple))

    def outlets(self):
        return [np.asarray(l, float) for l in self.S['outlet']]

    def sea_lines(self):
        """Sea boundaries: S['sea'] = [{"line": [[x, y], ..], <level>}, ..] with <level> one of
           "level": m                                                    a fixed level (mean sea level, a design high tide)
           "t_h": [..], "level": [..]                                   a level series (h from the start of the run, m)
           "tide": {"mean": m, "range": m, "period_h": 12.42, "high_water_h": h}   a tide: mean + range/2 cos(2 pi (t - high water) / period)"""
        return [np.asarray(x['line'], float) for x in self.S.get('sea', [])]

    @staticmethod
    def _sea_level(x, t_h):
        if 'tide' in x:
            T = x['tide']; return float(T['mean']) + 0.5 * float(T['range']) * np.cos(2 * np.pi * (t_h - float(T.get('high_water_h', 0.0))) / float(T.get('period_h', 12.42)))
        if np.ndim(x['level']): return float(np.interp(t_h, np.asarray(x['t_h'], float), np.asarray(x['level'], float)))
        return float(x['level'])

    def sea_level_at(self, t_h):
        """The sea level on every sea face at time t_h (h from the start of the run)."""
        lv = np.array([self._sea_level(x, t_h) for x in self.S['sea']]); return lv[self.sea_line]

    @property
    def sea_varies(self):
        return any('tide' in x or np.ndim(x.get('level', 0)) for x in self.S.get('sea', []))

    def manning_fn(self):
        m = self.S['manning']
        if isinstance(m, dict):
            from damastra.meshbuild import Raster
            ras = Raster([str(self.dir / m['raster'])])           # absolute paths stay as they are (pathlib)
            table = {int(k): float(v) for k, v in m['table'].items()}; lut = np.full(max(table) + 1, float(m.get('default', 0.06)))
            for k, v in table.items(): lut[k] = v
            return lambda x, y: lut[np.clip(ras.sample(x, y, fill=0.0).astype(int), 0, len(lut) - 1)]
        return lambda x, y: np.full(np.shape(x), float(m))

    def use_own_mesh(self):
        from own_mesh import own_mesh
        o = own_mesh(self); m = self.mesh = o['mesh']; self.nd = o['nd']; self.seg = o['seg']; self.ncell = len(m.xc)
        self.sea_faces, self.sea_level, self.nd_line, self.wet_faces, self.wet_line = None, None, None, None, None
        if self.sea_lines():                                                                            # faces flagged on sea lines become sea faces, not outlets
            nl = np.asarray(o['nd_line'], int); nd = np.asarray(self.nd, int); n_out = len(self.outlets()) if self.multi_outlet else 1
            sea = nl >= n_out; lev = np.array([self._sea_level(x, 0.0) for x in self.S['sea']])               # the level at the start of the run
            self.sea_faces, self.sea_line = nd[sea], nl[sea] - n_out; self.sea_level = lev[self.sea_line]; nd, nl = nd[~sea], nl[~sea]
            wet = m.cell_z[m.fl[nd], 0] < lev.max() - 1e-3                                            # an outlet on ground below the sea level is in the sea: normal depth would drain the sea
            if wet.any():
                print('sea boundary: %d of %d outlet faces lie on ground below the sea level (%g m) and become sea faces' % (wet.sum(), len(nd), lev.max()))
                self.sea_faces = np.concatenate([self.sea_faces, nd[wet]]); self.sea_line = np.concatenate([self.sea_line, np.full(wet.sum(), int(np.argmax(lev)))]); self.sea_level = lev[self.sea_line]
            self.nd = nd[~wet]; self.nd_line = nl[~wet]; self.wet_faces, self.wet_line = nd[wet], nl[wet]; o = dict(o, nd_line=self.nd_line)
            if not len(self.sea_faces): raise ValueError('no boundary face lies on the sea line(s): draw them on the domain edge')
        if self.slopes and len(self.slopes) > 1:                                                          # several outlet lines: friction slope per outlet face
            if len(self.slopes) != len(self.S['outlet']): raise ValueError('slope has %d values for %d outlet lines' % (len(self.slopes), len(self.S['outlet'])))
            sl = np.zeros(m.nf); sl[np.asarray(self.nd, int)] = np.asarray(self.slopes)[np.asarray(o['nd_line'], int)]; self.slope = sl
        self.zmin = m.cell_z[:, 0]; self.ok = m.area >= 1.0; self.xy = np.column_stack([m.xc, m.yc])
        line = np.asarray(self.S['breach']['line'], float); s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        sta = float(np.clip(self.S['breach']['station'], 0.0, s[-1])); self.c0 = np.array([np.interp(sta, s, line[:, 0]), np.interp(sta, s, line[:, 1])])
        self.dist = np.hypot(*(self.xy - self.c0).T) / 1000.0; self.pts = np.zeros(4, int)
        g = self.S.get('gauges')                                                                         # named places (lat, lon NAD83): the cell containing each (nearest cell point), level recorded every output interval
        self.gauge_names = list(g) if g else []
        if g:
            import rasterio
            from rasterio.warp import transform
            with rasterio.open(self.terrain_paths[0]) as ds: crs = ds.crs                                # the terrain's projected CRS (was fixed to UTM 12N, Teton's)
            gx, gy = transform('EPSG:4269', crs, [v[1] for v in g.values()], [v[0] for v in g.values()])
            self.pts = np.array([int(np.argmin(np.where(self.ok, np.hypot(self.xy[:, 0] - x, self.xy[:, 1] - y), 1e18))) for x, y in zip(gx, gy)])
        self.u = {'2D Flow Areas/%s/Water Surface' % self.area_name: np.zeros((1, m.nc), np.float32)}      # dry start

    def bar_weir(self, name):
        b = self.S['bars'][name]; return float(b['crest']), float(b['coef']), None

    def breach_objects(self):
        from damastra.breach.engine import PipingBreach, Reservoir, CrestWeir
        S = self.S; B = S['breach']; R = S['reservoir']
        br = PipingBreach(width=B['width'], invert=B['invert'], side=B['side'], piping_coef=B['piping_coef'], piping_level=B['piping_level'], formation_h=B['formation_h'],
                          weir_coef=B['weir_coef'], trigger=B['trigger'], top=B['top'], station=B['station'], from_top=B.get('from_top', False), trigger_time_h=B.get('trigger_time_h'), smooth_bottom=B.get('smooth_bottom', False))
        L_ = float(np.hypot(*np.diff(np.asarray(B['line'], float), axis=0).T).sum())        # the breach station is measured along the connection line: it must lie on it
        if not 0.0 <= float(B['station']) <= L_: raise ValueError('breach station %.1f m is outside the connection line (0-%.1f m): the station is measured along breach.line, not along another axis' % (B['station'], L_))
        C = B['crest']; crest = CrestWeir(np.asarray(C['station'], float), np.asarray(C['elevation'], float), C['coef'], design_head=C.get('design_head'))
        return br, Reservoir(np.asarray(R['z'], float), np.asarray(R['V'], float), np.asarray(R['t'], float), np.asarray(R['q'], float), R['z0']), crest


def _manning_table(case):
    import h5py
    lc = case.dir / 'Land Classification'; name = 'LandCover'
    if not (lc / (name + '.hdf')).exists(): name = [q for q in lc.glob('*.hdf') if 'backup' not in q.name.lower()][0].stem
    f = h5py.File(lc / (name + '.hdf'), 'r'); table = {int(r[0]): float(v[1]) for r, v in zip(f['Raster Map'][:], f['Variables'][:])}
    return {'raster': str(lc / (name + '.tif')), 'table': {str(k): v for k, v in table.items()}, 'default': table.get(0, 0.06)}


def export(case, out):
    """Spec of a case made from HEC-RAS inputs (round-trip test): same outline, points, lines, breach, reservoir as the HEC files give."""
    from own_mesh import inputs
    from case import breach_inputs
    import glob
    outline, points, cell, bc, conns = inputs(case); br, res, crest = breach_inputs(case)
    t_h = case.ts[-1] / 3600.0
    S = dict(name=case.name, terrain=sorted(glob.glob(str(case.dir / 'Terrain' / '*.tif'))), cell=cell, outline=outline.tolist(), points=points.tolist(), outlet=bc.tolist(), slope=case.slope,
             manning=_manning_table(case), duration_h=t_h, out_min=float(np.median(np.diff(case.ts))) / 60.0,
             reservoir=dict(z=res.level_curve.tolist(), V=res.vol_curve.tolist(), t=res.t_in.tolist(), q=res.q_in.tolist(), z0=res.level0),
             breach=dict(line=conns[case.breach].tolist(), station=br.station, width=br.width, invert=br.invert, side=br.side, piping_coef=br.piping_coef, piping_level=br.piping_level,
                         formation_h=br.formation_h, weir_coef=br.weir_coef, trigger=br.trigger, top=br.top, from_top=br.from_top,
                         crest=dict(station=crest.station.tolist(), elevation=crest.elevation.tolist(), coef=crest.coef, design_head=crest.design_head)),
             bars={b: dict(line=conns[b].tolist(), crest=case.bar_weir(b)[0], coef=case.bar_weir(b)[1], design_head=getattr(case, 'bar_ogee', {}).get(b)) for b in case.bars})
    pathlib.Path(out).write_text(json.dumps(S)); print('wrote', out)


if __name__ == '__main__':
    if sys.argv[1] == 'export':
        from case import Case
        export(Case(sys.argv[2]), sys.argv[3])
