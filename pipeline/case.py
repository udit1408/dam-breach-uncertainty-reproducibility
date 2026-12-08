"""One dam-break case, read from an accepted HEC-RAS result (read only): mesh, connections, boundary, reservoir record. Nothing here is set per dam."""
import numpy as np, h5py, pathlib, re, os
from damastra.em import PolyMesh
ROOT = pathlib.Path(os.environ.get('DAMASTRA_HDF_ROOT', '/Users/mirlab/final_100_dam_hdfs'))   # plan files; another Mac points it at its hash-checked copy (lock A10)
DEFAULT_SCENARIO = 'S_EG_03__S05-DF-PIP'
RUNS = pathlib.Path(os.environ.get('DAMASTRA_RUNS', str(pathlib.Path.home() / 'DamAstra_runs')))      # results folder; the Mac app points it at ~/Documents/DamAstra/runs
RUNS.mkdir(parents=True, exist_ok=True)
DAMS = {'chimanabai': 'SH Chimanabai', 'ingorala': 'Ingorala', 'thorali': 'Thorali MI Tank', 'virpur': 'Virpur'}
OUT = 'Results/Unsteady/Output/Output Blocks/'
CELLS = 'HW TW Segments/Tailwater Cells'


def storage_curve(g01, name):
    lines = g01.read_text(errors='ignore').splitlines()
    i = next(k for k, s in enumerate(lines) if s.startswith('Storage Area=' + name))
    j = next(k for k in range(i, len(lines)) if lines[k].startswith('Storage Area Vol Elev='))
    n = int(lines[j].split('=')[1]); vals = []; k = j + 1
    while len(vals) < 2 * n:
        s = lines[k].rstrip(); vals += [float(s[c:c + 8]) for c in range(0, len(s), 8) if s[c:c + 8].strip()]; k += 1   # fixed 8-char fields
    a = np.array(vals).reshape(-1, 2)
    return a[:, 0], a[:, 1] * 1e3                                           # level (m), volume (m3)


class Case:
    def __init__(self, key, scenario=None, area=None):
        scenario = scenario or os.environ.get('DAMASTRA_SCENARIO', DEFAULT_SCENARIO)     # e.g. an overtopping scenario for run and score
        self.key = key.lower().replace(' ', '_'); self.name = DAMS.get(key, key); self.dir = ROOT / self.name / scenario
        if scenario != DEFAULT_SCENARIO: self.key += '__' + scenario.split('__')[-1].lower()
        self.cell_factor = float(os.environ.get('DAMASTRA_CELL_FACTOR', '1'))      # gate 3: own mesh on a regular grid at factor x the plan's cell size (0.5 = half)
        self.refine = int(os.environ.get('DAMASTRA_REFINE', '0') or 0)                # number of midpoint refinements of the plan's points (1: half spacing, 2: quarter)                       # gate 3: the plan's own points plus the midpoints of neighbouring pairs (half spacing, breaklines kept)
        self.regular = not self.refine and (os.environ.get('DAMASTRA_REGULAR') == '1' or self.cell_factor != 1.0)   # regular grid (also at factor 1: control, same size, different layout)
        if self.regular: self.key += '__cf%g' % self.cell_factor
        if self.refine: self.key += '__ref' + ('' if self.refine == 1 else str(self.refine))
        self.hdf = next(self.dir.glob('*.p01.hdf')); stem = self.hdf.name.split('.')[0]
        plan_txt = (self.dir / (stem + '.p01')).read_text(errors='ignore')                              # the plan names its geometry and flow files
        named = lambda tag, d: (re.search(tag + r'=(\w+)', plan_txt).group(1) if re.search(tag + r'=(\w+)', plan_txt) else d)
        self.g01 = self.dir / (stem + '.' + named('Geom File', 'g01')); self.u01 = self.dir / (stem + '.' + named('Flow File', 'u01')); u01 = self.u01.read_text(errors='ignore')
        f = self.f = h5py.File(self.hdf, 'r'); self.u = f[OUT + 'Base Output/Unsteady Time Series']
        self.prof = f[OUT + 'DSS Profile Output/Unsteady Time Series']
        # 2D areas: a project can have several (Harnav-2: main dam and saddle dam each drain into their own). A Case is ONE area; the one holding the breach by default.
        self.areas = list(self.u['2D Flow Areas']); conns_all = list(self.u['SA 2D Area Conn'])
        gtxt = self.g01.read_text(errors='ignore'); self.conn_area = {}
        for cn in conns_all:
            blk = gtxt[gtxt.index('Connection=' + cn):].split('\nConnection=')[0]
            dn = re.search(r'Connection Dn SA=(.*)', blk).group(1).strip(); up = re.search(r'Connection Up SA=(.*)', blk).group(1).strip()
            self.conn_area[cn] = dn if dn in self.areas else up
        br = [c for c in conns_all if 'Breaching Variables' in self.prof['SA 2D Area Conn/' + c]]; assert len(br) == 1, br
        primary = self.conn_area[br[0]] if len(self.areas) > 1 else self.areas[0]
        area = area or os.environ.get('DAMASTRA_AREA'); self.area_name = area or primary; assert self.area_name in self.areas, (self.area_name, self.areas)
        if self.area_name != primary: self.key += '__' + re.sub(r'\W+', '', self.area_name).lower()
        conns = [c for c in conns_all if self.conn_area[c] == self.area_name]
        # outlet friction slope of THIS area: the flow file gives one per boundary line
        bl = re.findall(r'Boundary Location=[^\n]*?,\s*([^,\n]*?)\s*,[^,\n]*?,\s*(BC Line[^,\r\n]*?)[ \t]*(?:,[^\r\n]*)?\r?\nFriction Slope=\s*([0-9.]+(?:[eE][-+]?[0-9]+)?)', u01)
        mine = [float(sl) for ar, line, sl in bl if ar == self.area_name]
        self.slopes = {line.strip(): float(sl) for ar, line, sl in bl if ar == self.area_name}          # per outlet line; a per-face array is made in use_own_mesh when there are several
        self.slope = mine[0] if mine else float(re.search(r'Friction Slope=\s*([0-9.]+(?:[eE][-+]?[0-9]+)?)', u01).group(1))      # also 1.99652E-03 (Kantala)
        assert 1e-6 < self.slope < 0.2, 'outlet friction slope %r read from the flow file is not plausible' % self.slope
        self.mesh = PolyMesh.from_hec_hdf(str(self.hdf), self.area_name)
        self.geom = f['Geometry/2D Flow Areas/' + self.area_name]
        self.th = self.u['Time'][:] * 24.0; self.ts = self.th * 3600.0
        self.breach = br[0] if br[0] in conns else None; self.bars = [c for c in conns if c != br[0]]
        self.cells, self.flow = {}, {}
        for c in conns:
            g = self.u['SA 2D Area Conn/' + c]; cells = np.array([int(x.decode()) for x in g[CELLS][:]])
            self.cells[c] = cells; self.flow[c] = g['HW TW Segments/Flow'][:, :cells.size].astype(float)
        efa = f['Geometry/Boundary Condition Lines/External Faces'][:]; m = self.mesh
        lines_ = re.findall(r'BC Line Name=.*\nBC Line Storage Area=(.*)', gtxt); mine_ = [i for i, a in enumerate(lines_) if a.strip() == self.area_name]
        ef = efa['Face Index'][np.isin(efa['BC Line ID'], mine_)] if len(self.areas) > 1 else efa['Face Index']
        inv = -np.ones(int(m.face_id.max()) + 1, int); inv[m.face_id] = np.arange(m.nf); self.nd = inv[ef][inv[ef] >= 0]
        src = self.breach or max(self.bars, key=lambda b: np.abs(self.flow[b]).max())          # an area without breach: the strongest connection
        q = np.abs(self.flow[src]).sum(axis=0); q = q if q.sum() > 0 else np.ones_like(q)          # a connection that never flowed: its cells' mean
        xy = self.geom['Cells Center Coordinate'][:]; self.c0 = (xy[self.cells[src]] * q[:, None]).sum(axis=0) / q.sum()
        # comparison sections (within 1.5 / 3 / 5 km of the breach) and four stage cells: the deepest HEC cell in a ring at 0.6 / 1.4 / 2.8 / 5.3 km
        self.sec_km = np.array([1.5, 3.0, 5.0])
        n = self.geom['Cells Minimum Elevation'].shape[0]; self.ncell = n
        zmin = self.geom['Cells Minimum Elevation'][:].astype(float)
        hmax = f[OUT + 'Base Output/Summary Output/2D Flow Areas/' + self.area_name + '/Maximum Water Surface'][0][:n]
        self.zmin, self.hmax = zmin, hmax
        self.ok = (self.geom['Cells Surface Area'][:n] >= 1.0) & np.isfinite(zmin); self.xy = xy[:n]
        d = np.hypot(*(self.xy - self.c0).T) / 1000.0; depth = np.where(self.ok, hmax - zmin, 0.0)
        self.dist = d; self.pt_km = np.array([0.6, 1.4, 2.8, 5.3])
        self.pts = np.array([int(np.argmax(np.where(np.abs(d - k) < 0.15, depth, -1.0))) for k in self.pt_km])

    def use_own_mesh(self):
        """Replace HEC-RAS's mesh, outlet faces and connection cells by DamAstra's own (own_mesh.py). Cell i is the same point in both."""
        from own_mesh import own_mesh
        o = own_mesh(self); self.mesh = o['mesh']; self.nd = o['nd']; self.seg = o['seg']; n = self.ncell = len(self.mesh.xc)
        names = o.get('bc_names') or []
        if len(names) > 1:                                                 # several outlet lines: friction slope per outlet face (Wanakbori: 0.000500 and 0.000593)
            sl = np.zeros(self.mesh.nf); sl[self.nd] = [self.slopes[names[li]] for li in o['nd_line']]; self.slope = sl
        if self.regular or self.refine:                                      # a different point set: cell i is NOT HEC's cell i; rebuild the per-cell bookkeeping on our cells
            from scipy.spatial import cKDTree
            old = self.xy[self.pts]; m_ = self.mesh; self.xy = np.column_stack([m_.xc, m_.yc]); self.ok = m_.area >= 1.0; self.zmin = m_.cell_z[:, 0].astype(float)
            self.hmax = np.full(n, np.nan); self.dist = np.hypot(*(self.xy - self.c0).T) / 1000.0
            real = np.flatnonzero(self.ok); self.pts = real[cKDTree(self.xy[real]).query(old)[1]]
        else:
            for name in ('zmin', 'hmax', 'ok', 'xy', 'dist'):
                setattr(self, name, getattr(self, name)[:n])
        self.own_bottom = self.mesh.cell_z[:, 0]

    def reservoir_balance(self):
        """Net volume that left the reservoir in each output interval = integral of the inflow - change of storage (HEC's stage series and the g01 curve).
        The 30-min connection-flow samples need not integrate to it. Returns (t_s, volume per interval, m3)."""
        sa = [k for k in self.prof['Storage Areas'] if 'Storage Area Variables' in self.prof['Storage Areas/' + k]]; assert len(sa) == 1, sa
        sv = self.prof['Storage Areas/%s/Storage Area Variables' % sa[0]][:].astype(float)
        z, v = storage_curve(self.g01, sa[0]); V = np.interp(sv[:, 0], z, v); qin = sv[:, 2]
        tp = self.f[OUT + 'DSS Profile Output/Unsteady Time Series/Time'][:] * 86400.0      # this block can have its own interval
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (qin[1:] + qin[:-1]) * np.diff(tp))]) - (V - V[0])
        return self.ts, np.diff(np.interp(self.ts, tp, cum))

    def bar_weir(self, name):
        """(crest level, weir coefficient, segment lengths) of a connection without breach."""
        txt = self.g01.read_text(errors='ignore'); block = txt[txt.index('Connection=' + name):]
        C = float(re.search(r'Conn Weir Coef=\s*([0-9.]+)', block).group(1))
        part = block.split('\nConnection=')[0]
        self.bar_ogee = getattr(self, 'bar_ogee', {})
        self.bar_ogee[name] = float(re.search(r'Conn Weir Design EG=\s*([0-9.]+)', part).group(1)) if re.search(r'Conn Weir Is Ogee=\s*-1', part) else None
        sta = self.u['SA 2D Area Conn/%s/HW TW Segments/HW TW Station' % name][:].astype(float)
        se = block.index('Conn Weir SE='); lines = block[se:].splitlines(); n = int(lines[0].split('=')[1]); vals = []; k = 1
        while len(vals) < 2 * n:
            t = lines[k]; vals += [float(t[c:c + 8]) for c in range(0, len(t), 8) if t[c:c + 8].strip()]; k += 1
        return min(vals[1::2]), C, np.diff(sta)                             # crest = lowest station elevation


def _fixed(lines, k, n):
    """n numbers in 8-character fields starting at line k."""
    vals = []
    while len(vals) < n:
        s = lines[k]; vals += [float(s[c:c + 8]) for c in range(0, len(s), 8) if s[c:c + 8].strip()]; k += 1
    return vals


def breach_inputs(c):
    """DamAstra's own reservoir and breach for a case, from the plan, geometry and flow files (no results are read)."""
    from damastra.breach.engine import PipingBreach, Reservoir, CrestWeir
    if hasattr(c, 'breach_objects'): return c.breach_objects()            # a case built from a spec file (spec_case.py): no HEC-RAS text to read
    stem = c.hdf.name.split('.')[0]
    p = (c.dir / (stem + '.p01')).read_text(errors='ignore').splitlines()
    g = c.g01.read_text(errors='ignore').splitlines(); u = getattr(c, 'u01', c.dir / (stem + '.u01')).read_text(errors='ignore').splitlines()
    geo = next(l for l in p if l.startswith('Breach Geom=')).split('=')[1].split(',')
    pipe = geo[5].strip() == 'True'; num = lambda k_: float(geo[k_]) if geo[k_].strip() else 0.0
    sta, wb, inv, zl, zr, cp, zc, tf, cw = num(0), num(1), num(2), num(3), num(4), num(6), num(7), num(8), num(9)
    start = next(l for l in p if l.startswith('Breach Start=')).split('=')[1].split(','); assert start[0] == 'True'
    i = next(k for k, l in enumerate(g) if l.startswith('Connection=' + c.breach))
    j = next(k for k in range(i, len(g)) if g[k].startswith('Conn Weir SE=')); n = int(g[j].split('=')[1]); se = np.array(_fixed(g, j + 1, 2 * n)).reshape(-1, 2)
    br = PipingBreach(width=wb, invert=inv, side=0.5 * (zl + zr), piping_coef=cp, piping_level=zc, formation_h=tf, weir_coef=cw, trigger=float(start[1]),
                      top=float(np.interp(sta, se[:, 0], se[:, 1])), station=sta, from_top=not pipe)
    i0 = next(k for k, l in enumerate(g) if l.startswith('Connection=' + c.breach))
    coef = float(next(l for l in g[i0:] if l.startswith('Conn Weir Coef=')).split('=')[1])
    flags = {}
    for l in g[i0 + 1:]:
        if l.startswith('Connection='): break
        if l.startswith(('Conn Weir Is Ogee=', 'Conn Weir Design EG=')): k_, v_ = l.split('=', 1); flags[k_] = v_.strip()
    ogee = float(flags['Conn Weir Design EG']) if flags.get('Conn Weir Is Ogee') == '-1' else None
    crest = CrestWeir(se[:, 0], se[:, 1], coef, design_head=ogee)
    sa = getattr(c, 'storage_name', None) or next(k for k in c.prof['Storage Areas'] if 'Storage Area Variables' in c.prof['Storage Areas/' + k])
    zc_, vc = storage_curve(c.g01, sa)
    z0 = float(next(l for l in u if l.startswith('Initial Storage Elev=' + sa)).split(',')[1])
    i = next(k for k, l in enumerate(u) if l.startswith('Boundary Location=') and l.split('=')[1].split(',')[5].strip() == sa)
    step = next(l for l in u[i:] if l.startswith('Interval=')).split('=')[1]; dt = float(re.match(r'\d+', step).group()) * (3600 if 'HOUR' in step else 60)
    j = next(k for k in range(i, len(u)) if 'Hydrograph=' in u[k]); n = int(u[j].split('=')[1]); q = np.array(_fixed(u, j + 1, n))
    return br, Reservoir(zc_, vc, np.arange(n) * dt, q, z0), crest
