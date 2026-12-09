"""Import a HEC-RAS project as a DamAstra case. SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar.
Reads the project's INPUT files only (.prj, plan .p##, geometry .g##, unsteady flow .u##, .rasmap, terrain, land cover); no HEC-RAS result is needed, so a
project that has never been run in HEC-RAS can be imported. DamAstra then builds its own cells and subgrid tables on the terrain (own_mesh.py): by default at
HEC-RAS's own cell points (the project's 2D points, breaklines included), or on a regular grid at a spacing you choose (--cell).
Usage: hec_import.py PROJECT [--plan p01] [--breach NAME] [--area NAME] [--cell METRES] [--out case.json]
  PROJECT  the project folder, its .prj file, or a plan file (.p01)
Writes case.json (default ~/Documents/DamAstra/cases/<project>_<plan>/case.json; the HEC-RAS folder is never written to) and prints what was read, from
which file, and what could not be used. Format and limits: docs/HEC_IMPORT.md."""
import sys, re, json, argparse, datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))


class ImportError_(Exception):
    """The project cannot be imported as it is; the message says what to change."""


def _fixed(lines, k, n, w=8):
    """n numbers in w-character fields starting at line k (HEC-RAS text files)."""
    vals = []
    while len(vals) < n:
        if k >= len(lines): raise ImportError_('a number table ends early (wanted %d values)' % n)
        s = lines[k].rstrip('\r\n'); vals += [float(s[c:c + w]) for c in range(0, len(s), w) if s[c:c + w].strip()]; k += 1
    return vals[:n]


def _xy(lines, k, n):
    return np.array(_fixed(lines, k, 2 * n, 16)).reshape(-1, 2)


def _val(lines, tag, default=None):
    return next((l.split('=', 1)[1].strip() for l in lines if l.startswith(tag + '=')), default)


def _interval_s(s):
    m = re.match(r'\s*(\d+(?:\.\d+)?)\s*([A-Z]+)', s or '')
    if not m: raise ImportError_('time interval %r not understood' % s)
    return float(m.group(1)) * {'SEC': 1, 'MIN': 60, 'HOUR': 3600, 'DAY': 86400, 'WEEK': 604800}[next(k for k in ('SEC', 'MIN', 'HOUR', 'DAY', 'WEEK') if m.group(2).startswith(k))]


def find_project(path):
    """(project .prj file, plan extension or None) from a folder, a .prj file or a plan file."""
    p = Path(path).expanduser().resolve()
    if p.is_file() and re.fullmatch(r'\.p\d\d', p.suffix): plan = p.suffix[1:]; p = p.with_suffix('.prj')
    else: plan = None
    if p.is_dir():
        cands = [q for q in p.glob('*.prj') if q.read_text(errors='ignore').startswith('Proj Title=')]        # Projection.prj (ESRI WKT) is not a project
        if not cands: raise ImportError_('no HEC-RAS project (.prj starting with "Proj Title=") in %s' % p)
        if len(cands) > 1: raise ImportError_('several HEC-RAS projects in %s: %s; give the .prj file' % (p, ', '.join(q.name for q in cands)))
        p = cands[0]
    if not p.exists() or not p.read_text(errors='ignore').startswith('Proj Title='): raise ImportError_('%s is not a HEC-RAS project file' % p)
    return p, plan


class Project:
    def __init__(self, prj, plan=None):
        self.prj = prj; self.dir = prj.parent; self.stem = prj.stem; self.notes = []; self.used = {}
        P = prj.read_text(errors='ignore').splitlines(); self.title = _val(P, 'Proj Title', self.stem)
        if 'SI Units' not in P: raise ImportError_('the project is in US customary units; DamAstra imports SI projects only (convert it in HEC-RAS: Options > Convert Project Units)')
        plans = [l.split('=')[1].strip() for l in P if l.startswith('Plan File=')]
        self.plan = plan or _val(P, 'Current Plan') or (plans[0] if plans else None)
        if not self.plan: raise ImportError_('the project lists no plan')
        self.pfile = self.dir / ('%s.%s' % (self.stem, self.plan))
        if not self.pfile.exists(): raise ImportError_('plan file %s is missing' % self.pfile.name)
        self.p = self.pfile.read_text(errors='ignore').splitlines(); self.plan_title = _val(self.p, 'Plan Title', self.plan)
        self.gfile = self.dir / ('%s.%s' % (self.stem, _val(self.p, 'Geom File', 'g01'))); self.ufile = self.dir / ('%s.%s' % (self.stem, _val(self.p, 'Flow File', 'u01')))
        for f in (self.gfile, self.ufile):
            if not f.exists(): raise ImportError_('%s (named by plan %s) is missing' % (f.name, self.pfile.name))
        if self.ufile.suffix[1] != 'u': raise ImportError_('plan %s uses steady flow (%s); a dam break needs an unsteady flow file' % (self.pfile.name, self.ufile.name))
        self.g = self.gfile.read_text(errors='ignore').splitlines(); self.u = self.ufile.read_text(errors='ignore').splitlines()
        self.g01 = self.gfile                                            # for own_mesh.inputs (geometry text)
        self._areas(); self._connections()

    # ---- geometry
    def _areas(self):
        st = [k for k, l in enumerate(self.g) if l.startswith('Storage Area=')] + [len(self.g)]
        self.areas = {}
        for a, b in zip(st[:-1], st[1:]):
            nm = self.g[a].split('=', 1)[1].split(',')[0].strip(); is2d = any(l.startswith('Storage Area Is2D=') and l.split('=')[1].strip() == '-1' for l in self.g[a:b])
            self.areas[nm] = dict(two_d=is2d, lo=a, hi=b)
        if not any(v['two_d'] for v in self.areas.values()): raise ImportError_('the geometry %s has no 2D flow area' % self.gfile.name)
        if any(l.startswith('River Reach=') for l in self.g): self.notes.append('the geometry has 1D river reaches; they are not imported (DamAstra models the 2D area only)')

    def _connections(self):
        st = [k for k, l in enumerate(self.g) if l.startswith('Connection=')] + [len(self.g)]
        self.conns = {}
        for a, b in zip(st[:-1], st[1:]):
            blk = self.g[a:b]; nm = self.g[a].split('=', 1)[1].split(',')[0].strip()
            up = (_val(blk, 'Connection Up SA', '') or '').strip(); dn = (_val(blk, 'Connection Dn SA', '') or '').strip()
            j = next((k for k, l in enumerate(blk) if l.startswith('Connection Line=')), None)
            if j is None: self.notes.append('connection %s has no line; skipped' % nm); continue
            line = _xy(blk, j + 1, int(blk[j].split('=')[1]))
            j = next((k for k, l in enumerate(blk) if l.startswith('Conn Weir SE=')), None)
            se = np.array(_fixed(blk, j + 1, 2 * int(blk[j].split('=')[1]))).reshape(-1, 2) if j is not None else None
            coef = float(_val(blk, 'Conn Weir Coef', 'nan')); ogee = (_val(blk, 'Conn Weir Is Ogee', '0') or '0').strip() == '-1'
            self.conns[nm] = dict(up=up, dn=dn, line=line, se=se, coef=coef, design_head=float(_val(blk, 'Conn Weir Design EG')) if ogee else None)

    # ---- the breach and its area
    def choose(self, breach=None, area=None):
        locs = [l.split('=', 1)[1].split(',') for l in self.p if l.startswith('Breach Loc=')]
        active = [f for f in locs if len(f) > 4 and f[3].strip() == 'True']
        names = [f[4].strip() for f in active]
        if breach: names = [n for n in names if self._conn_name(n) == self._conn_name(breach)] or [breach]
        if not names: raise ImportError_('plan %s has no active breach ("Breach Loc" with breaching on); DamAstra imports dam-break plans' % self.pfile.name)
        if len(names) > 1: raise ImportError_('plan %s breaches %d structures (%s); choose one with --breach' % (self.pfile.name, len(names), ', '.join(names)))
        self.breach = self._conn_name(names[0]); c = self.conns[self.breach]
        two = {k for k, v in self.areas.items() if v['two_d']}
        side = [s for s in (c['dn'], c['up']) if s in two]
        if area:
            if area not in two: raise ImportError_('no 2D area %r in %s (2D areas: %s)' % (area, self.gfile.name, ', '.join(sorted(two))))
            if area not in side:
                feed = [k for k, v in self.conns.items() if area in (v['up'], v['dn'])]
                raise ImportError_('2D area %s is not below the breach (%s drains into %s); it receives water only over %s, which %s not breach. '
                                   'DamAstra imports the area the breach drains into' % (area, self.breach, ', '.join(side) or '-', ', '.join(feed) or 'no connection', 'does' if len(feed) == 1 else 'do'))
            side = [area]
        if not side: raise ImportError_('breach %s does not connect to a 2D flow area%s' % (self.breach, ' named %s' % area if area else ''))
        self.area_name = side[0]; other = c['up'] if self.area_name == c['dn'] else c['dn']
        if other in two: raise ImportError_('breach %s joins two 2D areas (%s, %s); DamAstra needs the reservoir as a storage area (level-volume curve)' % (self.breach, c['up'], c['dn']))
        if other not in self.areas: raise ImportError_('breach %s: upstream storage area %r not found in %s' % (self.breach, other, self.gfile.name))
        self.storage = other
        rest = sorted(two - {self.area_name})
        if rest: self.notes.append('2D area(s) %s not imported (only %s, which the breach drains into; import another with --area)' % (', '.join(rest), self.area_name))
        self.conn_area = {k: (v['dn'] if v['dn'] in two else v['up']) for k, v in self.conns.items()}
        self.bars = [k for k, v in self.conns.items() if k != self.breach and self.area_name in (v['up'], v['dn']) and (v['up'] in self.areas and v['dn'] in self.areas)]

    def _conn_name(self, n):
        n = n.strip(); hit = [k for k in self.conns if k == n] or [k for k in self.conns if k.startswith(n) or n.startswith(k)]   # the plan may truncate names
        if not hit: raise ImportError_('breach structure %r is not a connection in %s' % (n, self.gfile.name))
        return hit[0]

    # ---- breach, reservoir, outlets
    def breach_spec(self):
        geo = (_val(self.p, 'Breach Geom') or '').split(',')
        if len(geo) < 10: raise ImportError_('plan %s: breach geometry ("Breach Geom") incomplete' % self.pfile.name)
        num = lambda k: float(geo[k]) if geo[k].strip() else 0.0
        sta, wb, inv, zl, zr, cp, zc, tf, cw = num(0), num(1), num(2), num(3), num(4), num(6), num(7), num(8), num(9); pipe = geo[5].strip() == 'True'
        start = (_val(self.p, 'Breach Start') or '').split(',')
        if not start or start[0].strip() != 'True':
            raise ImportError_('plan %s: the breach starts at a set time; DamAstra imports breaches triggered by a water level (Breach Start: "WS Elev")' % self.pfile.name)
        meth = (_val(self.p, 'Breach Method', '0') or '0').strip()
        if meth != '0': self.notes.append('breach method %s in HEC-RAS (a regression); its entered breach dimensions are used as given' % meth)
        prog = (_val(self.p, 'Breach Progression', '') or '').strip()
        if prog not in ('', '0', '21'): self.notes.append('breach progression %r (HEC-RAS); DamAstra grows the breach in its own way over the formation time' % prog)
        c = self.conns[self.breach]
        if c['se'] is None: raise ImportError_('breach connection %s has no weir profile ("Conn Weir SE")' % self.breach)
        L = float(np.hypot(*np.diff(c['line'], axis=0).T).sum())
        if not 0 <= sta <= L + 1e-6: raise ImportError_('breach centre station %.1f m is beyond the connection line (%.1f m long)' % (sta, L))
        top = float(np.interp(sta, c['se'][:, 0], c['se'][:, 1]))
        self.used['breach'] = '%s (Breach Geom, Breach Start); weir profile from %s' % (self.pfile.name, self.gfile.name)
        return dict(line=c['line'].tolist(), station=sta, width=wb, invert=inv, side=0.5 * (zl + zr), piping_coef=cp, piping_level=zc, formation_h=tf, weir_coef=cw,
                    trigger=float(start[1]), top=top, from_top=not pipe,
                    crest=dict(station=c['se'][:, 0].tolist(), elevation=c['se'][:, 1].tolist(), coef=c['coef'], design_head=c['design_head']))

    def reservoir_spec(self):
        a = self.areas[self.storage]; blk = self.g[a['lo']:a['hi']]
        j = next((k for k, l in enumerate(blk) if l.startswith('Storage Area Vol Elev=')), None)
        if j is None: raise ImportError_('storage area %s has no elevation-volume curve ("Storage Area Vol Elev"); enter one in HEC-RAS or use the case editor' % self.storage)
        n = int(blk[j].split('=')[1]); zv = np.array(_fixed(blk, j + 1, 2 * n)).reshape(-1, 2); z, V = zv[:, 0], zv[:, 1] * 1e3     # HEC-RAS SI: 1000 m3
        z0l = next((l for l in self.u if l.startswith('Initial Storage Elev=') and l.split('=')[1].split(',')[0].strip() == self.storage), None)
        if z0l is None: raise ImportError_('%s gives no initial level for %s ("Initial Storage Elev")' % (self.ufile.name, self.storage))
        z0 = float(z0l.split(',')[1])
        # inflow: the boundary condition on the storage area (lateral or flow hydrograph); none = no inflow
        t, q = [0.0], [0.0]
        i = next((k for k, l in enumerate(self.u) if l.startswith('Boundary Location=') and len(l.split('=')[1].split(',')) > 5 and l.split('=')[1].split(',')[5].strip() == self.storage), None)
        if i is not None:
            end = next((k for k in range(i + 1, len(self.u)) if self.u[k].startswith('Boundary Location=')), len(self.u)); blk = self.u[i:end]
            if any(l.startswith('Use DSS=True') for l in blk): raise ImportError_('the inflow to %s is read from a DSS file; DamAstra needs it in the flow file (uncheck "Use DSS" in HEC-RAS, or give the inflow in the case editor)' % self.storage)
            j = next((k for k, l in enumerate(blk) if re.match(r'(Lateral Inflow |Flow |Uniform Lateral Inflow )?Hydrograph=', l)), None)
            if j is not None:
                n = int(blk[j].split('=')[1]); dt = _interval_s(_val(blk, 'Interval')); q = _fixed(blk, j + 1, n); t = list(np.arange(n) * dt)
                self.used['inflow'] = '%s (%s, every %g min)' % (self.ufile.name, blk[j].split('=')[0], dt / 60)
            elif any(l.startswith('Stage Hydrograph=') for l in blk): raise ImportError_('the storage area %s has a stage hydrograph; DamAstra needs an inflow hydrograph' % self.storage)
        if 'inflow' not in self.used: self.used['inflow'] = 'none (no inflow boundary on %s)' % self.storage
        if not z.min() <= z0 <= z.max(): raise ImportError_('initial level %.2f m is outside the storage curve (%.2f-%.2f m)' % (z0, z.min(), z.max()))
        self.used['reservoir'] = '%s (storage area %s, %d-point curve); initial level %.2f m from %s' % (self.gfile.name, self.storage, len(z), z0, self.ufile.name)
        return dict(z=z.tolist(), V=V.tolist(), t=[float(v) for v in t], q=[float(v) for v in q], z0=z0)

    def outlet_slopes(self, names):
        bl = re.findall(r'Boundary Location=[^\n]*?,\s*([^,\n]*?)\s*,[^,\n]*?,\s*(BC Line[^,\r\n]*?)[ \t]*(?:,[^\r\n]*)?\r?\n(\w[\w ]*?)=\s*([^\r\n]*)', '\n'.join(self.u))
        kind = {(ar.strip(), line.strip()): (k.strip(), v.strip()) for ar, line, k, v in bl}
        out = []
        for nm in names:
            k, v = kind.get((self.area_name, nm), (None, None))
            if k != 'Friction Slope':
                raise ImportError_('outlet %s of %s is %s; DamAstra imports normal-depth outlets (friction slope) only' % (nm or '(unnamed)', self.area_name, ('a "%s" boundary' % k) if k else 'without a boundary condition in %s' % self.ufile.name))
            s = float(v.split(',')[0])
            if not 1e-6 < s < 0.2: raise ImportError_('outlet %s: friction slope %g is not plausible' % (nm, s))
            out.append(s)
        return out

    # ---- terrain and roughness (from the .rasmap)
    def rasmap(self):
        f = self.dir / (self.stem + '.rasmap'); return f.read_text(errors='ignore') if f.exists() else ''

    def terrain(self):
        rm = self.rasmap(); tifs = []
        blk = rm[rm.find('<Terrains'):rm.find('</Terrains>')] if '<Terrains' in rm else ''
        for fn in re.findall(r'Type="TerrainLayer"[^>]*Filename="([^"]+)"', blk):
            h = (self.dir / fn.replace('\\', '/')).resolve(); tifs += sorted(h.parent.glob(h.stem + '.*.tif')) or sorted(h.parent.glob(h.stem + '*.tif'))
        if not tifs: tifs = sorted((self.dir / 'Terrain').glob('*.tif'))
        if not tifs: raise ImportError_('no terrain GeoTIFF found (the .rasmap terrain layer or a Terrain folder); DamAstra needs the terrain as GeoTIFF')
        import rasterio
        with rasterio.open(tifs[0]) as d:
            if d.crs is None or not d.crs.is_projected: raise ImportError_('terrain %s has no projected coordinate system; DamAstra works in metres' % tifs[0].name)
            self.crs = d.crs
        self.used['terrain'] = ', '.join(t.name for t in tifs); return [str(t) for t in tifs]

    def manning(self):
        rm = self.rasmap(); m = re.search(r'Type="LandCoverLayer"[^>]*Filename="([^"]+)"', rm); hdf = (self.dir / m.group(1).replace('\\', '/')).resolve() if m else None
        if hdf is None or not hdf.exists():
            lc = self.dir / 'Land Classification'; c = [q for q in lc.glob('*.hdf') if 'backup' not in q.name.lower()] if lc.exists() else []
            hdf = c[0] if len(c) == 1 else None
        a = self.areas[self.area_name]; blk = self.g[a['lo']:a['hi']]
        base = _val(blk, 'Storage Area Mannings')
        if hdf is not None and hdf.with_suffix('.tif').exists():
            import h5py
            with h5py.File(hdf, 'r') as f: table = {int(r[0]): float(v[1]) for r, v in zip(f['Raster Map'][:], f['Variables'][:])}
            self.used['roughness'] = 'land cover %s (%d classes)' % (hdf.name, len(table))
            if any(l.startswith('LCMann Region') or l.startswith('Storage Area Mann Region') for l in self.g): self.notes.append('calibration regions of Manning n in the geometry are not imported; the land-cover values are used')
            return {'raster': str(hdf.with_suffix('.tif')), 'table': {str(k): v for k, v in table.items()}, 'default': table.get(0, 0.06)}
        if base:
            n = float(base.split(',')[0]); self.used['roughness'] = 'one value, %.3f, from %s' % (n, self.gfile.name); return n
        self.notes.append('no land cover and no Manning n found: 0.06 everywhere; set it in case.json'); self.used['roughness'] = '0.06 (default)'; return 0.06

    def times(self):
        sd = (_val(self.p, 'Simulation Date') or '').split(',')
        if len(sd) < 4: raise ImportError_('plan %s has no simulation window ("Simulation Date")' % self.pfile.name)
        t0, t1 = (datetime.datetime.strptime(d.strip(), '%d%b%Y') + datetime.timedelta(hours=int(h.split(':')[0]), minutes=int(h.split(':')[1])) for d, h in ((sd[0], sd[1]), (sd[2], sd[3])))
        return t0, (t1 - t0).total_seconds() / 3600.0


def import_project(path, plan=None, breach=None, area=None, cell=None, out=None, name=None):
    from own_mesh import inputs
    prj, plan_ = find_project(path); P = Project(prj, plan or plan_); P.choose(breach, area)
    P.plans = [(l.split('=')[1].strip()) for l in prj.read_text(errors='ignore').splitlines() if l.startswith('Plan File=')]
    outline, points, cell0, bc, conns = inputs(P)
    names = getattr(P, 'bc_names', None) or []
    outl = bc if isinstance(bc, list) else [bc]
    if not len(outl) or (len(outl) == 1 and not len(outl[0])): raise ImportError_('2D area %s has no outlet (BC line); draw one in HEC-RAS' % P.area_name)
    slopes = P.outlet_slopes(names if names else [''] * len(outl))
    t0, dur = P.times()
    name = name or re.sub(r'[^\w]+', '_', '%s_%s' % (P.title, P.plan)).strip('_').lower()
    out = Path(out).expanduser() if out else Path.home() / 'Documents' / 'DamAstra' / 'cases' / name / 'case.json'
    S = dict(name=name, title='%s, plan %s (%s)' % (P.title, P.plan, P.plan_title), terrain=P.terrain(), cell=float(cell or cell0), outline=outline.tolist(),
             outlet=outl[0].tolist() if len(outl) == 1 else [o.tolist() for o in outl], slope=slopes[0] if len(slopes) == 1 else slopes,
             manning=P.manning(), duration_h=round(dur, 4), out_min=5.0, start_time_local=t0.strftime('%Y-%m-%d %H:%M'),
             reservoir=P.reservoir_spec(), breach=P.breach_spec(),
             bars={b: dict(line=P.conns[b]['line'].tolist(), crest=float(P.conns[b]['se'][:, 1].min()), coef=P.conns[b]['coef'], design_head=P.conns[b]['design_head']) for b in P.bars if P.conns[b]['se'] is not None})
    if cell: P.notes.append('cell points: a regular grid at %g m made by DamAstra (the project\'s own points are not used)' % float(cell))
    elif len(points): S['points'] = points.tolist()
    else: P.notes.append('the geometry has no computed 2D points; DamAstra makes a regular grid at %g m' % cell0)
    P.used.update(domain='%s, 2D area %s: outline %d vertices, %s, %d outlet line(s)' % (P.gfile.name, P.area_name, len(outline), ('%d cell points' % len(points)) if 'points' in S else 'regular grid', len(outl)),
                  outlets=', '.join('%s (slope %g)' % (n or 'line %d' % (i + 1), s) for i, (n, s) in enumerate(zip(names or [''] * len(slopes), slopes))),
                  simulation='%s, %.1f h from %s' % (P.pfile.name, dur, t0.strftime('%d %b %Y %H:%M')))
    if P.bars: P.used['other connections'] = ', '.join(P.bars) + ' (weirs that do not breach)'
    S['_about'] = 'Imported from HEC-RAS project %s, plan %s (%s), breach at %s into 2D area %s. Coordinates %s.' % (prj.name, P.plan, P.plan_title, P.breach, P.area_name, P.crs.to_string())
    S['source'] = dict(project=str(prj), plan=P.plan, read=P.used, notes=P.notes, imported_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(S, indent=1))
    return out, P


def main():
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0]); a.add_argument('project'); a.add_argument('--plan'); a.add_argument('--breach'); a.add_argument('--area')
    a.add_argument('--cell', type=float); a.add_argument('--out'); A = a.parse_args()
    try: out, P = import_project(A.project, A.plan, A.breach, A.area, A.cell, A.out)
    except ImportError_ as e: print('cannot import: %s' % e); sys.exit(2)
    print('wrote %s' % out)
    for k, v in P.used.items(): print('  %-17s %s' % (k, v))
    for n in P.notes: print('  note: %s' % n)


if __name__ == '__main__':
    main()
