"""Nested-point version of a Teton spec: 15 m cells in the canyon, 30 m where the 90 m run was wet (plus a ring), 60 m beyond that, 90 m elsewhere.
Usage: teton_nested.py SPEC90.json [CANYON_KM] -> writes SPEC_nested.json (spec 'variable': true -> Voronoi mesh builder)"""
import sys, json, numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from matplotlib.path import Path as MP
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from spec_case import SpecCase
from case import RUNS
sp = Path(sys.argv[1]); canyon_km = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
c = SpecCase(sp); c.use_own_mesh(); E = np.load(RUNS / (c.key + '.npz')); m = c.mesh
wet = ((E['wmax'] - E['zmin']) > 0.05) & (m.area >= 1.0); xy = np.column_stack([m.xc, m.yc]); d = cKDTree(xy[wet]).query(xy)[0]
S = c.S; outline = np.asarray(S['outline'], float); path = MP(outline); x0, y0 = outline.min(axis=0); x1, y1 = outline.max(axis=0)
tw = cKDTree(xy[wet]); c0 = c.c0
tiers = [(15.0, lambda P: (tw.query(P)[0] <= 120) & (np.hypot(*(P - c0).T) <= canyon_km * 1000)), (30.0, lambda P: tw.query(P)[0] <= 450), (60.0, lambda P: tw.query(P)[0] <= 1800), (90.0, lambda P: np.ones(len(P), bool))]
import os; MODE = os.environ.get('MIX')                                  # mixed-mesh convergence tests: C30P90 = 30 m within 6 km of the breach, 90 m elsewhere; C90P30 = 90 m within 6 km, 30 m (where wet, +450 m) beyond
if MODE == 'C30P90': tiers = [(30.0, lambda P: (tw.query(P)[0] <= 450) & (np.hypot(*(P - c0).T) <= 6000)), (90.0, lambda P: np.ones(len(P), bool))]
if MODE == 'C90P30': tiers = [(30.0, lambda P: (tw.query(P)[0] <= 450) & (np.hypot(*(P - c0).T) > 6000)), (90.0, lambda P: np.ones(len(P), bool))]
pts = np.zeros((0, 2)); lev = np.zeros(0)
for k, (h, zone) in enumerate(tiers):
    gx, gy = np.meshgrid(np.arange(x0 + 0.5 * h, x1, h), np.arange(y0 + 0.5 * h, y1, h)); P = np.column_stack([gx.ravel(), gy.ravel()])
    P = P[path.contains_points(P)]; P = P[zone(P)]
    if k > 0 and len(pts):                                              # outside every finer zone, and not crowding a finer point
        fin = np.zeros(len(P), bool)
        for hk, zk in tiers[:k]: fin |= zk(P)
        P = P[~fin]
        if len(P): P = P[cKDTree(pts).query(P)[0] >= 0.7 * h]
    print('tier %4.0f m: %d points' % (h, len(P))); pts = np.vstack([pts, P])
S = dict(S); S['name'] = S['name'] + '_nested' + ('' if canyon_km == 5.0 else '_c%g' % canyon_km) + ('_' + MODE if MODE else ''); S['points'] = pts.tolist(); S['variable'] = True; S['cell'] = 30.0
out = sp.with_name(S['name'] + '.json'); out.write_text(json.dumps(S)); print('wrote', out, len(pts), 'cells')
