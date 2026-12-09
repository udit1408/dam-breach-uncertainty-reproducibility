"""Teton high-water-mark audit (gate 1, docs/GATES_PLAN.md). For each mark used by teton_hwm.py: model maximum water surface (WSE) in the containing cell and its
range within a location-uncertainty envelope (30 and 60 m), 30 m DEM ground at the mark and its range in the envelope, observed WSE (feet NGVD29 x 0.3048 + 1.075 m),
and the plate frame used for the mark against the frame found by teton_atlas.find_frame. Question: can mark location, terrain or registration explain the +1.1 / +1.3 m
excess, or does it survive (hydraulic)? Usage: teton_hwm_audit.py RUN. Read-only."""
import sys, numpy as np, rasterio
from pathlib import Path
from rasterio.warp import transform
from scipy.spatial import cKDTree
from spec_case import SpecCase
from case import RUNS
import teton_hwm_marks as HWM
from teton_atlas import SHEETS
run = sys.argv[1]; c = SpecCase(str(Path.home() / 'DamAstra_runs/teton' / (run + '.json'))); c.use_own_mesh(); m = c.mesh; E = np.load(RUNS / (run + '.npz'))
real = m.area >= 1.0; ridx = np.flatnonzero(real); tree = cKDTree(np.column_stack([m.xc, m.yc])[real]); wse = E['wmax']; dep = wse - E['zmin']
ds = rasterio.open(Path.home() / 'DamAstra_runs/teton/teton_30m_utm12.tif'); z = ds.read(1).astype(float)
def ground(x, y):
    i, j = ds.index(x, y); return z[i, j] if 0 <= i < z.shape[0] and 0 <= j < z.shape[1] else np.nan
frames = HWM.frames()
print('%-4s %-7s %-7s %-7s %-7s | %-15s %-15s | %-7s %-7s' % ('sh', 'obs m', 'model', 'diff', 'ground', 'model WSE 30 m', 'model WSE 60 m', 'gnd-obs', 'depth'))
rows = []
for sh, px, py, ft in HWM.HW:
    cfg = SHEETS[sh]; l, r, t, b = frames[sh]
    lon = cfg['lon'][0] + (px - l) / (r - l) * (cfg['lon'][1] - cfg['lon'][0]); lat = cfg['lat'][0] - (py - t) / (b - t) * (cfg['lat'][0] - cfg['lat'][1])
    (x,), (y,) = transform('EPSG:4267', 'EPSG:32612', [lon], [lat]); k = ridx[tree.query([x, y])[1]]; obs = ft * 0.3048 + 1.075
    if dep[k] <= 0.05: continue
    env = {}
    for rad in (30, 60):
        kk = ridx[tree.query_ball_point([x, y], rad + 0.75 * np.sqrt(np.median(m.area[real])))]; kk = kk[dep[kk] > 0.05]; env[rad] = (wse[kk].min(), wse[kk].max())
    g = ground(x, y); rows.append((sh, wse[k] - obs, env[30][0] - obs, env[60][0] - obs, g - obs, dep[k]))
    print('%-4s %-7.1f %-7.1f %+-7.2f %-7.1f | %+.2f..%+.2f     %+.2f..%+.2f     | %+-7.2f %-7.2f' % (sh, obs, wse[k], wse[k] - obs, g, env[30][0] - obs, env[30][1] - obs, env[60][0] - obs, env[60][1] - obs, g - obs, dep[k]))
R = np.array([r_[1:] for r_ in rows], float); S = np.array([r_[0] for r_ in rows])
for sh in ('565', '568'):
    q = R[S == sh]
    print('sheet %s (%d wet marks): diff mean %+.2f m | lowest model WSE within 30 m: %+.2f | within 60 m: %+.2f | DEM ground - observed WSE: mean %+.2f m (marks under water by %.2f m on the 2015 DEM)' % (
        sh, len(q), q[:, 0].mean(), q[:, 1].mean(), q[:, 2].mean(), q[:, 3].mean(), -q[:, 3].mean()))
print('correlation of model excess with (DEM ground - observed WSE): r = %.2f' % np.corrcoef(R[:, 0], R[:, 3])[0, 1])
