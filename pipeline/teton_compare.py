"""Compare a Teton run with the 1976 observations (Spero et al. 2022 Table 2, from Reclamation 1976 / USGS 1976). Usage: teton_compare.py SPEC.json [RESULT_NAME]
t = 0 is 11:00 on 5 June 1976 (the breach starts then and is complete at 11:57). Gauge positions are the paper's Table 3 (its latitude and longitude columns are swapped in the table).
Nothing here changes the run."""
import sys, json, numpy as np, rasterio
from rasterio.warp import transform
from spec_case import SpecCase
from case import RUNS
c = SpecCase(sys.argv[1]); c.use_own_mesh(); E = np.load(RUNS / ((sys.argv[2] if len(sys.argv) > 2 else c.key) + '.npz')); m = c.mesh
OBS = {  # name: (lat, lon, observed arrival clock h, observed max depth m or None)
    'Teton Canyon (4 km)': (43.9341, -111.5939, 12 + 5 / 60, 15.0), 'Teton Canyon Mouth (8 km)': (43.9338, -111.6664, 12 + 15 / 60, 12.0),
    'Wilford (13.5 km)': (43.9144, -111.6721, 12 + 45 / 60, 4.0), 'Sugar City (19.8 km)': (43.8633, -111.7601, 13.5, 3.0), 'Rexburg (24.6 km)': (43.8231, -111.7923, 14.5, 2.5)}
xy = np.column_stack([m.xc, m.yc]); real = m.area >= 1.0; dep = E['wmax'] - E['zmin']; arr = E['arr']
print('%-26s %-9s %-14s | %-9s %-9s | %s' % ('place', 'dist km', 'obs arrival', 'DamAstra', 'diff min', 'depth obs / ours (m)'))
for k, (la, lo, tobs, dobs) in OBS.items():
    x, y = transform('EPSG:4269', 'EPSG:32612', [lo], [la]); d = np.hypot(xy[:, 0] - x[0], xy[:, 1] - y[0]); d[~real] = 1e9
    near = np.argsort(d)[:9]; i = near[np.nanargmax(dep[near])]                       # deepest of the nearest 9 cells (a gauge sits in the channel)
    t = 11.0 + float(arr[i]) if np.isfinite(arr[i]) else np.nan
    print('%-26s %-9.1f %02d:%02d          | %02d:%02d     %+6.0f    | %.1f / %.1f' % (k, c.dist[i], int(tobs), round((tobs % 1) * 60), int(t), round((t % 1) * 60), (t - tobs) * 60, dobs, dep[i]))
print('peak outflow from the reservoir: %.0f m3/s (observed peak at Teton Canyon 65,129 m3/s; at Teton town 30,016)' % np.nanmax(E['res_q']))
print('section peaks (30-min means, 1.5 / 3 / 5 km): ' + ' / '.join('%.0f' % q for q in np.nanmax(np.abs(E['q_sec']), axis=0)) + ' m3/s')
print('flooded area %.0f km2; volume out of the reservoir %.0f Mm3 (documented 289-308 Mm3 stored)' % (m.area[(dep > 0.05) & real].sum() / 1e6, float(E['vol_in']) / 1e6))

# Second comparison, by DISTANCE ALONG THE FLOOD PATH instead of gauge cell: the paper's gauge coordinates lie 1-3 km from the observed distances (e.g. its 'Canyon Mouth'
# gauge is on the plain), so travel time and depth are read where the flood has travelled the observed distance (shortest path through flooded cells from the breach).
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
wet = real & (dep > 0.05); f = (m.fr >= 0) & wet[np.maximum(m.fl, 0)] & wet[np.maximum(m.fr, 0)]
w = np.hypot(*(xy[m.fl[f]] - xy[m.fr[f]]).T); G = coo_matrix((w, (m.fl[f], m.fr[f])), shape=(m.nc, m.nc)).tocsr(); G = G + G.T
src = int(np.argmin(np.where(wet, np.hypot(xy[:, 0] - c.c0[0], xy[:, 1] - c.c0[1]), 1e9))); pd = dijkstra(G, indices=src) / 1000.0
print('\nBy distance along the flood path (band +-0.5 km): earliest arrival and deepest cell in the band')
print('%-22s %-9s | %-9s %-9s | depth obs / ours' % ('place (observed km)', 'obs', 'DamAstra', 'diff min'))
for k, km, tobs, dobs in (('Teton Canyon', 4.0, 12 + 5 / 60, 15.0), ('Canyon mouth', 8.0, 12 + 15 / 60, 12.0), ('Teton town', 12.9, 12.5, 3.0), ('Wilford', 13.5, 12.75, 4.0), ('Sugar City', 19.8, 13.5, 3.0), ('Rexburg', 24.6, 14.5, 2.5)):
    b = wet & (np.abs(pd - km) < 0.5); t = 11.0 + float(np.nanmin(arr[b])) if b.any() else np.nan
    print('%-22s %02d:%02d     | %s %s | %.1f / %s' % ('%s (%.1f)' % (k, km), int(tobs), round((tobs % 1) * 60), ('%02d:%02d' % (int(t), round((t % 1) * 60))) if np.isfinite(t) else '  --  ', ('%+6.0f' % ((t - tobs) * 60)) if np.isfinite(t) else '   -- ', dobs, ('%.1f' % dep[b].max()) if b.any() else '--'))
