"""Teton arrival times at named places, read from the level recorded every 5 min in the cell containing each place (spec 'gauges'), against the observed ranges of the sources.
Usage: teton_arrival.py RESULT_NAME      t = 0 is 11:00 on 5 June 1976 (our run start; the dam breached at 11:57 by Reclamation).
Model times: FIRST WATER = depth first above 5 cm (includes the early piping seepage, which observers did not record as the flood); WAVE = depth first above 50 % of its maximum
(the surge the observers describe); PEAK = time of the maximum level. Observed ranges: Reclamation 'Flood travel time' sheet (breach 11:57; Wilford 12:15, Sugar City 13:00,
Rexburg 14:30 with an initial wave of 10-15 ft and 5-6 ft after), USGS via Spero et al. 2022 Table 2 (Teton Canyon 12:05, mouth 12:10-12:20, Teton town 12:30, Wilford 12:45,
Sugar City 13:30, Rexburg 14:30). The two sources differ by 30 min at Wilford and Sugar City. Times are rounded by their authors to 5 min or more."""
import os, sys, numpy as np
from pathlib import Path
from spec_case import SpecCase
from case import RUNS
OBS = {'Teton Canyon (4 km)': (12 + 5 / 60, 12 + 5 / 60, '12:05 (USGS; 8 min after breach)'), 'Teton Canyon Mouth (8 km)': (12 + 10 / 60, 12 + 20 / 60, '12:10-12:20 (Spero Table 2)'),
       'Wilford (13.5 km)': (12.25, 12.75, '12:15 Reclamation, 12:45 Spero'), 'Sugar City (19.8 km)': (13.0, 13.5, '13:00 Reclamation, 13:30 Spero'), 'Rexburg (24.6 km)': (14.5, 14.5, '14:30 (both)')}
name = sys.argv[1]; D = str(Path(os.environ.get('DAMASTRA_TETON_DIR', Path.home() / 'DamAstra_runs' / 'teton'))) + '/'; c = SpecCase(D + name + '.json'); c.use_own_mesh(); E = np.load(RUNS / (name + '.npz'))
w = E['wse_pts']; t = 11.0 + E['t_h']; ck = lambda h: '%02d:%02d' % (int(h), round((h % 1) * 60)) if np.isfinite(h) else ' -- '
print('%-26s %-33s | %-6s %-6s %-6s | diff to nearest end of observed range, min: first / wave / peak | max depth m' % ('place', 'observed', 'first', 'wave', 'peak'))
for j, nm in enumerate(c.gauge_names):
    dep = w[:, j] - c.zmin[c.pts[j]]; mx = dep.max(); lo, hi, txt = OBS[nm]
    first = t[np.argmax(dep > 0.05)] if mx > 0.05 else np.nan; wave = t[np.argmax(dep >= 0.5 * mx)] if mx > 0.05 else np.nan; pk = t[int(np.argmax(dep))]
    d = lambda x: (x - lo) * 60 if x < lo else ((x - hi) * 60 if x > hi else 0.0)
    print('%-26s %-33s | %-6s %-6s %-6s | %+5.0f / %+5.0f / %+5.0f | %.1f' % (nm, txt, ck(first), ck(wave), ck(pk), d(first), d(wave), d(pk), mx))
