"""Sardoba: the modelled flood against the Sentinel-1 water map of 5 May 2020 (lock A6/A8). SPDX-License-Identifier: AGPL-3.0-only.
Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs with this tree's src on PYTHONPATH, DAMASTRA_RUNS pointing at the Sardoba runs.
The failure was at about 06:00 local on 1 May 2020 (UTC+5, 01:00 UTC) = run time 0; the radar pass was at 01:30 UTC on 5 May = +96.5 h. The model is read at
its snapshot nearest that time, never later, within 1 h (the runs end at 96 h, so +96.0 h; stated). Wet = depth over 0.05 m (design s3).
Scores over the model area where the water map is valid (not 255: permanent water and radar shadow masked): CSI = hits / (hits + misses + false alarms),
hit rate = hits / (hits + misses), false-alarm ratio = false alarms / (hits + false alarms), and the wet areas.
Post hoc (lock A15, declared): the same scores against the flood body (observed patches >= 1 km2) and the core (the largest body).
Usage: gs_sardoba_score.py RUN_KEY [RUN_KEY ...]   (case files under ~/DamAstra_data/global_south/sardoba/cases/<key>/case.json)"""
import sys, json
from pathlib import Path
import numpy as np, rasterio
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from spec_case import SpecCase
from case import RUNS

S = Path.home() / 'DamAstra_data' / 'global_south' / 'sardoba'; T_OBS = 96.5
with rasterio.open(S / 'observed' / 's1_20200505_water.tif') as r:
    W = r.read(1); TR = r.transform
ii, jj = np.nonzero(W != 255); px, py = rasterio.transform.xy(TR, ii, jj); obs = W[ii, jj] == 1; pix = abs(TR.a * TR.e)
# POST HOC (lock A15): the flood body (observed patches >= 1 km2) and the core (the largest connected observed body)
LAB, NL = ndi.label(W == 1); SZ = ndi.sum(W == 1, LAB, range(1, NL + 1)) * pix / 1e6
obs_body = np.isin(LAB[ii, jj], np.flatnonzero(SZ >= 1.0) + 1); obs_core = LAB[ii, jj] == (int(np.argmax(SZ)) + 1)
out = {}
for key in sys.argv[1:]:
    c = SpecCase(str(S / 'cases' / key / 'case.json')); c.use_own_mesh(); m = c.mesh; n = len(m.xc); E = np.load(RUNS / (key + '.npz'))
    ts = np.asarray(E['t_snap']); ok = np.flatnonzero(ts <= T_OBS + 1e-6); k = ok[np.argmin(T_OBS - ts[ok])]
    if T_OBS - ts[k] > 1.0: raise SystemExit('%s: no snapshot within 1 h before the radar pass (latest %.1f h)' % (key, ts[k]))
    wet_c = (E['z_snap'][k][:n] - m.cell_z[:n, 0]) > 0.05
    real = np.flatnonzero(m.area[:n] >= 1); d, idx = cKDTree(np.c_[m.xc[real], m.yc[real]]).query(np.c_[px, py])
    inside = d <= 1.5 * float(np.sqrt(np.median(m.area[real])))            # pixels outside the mesh are not scored
    mod = wet_c[real[idx]] & inside; o = obs & inside
    h = int((mod & o).sum()); mi = int((~mod & o).sum()); fa = int((mod & ~o).sum())
    rec = dict(snapshot_h=float(ts[k]), radar_h=T_OBS, CSI=round(h / max(h + mi + fa, 1), 3), hit_rate=round(h / max(h + mi, 1), 3), false_alarm_ratio=round(fa / max(h + fa, 1), 3),
               model_wet_km2=round(mod.sum() * pix / 1e6, 1), observed_water_km2=round(o.sum() * pix / 1e6, 1), infiltrated_Mm3=round(float(E['vol_inf']) / 1e6, 1) if 'vol_inf' in E.files else 0.0)
    def sc(o_):
        o_ = o_ & inside; h_ = int((mod & o_).sum()); m_ = int((~mod & o_).sum()); f_ = int((mod & ~o_).sum())
        return dict(CSI=round(h_ / max(h_ + m_ + f_, 1), 3), hit_rate=round(h_ / max(h_ + m_, 1), 3), false_alarm_ratio=round(f_ / max(h_ + f_, 1), 3), observed_km2=round(o_.sum() * pix / 1e6, 1))
    rec['post_hoc_A15'] = dict(flood_body_patches_ge_1km2=sc(obs_body), core_largest_body=sc(obs_core))
    out[key] = rec; print(key, rec, flush=True)
f = S / 'validation_S1_20200505.json'; prev = json.loads(f.read_text()) if f.exists() else {}; prev.update(out); f.write_text(json.dumps(prev, indent=1)); print('wrote', f)
