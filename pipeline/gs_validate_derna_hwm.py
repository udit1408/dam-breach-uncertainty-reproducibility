"""Derna: modelled water levels at the 23 surveyed flood marks of Nemnem et al. (2025, Nat Commun 16:4191, Supplementary Table S2; the table's
"Eastings / Northings" columns hold latitude / longitude, and "flood height" is the water-surface elevation, as their Fig. 5 shows).
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs in ~/DamAstra_analysis_venv with the pack worktree on the path.
Strict scoring: the cell under each mark; a dry cell counts as its ground level. Also the highest level within one cell (a mark on a wall at the
street edge). Metrics as theirs: RMSE, MAE, bias, NSE, R2. Their result: RMSE 2.8 m, MAE 2.41 m, NSE 0.57, R2 0.79.
Usage: gs_validate_derna_hwm.py SI_TEXT CASE.json [CASE.json ...]  (SI_TEXT: the supplement as text, pdftotext -layout)"""
import sys, re, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))      # one code line (lock A5)


def marks(si_text):
    return [(m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4))) for l in open(si_text)
            for m in [re.match(r'\s*(FM\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', l)] if m]


def main():
    import rasterio
    from pyproj import Transformer
    from flood_maps import pixels
    rows = marks(sys.argv[1]); assert len(rows) == 23, len(rows)
    obs = np.array([r[3] for r in rows]); out = {}
    for case in sys.argv[2:]:
        P = pixels(case); T = P['T']; z = P['z']; d = P['depth']
        tr = Transformer.from_crs(4326, P['crs'], always_xy=True); xy = np.array([tr.transform(lon, lat) for _, lat, lon, _ in rows])
        r, c = [np.asarray(v) for v in rasterio.transform.rowcol(T, xy[:, 0], xy[:, 1])]
        exact = z[r, c] + d[r, c]; nb = []
        for a, b in zip(r, c):
            wz = z[max(a - 1, 0):a + 2, max(b - 1, 0):b + 2]; wd = d[max(a - 1, 0):a + 2, max(b - 1, 0):b + 2]; w = np.where(wd > 0, wz + wd, np.nan)
            nb.append(np.nanmax(w) if np.isfinite(w).any() else z[a, b])
        rec = {}
        for tag, sim in (('exact_cell', exact), ('within_one_cell', np.array(nb))):
            e = sim - obs
            rec[tag] = dict(rmse=round(float(np.sqrt(np.mean(e ** 2))), 2), mae=round(float(np.mean(np.abs(e))), 2), bias=round(float(e.mean()), 2),
                            nse=round(float(1 - np.sum(e ** 2) / np.sum((obs - obs.mean()) ** 2)), 2), r2=round(float(np.corrcoef(sim, obs)[0, 1] ** 2), 2), wet=int((d[r, c] > 0).sum()))
        out[P['c'].key] = rec; print(P['c'].key, json.dumps(rec))
    f = Path.home() / 'DamAstra_data' / 'global_south' / 'derna' / 'validation_HWM_Nemnem2025.json'; f.write_text(json.dumps(out, indent=1)); print('wrote', f)


if __name__ == '__main__':
    main()
