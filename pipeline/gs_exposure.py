"""Exposure for any run (Global South sites): people then and now, built-up land, and the zones (wet, H3+, arrival within 30/60/120 min of the
breach), as in machchhu_exposure.py. GHSL R2023A (the 100 m tile is found from the model area; several when it straddles tiles) and WorldPop
R2025A (constrained, 100 m) for the listed countries. SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar.
Runs in ~/DamAstra_analysis_venv with the pack worktree on the path. No caste variables.
Usage: gs_exposure.py OUT_JSON ISO3[,ISO3...] CASE.json [CASE.json ...]"""
import sys, json, zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))      # one code line (lock A5): this tree's own cases
from machchhu_exposure import layer_on
X = Path.home() / 'DamAstra_data' / 'exposure'
EPOCHS = (1975, 1990, 2000, 2010, 2020, 2025)


def tiles(P):
    from pyproj import Transformer
    tr = Transformer.from_crs(P['crs'], 'ESRI:54009', always_xy=True); T = P['T']; H, W = P['z'].shape; out = set()
    for a in (0, H - 1):
        for b in (0, W - 1):
            x, y = tr.transform(T.c + (b + 0.5) * T.a, T.f + (a + 0.5) * T.e); out.add('R%d_C%d' % (int((9000000 - y) // 1e6) + 1, int((x + 18041000) // 1e6) + 1))
    return sorted(out)


def ghsl_on(P, prod, ep, tl):
    acc = None
    for t in tl:
        z = X / 'GHSL' / 'R2023A' / ('GHS_%s_E%d_GLOBE_R2023A_54009_100_V1_0_%s.zip' % (prod, ep, t))
        if not z.exists(): continue
        try: a = layer_on(P, z, next(n for n in zipfile.ZipFile(z).namelist() if n.endswith('.tif')))
        except Exception: continue
        acc = a if acc is None else acc + a                                 # pixels outside a tile read as 0 there
    return acc


def main():
    from flood_maps import pixels, breach_start_h
    out_f = Path(sys.argv[1]); isos = sys.argv[2].split(','); res = json.loads(out_f.read_text()) if out_f.exists() else {}
    for case in sys.argv[3:]:
        P = pixels(case); E = P['E']; tb = breach_start_h(E) or 0.0; d = P['depth']; wet = d > 0; a = P['arr'] - tb
        zones = {'wet': wet, 'H3+': P['cls'] >= 3, 'arrive_30min': wet & (a >= 0) & (a <= 0.5), 'arrive_60min': wet & (a >= 0) & (a <= 1.0), 'arrive_120min': wet & (a >= 0) & (a <= 2.0)}
        tl = tiles(P); rec = dict(title=P['c'].S.get('title', P['c'].key), ghsl_tiles=tl, breach_start_h=round(tb, 2), area_km2={k: round(float(v.sum()) * P['res'] ** 2 / 1e6, 2) for k, v in zones.items()})
        for ep in EPOCHS:
            pop = ghsl_on(P, 'POP', ep, tl); bu = ghsl_on(P, 'BUILT_S', ep, tl)
            rec['people_GHSL_%d' % ep] = {k: round(float(pop[v].sum())) for k, v in zones.items()} if pop is not None else None
            rec['builtup_km2_GHSL_%d' % ep] = {k: round(float(bu[v].sum()) / 1e6, 3) for k, v in zones.items()} if bu is not None else None
        wp = None
        for iso in isos:
            f = X / 'WorldPop' / 'Global2_R2025A' / ('%s_pop_2025_CN_100m_R2025A_v1.tif' % iso.lower())
            try: w_ = layer_on(P, f); wp = w_ if wp is None else wp + w_
            except Exception: pass
        rec['people_WorldPop_2025'] = {k: round(float(wp[v].sum())) for k, v in zones.items()} if wp is not None else None
        res[P['c'].key] = rec
        g = lambda ep, z: '{:,}'.format(rec['people_GHSL_%d' % ep][z]) if rec['people_GHSL_%d' % ep] else 'n/a'
        print('%s | tiles %s | wet %.1f km2, H3+ %.1f km2 | people in H3+ 1975 -> 2025: %s -> %s; reached within 60 min: %s -> %s | WorldPop 2025 H3+ %s' % (
            P['c'].key, ','.join(tl), rec['area_km2']['wet'], rec['area_km2']['H3+'], g(1975, 'H3+'), g(2025, 'H3+'), g(1975, 'arrive_60min'), g(2025, 'arrive_60min'),
            '{:,}'.format(rec['people_WorldPop_2025']['H3+']) if rec['people_WorldPop_2025'] else 'n/a'), flush=True)
    out_f.write_text(json.dumps(res, indent=1)); print('wrote', out_f)


if __name__ == '__main__':
    main()
