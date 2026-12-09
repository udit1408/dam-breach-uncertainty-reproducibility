"""Machchhu II: who and what lies in the flood of each run (people then and now, built-up land, Morbi town), and how fast it arrives.
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs in ~/DamAstra_venv with PYTHONPATH=<pack worktree>/src
and cases/ of the pack worktree on sys.path (flood_maps.pixels); GHSL read from the downloaded zips; WorldPop 2025 India. No caste variables.
Zones on the terrain pixels (30 m) of each run: wet (5 cm), H3+ (CWC class from depth and velocity), and arrival within 30 / 60 / 120 min of the
breach start (wet before the breach is excluded from the arrival zones). Each 100 m population / built-up pixel counts the share of its area
in the zone. Morbi town: within 4 km of 70.837 E 22.817 N (town centre).
Usage: machchhu_exposure.py CASE.json [CASE.json ...]  -> results/exposure/machchhu.json"""
import sys, json, zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))      # one code line (lock A5)
X = Path.home() / 'DamAstra_data' / 'exposure'
EPOCHS = (1975, 1990, 2000, 2010, 2020, 2025)


def layer_on(P, src_path, inner=None):
    """Sum-preserving: each fine (30 m) pixel takes 1/n of the coarse pixel it falls in, so zone sums = share of the coarse value in the zone."""
    import rasterio
    from rasterio.warp import transform
    p = 'zip://%s!/%s' % (src_path, inner) if inner else str(src_path)
    with rasterio.open(p) as s:
        H, W = P['z'].shape; T = P['T']; J, I = np.meshgrid(np.arange(W), np.arange(H))
        x, y = transform(P['crs'], s.crs, (T.c + (J.ravel() + 0.5) * T.a).tolist(), (T.f + (I.ravel() + 0.5) * T.e).tolist())
        from rasterio.transform import rowcol
        r, c = rowcol(s.transform, np.asarray(x), np.asarray(y)); r = np.asarray(r); c = np.asarray(c)
        r0, r1, c0, c1 = r.min(), r.max(), c.min(), c.max()
        a = s.read(1, window=((r0, r1 + 1), (c0, c1 + 1))).astype(float); a[~np.isfinite(a) | (a < 0)] = 0.0
        if s.nodata is not None: a[a == s.nodata] = 0.0
        key = (r - r0) * (c1 - c0 + 1) + (c - c0); cnt = np.bincount(key, minlength=a.size)
        return (a.ravel()[key] / np.maximum(cnt[key], 1)).reshape(H, W)


def ghsl_on(P, prod, ep):
    z = X / 'GHSL' / 'R2023A' / ('GHS_%s_E%d_GLOBE_R2023A_54009_100_V1_0_R7_C25.zip' % (prod, ep))
    return layer_on(P, z, next(n for n in zipfile.ZipFile(z).namelist() if n.endswith('.tif')))


def main():
    from flood_maps import pixels, breach_start_h
    from rasterio.warp import transform
    out = {}
    for case in sys.argv[1:]:
        P = pixels(case); E = P['E']; tb = breach_start_h(E) or 0.0; d = P['depth']; wet = d > 0
        a = P['arr'] - tb; T = P['T']; H, W = d.shape
        J, I = np.meshgrid(np.arange(W), np.arange(H)); mx, my = transform('EPSG:4326', P['crs'], [70.837], [22.817])
        morbi = np.hypot(T.c + (J + 0.5) * T.a - mx[0], T.f + (I + 0.5) * T.e - my[0]) < 4000
        zones = {'wet': wet, 'H3+': P['cls'] >= 3, 'arrive_30min': wet & (a >= 0) & (a <= 0.5), 'arrive_60min': wet & (a >= 0) & (a <= 1.0), 'arrive_120min': wet & (a >= 0) & (a <= 2.0)}
        rec = dict(title=P['c'].S.get('title', P['c'].key), breach_start_h=round(tb, 2), area_km2={k: round(float(v.sum()) * P['res'] ** 2 / 1e6, 1) for k, v in zones.items()})
        for ep in EPOCHS:
            pop = ghsl_on(P, 'POP', ep); bu = ghsl_on(P, 'BUILT_S', ep)
            rec['people_GHSL_%d' % ep] = {k: round(float(pop[v].sum())) for k, v in zones.items()}
            rec['people_GHSL_%d_Morbi' % ep] = {k: round(float(pop[v & morbi].sum())) for k, v in zones.items()}
            rec['builtup_km2_GHSL_%d' % ep] = {k: round(float(bu[v].sum()) / 1e6, 2) for k, v in zones.items()}
        wp = layer_on(P, X / 'WorldPop' / 'Global2_R2025A' / 'ind_pop_2025_CN_100m_R2025A_v1.tif')
        rec['people_WorldPop_2025'] = {k: round(float(wp[v].sum())) for k, v in zones.items()}
        out[P['c'].key] = rec
        print('%s | breach %.2f h | wet %.0f km2, H3+ %.0f km2 | people GHSL 1975 -> 2025 in H3+: %s -> %s (Morbi %s -> %s); within 60 min: %s -> %s | WorldPop 2025 H3+ %s' % (
            P['c'].key, tb, rec['area_km2']['wet'], rec['area_km2']['H3+'], '{:,}'.format(rec['people_GHSL_1975']['H3+']), '{:,}'.format(rec['people_GHSL_2025']['H3+']),
            '{:,}'.format(rec['people_GHSL_1975_Morbi']['H3+']), '{:,}'.format(rec['people_GHSL_2025_Morbi']['H3+']),
            '{:,}'.format(rec['people_GHSL_1975']['arrive_60min']), '{:,}'.format(rec['people_GHSL_2025']['arrive_60min']), '{:,}'.format(rec['people_WorldPop_2025']['H3+'])), flush=True)
    o = Path(__file__).resolve().parent.parent / 'results' / 'exposure'; o.mkdir(parents=True, exist_ok=True)
    f = o / 'machchhu.json'; old = json.loads(f.read_text()) if f.exists() else {}; old.update(out); f.write_text(json.dumps(old, indent=1)); print('wrote', f)


if __name__ == '__main__':
    main()
