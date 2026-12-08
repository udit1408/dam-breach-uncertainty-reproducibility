"""Derna: the modelled flood against what was observed (Copernicus EMS EMSR696 AOI01, grading product v1, delivered 14 Sept 2023).
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs in ~/DamAstra_venv (flood_maps.pixels) with geopandas.
Inside the mapped area and the model area: observed flooded area (photo-interpretation) against modelled wet area (5 cm and 0.5 m), with
hit rate (observed flooded area the model wets), false-alarm ratio and critical success index (CSI); and the 876 destroyed and 3,100 damaged
buildings: the share inside the modelled flood and their modelled depths. Usage: gs_validate_derna.py CASE.json [CASE.json ...]"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))      # one code line (lock A5)
OBS = Path.home() / 'DamAstra_data' / 'global_south' / 'derna' / 'observed' / 'EMSR696_AOI01'


def main():
    import geopandas as gpd, rasterio.features
    from flood_maps import pixels
    out = {}
    for case in sys.argv[1:]:
        P = pixels(case); T = P['T']; crs = P['crs']; d = P['depth']; H, W = d.shape; px = abs(T.a * T.e)
        ev = gpd.read_file(OBS / 'EMSR696_AOI01_GRA_PRODUCT_observedEventA_v1.shp').to_crs(crs)
        aoi = gpd.read_file(OBS / 'EMSR696_AOI01_GRA_PRODUCT_areaOfInterestA_v1.shp').to_crs(crs)
        b = gpd.read_file(OBS / 'EMSR696_AOI01_GRA_PRODUCT_builtUpP_v1.shp').to_crs(crs)
        obs = rasterio.features.rasterize([(g, 1) for g in ev.geometry], out_shape=d.shape, transform=T).astype(bool)
        mask = rasterio.features.rasterize([(g, 1) for g in aoi.geometry], out_shape=d.shape, transform=T).astype(bool) & P['inside'] & ~P['sea']
        rec = dict(observed_km2=round(float((obs & mask).sum()) * px / 1e6, 2))
        for thr in (0.05, 0.5):
            mod = (d >= thr) & mask; tp = (mod & obs).sum(); fp = (mod & ~obs).sum(); fn = (~mod & obs & mask).sum()
            rec['depth_%g' % thr] = dict(model_km2=round(float(mod.sum()) * px / 1e6, 2), hit_rate=round(tp / max(tp + fn, 1), 3), false_alarm=round(fp / max(tp + fp, 1), 3), CSI=round(tp / max(tp + fp + fn, 1), 3))
        r, c = rasterio.transform.rowcol(T, b.geometry.x.values, b.geometry.y.values); r = np.asarray(r); c = np.asarray(c)
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W); inm = np.zeros(len(b), bool); inm[ok] = P['inside'][r[ok], c[ok]]
        dep = np.full(len(b), np.nan); dep[ok] = d[r[ok], c[ok]]
        for g in ('Destroyed', 'Damaged'):
            s = (b['damage_gra'] == g).values & inm; dd = dep[s]
            rec[g.lower()] = dict(n_in_model_area=int(s.sum()), share_wet=round(float((dd > 0.05).mean()) if s.any() else np.nan, 3),
                                  depth_median_m=round(float(np.median(dd)) if s.any() else np.nan, 2), depth_p90_m=round(float(np.percentile(dd, 90)) if s.any() else np.nan, 2))
        out[P['c'].key] = rec
        print(P['c'].key, json.dumps(rec))
    f = Path.home() / 'DamAstra_data' / 'global_south' / 'derna' / 'validation_EMSR696.json'; f.write_text(json.dumps(out, indent=1)); print('wrote', f)


if __name__ == '__main__':
    main()
