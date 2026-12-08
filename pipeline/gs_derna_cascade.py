"""Derna in cascade: split a full Derna pack (built with DERNA_KEEP_BILAD=1, Al-Bilad left in the terrain) into two packs run as a chain:
  pack_up:    Abu Mansour reservoir -> 2D area from Abu Mansour down to the head of Al-Bilad's pool (its only outlet: the edge into the pool);
  pack_bilad: Al-Bilad reservoir (the pool, storage from the DEM) -> 2D area from Al-Bilad through the city to the sea.
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs in ~/DamAstra_analysis_venv.
Al-Bilad (World Bank / UNESCO / ICOLD "Breaking Point", Table 2.2): rockfill, crest 45.0 m, 100 m long, 26 m above the wadi bed; morning-glory spillway
crest 41.0 m, 350 m3/s at 43.4 m; storage 1.15 Mm3 at 41 m. The dam is placed where the DEM shows the embankment (highest wadi-centre ground within
250 m of 32.7531 N 22.6314 E); its line runs square to the wadi and ends where the ground reaches the crest (FIX_CONNECTION rule 3).
The pool: ground below 46 m upstream of the dam line, connected to the dam (above 46 m the storage curve is extended along the DEM).
Approximation (stated): the pool is a level pool; it does not push water back into the reach above (the outlet there is a normal-depth edge).
Breach of Al-Bilad (docs/EXPERIMENT_DESIGN.md, lock A5): CWC (2018) = Froehlich (2016a) overtopping (damastra.breach.relations, k 1.5, side 1.0), Vw = pool
storage above the invert at the failure level; it fails in turn, when the pool reaches its top (level trigger at 45 m: overtopping when the level reaches the
top of dam, the common rule; its failure time is not observed). Invert = the pool floor. Width not measurable on the 10 m Sentinel-2 scenes (see SOURCES.md).
Usage: gs_derna_cascade.py [FULL_PACK_DIR]   without an argument the full pack is built by gs_derna_pack.py (DERNA_KEEP_BILAD=1) in a temporary folder,
split, and the temporary folder removed (one current copy: pack_up and pack_bilad)."""
import sys, os, json, csv, shutil, subprocess, tempfile
from pathlib import Path
import numpy as np, rasterio, rasterio.features
import geopandas as gpd
from shapely.geometry import LineString, Polygon, Point, shape, mapping
from shapely.ops import linemerge, unary_union, substring
from scipy import ndimage

G = Path.home() / 'DamAstra_data' / 'global_south' / 'derna'
CREST_B, SPILL_B, SPILL_QB, SPILL_HB, POOL_TOP = 45.0, 41.0, 350.0, 2.4, 46.0
AL_BILAD = (22.6314, 32.7531)


def stretches(mask, P_, minlen=150.0):
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]: j += 1
            if (j - i) * 30 >= minlen: runs.append(LineString([(P_[k].x, P_[k].y) for k in range(i, j + 1)]))
            i = j + 1
        else: i += 1
    return runs


def main():
    if len(sys.argv) > 1: split(Path(sys.argv[1])); return
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, DERNA_KEEP_BILAD='1', DERNA_OUT=td)
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'gs_derna_pack.py')], env=env, check=True, cwd=str(Path(__file__).resolve().parent))
        split(Path(td))


def split(full):
    from damastra.breach.relations import CWCEarthenBreach
    terrain = [r for r in csv.reader(open(full / 'se_c.csv'))][1][2].split(',')[0]          # the terrain product the full pack used (gs_dem)
    src = rasterio.open(full / 'dem.tif'); z = src.read(1).astype(float); z[z < -1000] = np.nan; T = src.transform; CRS = src.crs.to_string(); px = abs(T.a * T.e)
    Gj = json.load(open(full / 'geometry.geojson')); F = {}
    for f in Gj['features']: F.setdefault(f['properties']['role'], []).append(f)
    dom = shape(F['domain'][0]['geometry'])
    L = {f['id']: f for f in json.load(open(G / 'osm.json'))}
    ll = lambda g: gpd.GeoSeries([g], crs='EPSG:4326').to_crs(CRS)[0]
    wadi = ll(linemerge([LineString(L[k]['coords']) for k in (224899242, 1207020859)])); bil = ll(Point(*AL_BILAD))
    zs = lambda p: z[rasterio.transform.rowcol(T, p.x, p.y)]
    # the dam: the embankment's highest wadi-centre ground within 250 m of the recorded position
    s0 = wadi.project(bil); ss = np.arange(max(s0 - 250, 0), s0 + 250, 10.0); zz = np.array([zs(wadi.interpolate(v)) for v in ss]); s_d = float(ss[int(np.nanargmax(zz))])
    p0 = wadi.interpolate(s_d); a_, b_ = wadi.interpolate(max(s_d - 20, 0)), wadi.interpolate(s_d + 20); t_ = np.array([b_.x - a_.x, b_.y - a_.y]); t_ /= np.hypot(*t_); n_ = np.array([-t_[1], t_[0]])
    far = [(p0.x + o * n_[0], p0.y + o * n_[1]) for o in np.arange(-400, 401, 5.0)]; zf = np.array([zs(Point(*q)) for q in far]); i0 = int(np.nanargmin(np.abs(np.arange(-400, 401, 5.0))))
    lo, hi = i0, i0
    while lo > 0 and zf[lo - 1] < CREST_B: lo -= 1
    while hi < len(zf) - 1 and zf[hi + 1] < CREST_B: hi += 1
    dline = LineString([far[max(lo - 1, 0)], far[min(hi + 1, len(far) - 1)]])                     # rule 3: ends where the ground reaches the crest
    # sides: upstream = towards Abu Mansour along the wadi
    up_pt = wadi.interpolate(max(s_d - 300, 0)); sgn = np.sign(np.dot([up_pt.x - p0.x, up_pt.y - p0.y], t_)) or -1.0
    R_ = 30000; d0 = np.array([p0.x, p0.y])
    half_up = Polygon([tuple(d0 - R_ * n_), tuple(d0 + R_ * n_), tuple(d0 + R_ * n_ + sgn * R_ * t_), tuple(d0 - R_ * n_ + sgn * R_ * t_)])
    half_dn = Polygon([tuple(d0 - R_ * n_), tuple(d0 + R_ * n_), tuple(d0 + R_ * n_ - sgn * R_ * t_), tuple(d0 - R_ * n_ - sgn * R_ * t_)])
    # the pool: ground below POOL_TOP on the upstream side, connected to the dam
    upm = rasterio.features.rasterize([(half_up.intersection(dom), 1)], out_shape=z.shape, transform=T).astype(bool)
    lab, _ = ndimage.label((z < POOL_TOP) & upm & np.isfinite(z)); r_, c_ = rasterio.transform.rowcol(T, *(d0 + sgn * 40 * t_))
    win = lab[r_ - 3:r_ + 4, c_ - 3:c_ + 4]; ids = win[win > 0]; poolm = lab == np.bincount(ids).argmax()
    pool = max([shape(g) for g, v in rasterio.features.shapes(poolm.astype(np.uint8), mask=poolm, transform=T) if v == 1], key=lambda g: g.area).buffer(30).buffer(-15)
    pool = pool.intersection(half_up.buffer(-5)); pool = max(pool.geoms, key=lambda g: g.area) if pool.geom_type == 'MultiPolygon' else pool
    # area 1: the full area upstream of the pool; its outlet is its edge along the pool
    d1 = dom.intersection(half_up).difference(pool.buffer(15)); d1 = max(d1.geoms, key=lambda g: g.area) if d1.geom_type == 'MultiPolygon' else d1; d1 = Polygon(d1.exterior).simplify(15)
    ex1 = LineString(list(d1.exterior.coords)); P1 = [ex1.interpolate(i * 30) for i in range(int(ex1.length // 30))]
    out1 = stretches(np.array([pool.distance(p) < 45 for p in P1]), P1, 60.0)
    # area 2: downstream of the dam line; its dam axis is its edge along the dam line; outlets: the coast as in the full pack
    d2 = dom.intersection(half_dn); d2 = max(d2.geoms, key=lambda g: g.area) if d2.geom_type == 'MultiPolygon' else d2; d2 = Polygon(d2.exterior).simplify(10)
    ring = list(d2.exterior.coords)[:-1]; k_ = int(np.argmax([dline.distance(Point(c)) for c in ring])); ext = LineString(ring[k_:] + ring[:k_ + 1]).segmentize(5)
    sel = [ext.project(Point(c)) for c in ext.coords if dline.buffer(12).contains(Point(c))]; ax2 = substring(ext, min(sel), max(sel))
    a0 = np.array(ax2.coords[0]); dn = -sgn * t_                                                     # HEC convention: left abutment first, looking downstream
    if (dn[0] * (a0[1] - d0[1]) - dn[1] * (a0[0] - d0[0])) < 0: ax2 = LineString(list(ax2.coords)[::-1])
    sa = np.arange(0, ax2.length, 5.0); za = np.array([zs(ax2.interpolate(v)) for v in sa]); s_riv = float(sa[int(np.nanargmin(za))])
    Lsp = SPILL_QB / (1.44 * SPILL_HB ** 1.5); cand = []
    for a in np.arange(3.0, max(ax2.length - Lsp - 3.0, 3.1), 3.0):                                # spillway (a shaft in the pool, tunnel under the dam): where the ground is lowest;
        cand.append((float(np.nanmax(za[(sa >= a) & (sa <= a + Lsp)])) >= SPILL_B - 0.5, float(np.nanmax(za[(sa >= a) & (sa <= a + Lsp)])), a))   # once the breach opens, the breach takes that stretch over
    sp_bad, _, sp0 = min(cand) if cand else (True, 0, 0.0); sp1 = sp0 + Lsp
    ranges = [r for r in (dict(from_m=0.0, to_m=sp0, type='earthen', crest_m=CREST_B), dict(from_m=sp0, to_m=sp1, type='ogee', crest_m=SPILL_B), dict(from_m=sp1, to_m=ax2.length, type='earthen', crest_m=CREST_B)) if r['to_m'] - r['from_m'] > 0.5]
    out2 = [shape(f['geometry']).intersection(d2.buffer(5)) for f in F.get('outlet', [])]; out2 = [g for g in out2 if not g.is_empty and g.length > 100]
    out2 = [max(g.geoms, key=lambda q: q.length) if g.geom_type == 'MultiLineString' else g for g in out2]
    # storage of the pool from the DEM, up to 60 m (above POOL_TOP: the DEM within 400 m of the pool, upstream side)
    ext_m = rasterio.features.rasterize([(pool.buffer(400).intersection(half_up), 1)], out_shape=z.shape, transform=T).astype(bool) & np.isfinite(z)
    zr = z[ext_m]; bed = float(np.nanmin(z[poolm])); lv = np.round(np.arange(np.floor(bed), 60.01, 0.25), 2); V = np.array([np.sum(np.clip(l - zr, 0, None)) * px for l in lv])
    v41 = float(np.interp(SPILL_B, lv, V)); v45 = float(np.interp(CREST_B, lv, V))
    # breach: CWC 2018 overtopping at the failure level (the top, 45 m); invert = the pool floor (V = 0 there)
    g_ = CWCEarthenBreach('overtopping').geometry(CREST_B, bed, v45); hb, Bavg, bw, tf, side = g_.h_b_m, g_.b_avg_m, g_.bottom_width_m, g_.formation_time_h, g_.side_slope
    s_o = wadi.project(unary_union(out1).centroid) if out1 else s_d; zz2 = [zs(wadi.interpolate(v)) for v in (max(s_o - 1500, 0), max(s_o - 500, 0))]
    SLOPE_UP = float(np.clip((zz2[0] - zz2[1]) / 1000.0, 0.002, 0.08))                          # the wadi bed over the kilometre above the pool head
    for name, (domain, axis, res, outs, extra) in (('pack_up', (d1, shape(F['dam_axis'][0]['geometry']), shape(F['reservoir'][0]['geometry']), out1, None)),
                                                   ('pack_bilad', (d2, ax2, pool, out2, True))):
        P = G / name
        if P.exists(): shutil.rmtree(P)
        shutil.copytree(full, P)
        feats = [dict(type='Feature', properties=dict(role='domain'), geometry=mapping(domain)),
                 dict(type='Feature', properties=dict(role='dam_axis', name='Al-Bilad' if extra else 'Abu Mansour', ranges=ranges if extra else F['dam_axis'][0]['properties']['ranges']), geometry=mapping(axis)),
                 dict(type='Feature', properties=dict(role='reservoir'), geometry=mapping(res))] + \
                [dict(type='Feature', properties=dict(role='outlet', friction_slope=SLOPE_UP if not extra else 0.002, note='into the Al-Bilad pool (normal depth)' if not extra else 'Mediterranean coast'), geometry=mapping(o)) for o in outs]
        doc = (full / 'SOURCES.md').read_text()
        if extra: doc += ('\n## Cascade split: Al-Bilad (pack_bilad)\n' + __doc__.split('Usage:')[0] + '\n- as built: dam line %.0f m (WB-2026 crest 100 m); morning glory as an equivalent ogee %.0f-%.0f m; '
                          'pool storage (%s) %.2f Mm3 at 41 m (WB-2026 1.15), %.2f Mm3 at 45 m; floor %.2f m; CWC 2018 overtopping at Vw %.2f Mm3, hb %.1f m: average width %.0f m, bottom width %.1f m, '
                          'side 1.0, formation %.2f h; level trigger 45.0 m; inflow from the area above at run time (cascade).\n' % (ax2.length, sp0, sp1, terrain, v41 / 1e6, v45 / 1e6, bed, v45 / 1e6, hb, Bavg, bw, tf))
        else: doc += ('\n## Cascade split: Abu Mansour (pack_up)\nThe 2D area from Abu Mansour down to the head of the Al-Bilad pool; its only outlet is the edge into the pool '
                      '(normal depth at the wadi slope %.3f). Breach, inflow and storage as above. Built by gs_derna_cascade.py.\n' % SLOPE_UP)
        (P / 'SOURCES.md').write_text(doc)
        (P / 'geometry.geojson').write_text(json.dumps(dict(type='FeatureCollection', crs=dict(type='name', properties=dict(name=CRS)), features=feats)))
        if not extra:
            rows_ = [r for r in csv.reader(open(full / 'infofile.csv'))]
            with open(P / 'infofile.csv', 'w', newline='') as f:
                w = csv.writer(f); [w.writerow([r[0], SLOPE_UP, 'wadi bed above the Al-Bilad pool (outlet into the pool)'] if r and r[0] == 'Normal depth' else r) for r in rows_]
        if extra:
            with open(P / 'se_c.csv', 'w', newline='') as f:
                w = csv.writer(f); w.writerow(['elevation_m', 'Storage_1000m3', 'remarks']); [w.writerow([l, round(v / 1e3, 1), '%s, Al-Bilad pool' % terrain]) for l, v in zip(lv, V)]
            t = np.arange(0, 16.01, 0.25)
            for nm in ('flood_hydrograph.csv', 'baseflow_hydrograph.csv'):
                with open(P / nm, 'w', newline='') as f:
                    w = csv.writer(f); w.writerow(['Time_hr', 'flow_m3s']); [w.writerow([round(a, 2), 0.1]) for a in t]      # filled by the area above at run time
            info = {r[0]: r for r in csv.reader(open(full / 'infofile.csv'))}
            rows_ = [('Dam Name', 'Al-Bilad (Derna)', 'WB-2026 Table 2.2'), ('Top level of dam', CREST_B, 'WB-2026'), ('Full Reservoir Level (FRL)', SPILL_B, 'morning-glory crest (WB-2026)'),
                     ('Highest Flood Level', 43.4, 'maximum overflow level (WB-2026)'), ('Reservoir Lowest Level', round(bed, 2), 'DEM'), ('Normal depth', 0.002, 'coast'), ('Sea level', 0.0, 'the area reaches the Mediterranean'),
                     ('Grid/Mesh Size', 30, 'm'), ('Projected CRS', CRS, ''), ('centerline (perimeter 1 to s)', round(float(np.clip(s_riv, 15, ax2.length - 15)), 1), 'wadi crossing'),
                     ('Latitude', '32.7531', 'WB-2026'), ('Longitude', '22.6314', ''), ('Gross Storage capacity', round(v41 / 1e6, 2), 'DEM at the spillway crest (WB-2026: 1.15 Mm3)'),
                     ('Length of earthen dam', round(ax2.length), 'model line (WB-2026: crest 100 m)'), ('spillway crest', SPILL_B, 'WB-2026'), ('Width of dam', 7, 'WB-2026'),
                     ('Spillway Type', 'morning glory, ungated, 350 m3/s at 43.4 m (equivalent ogee %.0f m)' % Lsp, 'WB-2026'), ('No of Gates', 0, '')]
            with open(P / 'infofile.csv', 'w', newline='') as f:
                w = csv.writer(f); w.writerow(['Key', 'Value', 'Source']); [w.writerow(r) for r in rows_]
            rows = [('Scenario Type / Failure Mode', ['Dam break - overtopping']), ('Initial water level (m)', [round(bed + 0.5, 2)]), ('Trigger water level (m)', [CREST_B]),
                    ('Breach Bottom Width (m)', [round(bw, 1)]), ('Formation Time (hr)', [round(tf, 2)]), ('Side Slope (H:V)', [side]), ('Top Elevation (m)', [CREST_B]),
                    ('Breach Bottom (m)', [round(bed, 2)]), ('Discharge/Weir Coefficient', [1.44]), ('Inflow', ['cascade'])]
            with open(P / 'breach_parameters.csv', 'w', newline='') as f:
                w = csv.writer(f); w.writerow(['Parameter', 'Scenario O']); [w.writerow([k] + list(v)) for k, v in rows]
    print('outlet slope into the pool %.3f | ' % SLOPE_UP + 'Al-Bilad: dam at %.0f m along the wadi (DEM embankment top %.1f m), line %.0f m (WB crest 100 m), spillway %.0f-%.0f m%s; pool %.2f km2, bed %.1f m; DEM storage %.2f Mm3 at 41 m (WB 1.15), %.2f at 45 m; '
          'CWC avg %.0f m, %.2f h | area 1 %.1f km2 with %d outlet(s) %.0f m into the pool | area 2 %.1f km2 with %d coast outlet(s)' % (
              s_d, np.nanmax(zz), ax2.length, sp0, sp1, ' (ground above its crest!)' if sp_bad else '', pool.area / 1e6, bed, v41 / 1e6, v45 / 1e6, Bavg, tf, d1.area / 1e6, len(out1), sum(o.length for o in out1), d2.area / 1e6, len(out2)))


if __name__ == '__main__':
    main()
