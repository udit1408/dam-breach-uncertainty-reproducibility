"""Build a DamAstra input pack for the Derna dam failures (Libya, 10-11 Sept 2023, Storm Daniel) from open data, on the consolidated experiment design
(docs/EXPERIMENT_DESIGN.md Part A, lock amendment A5). SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar.
Runs in ~/DamAstra_analysis_venv. Sources (GLOBAL_SOUTH_FAILURES_EVIDENCE.md in the notes folder holds every reference):
- terrain from gs_dem (FABDEM V1-2 where its tiles are on disk, else Copernicus GLO-30; the product used is printed and written to SOURCES.md and
  se_c.csv); land cover ESA WorldCover 2021; roughness: the programme's fleet table on WorldCover (design section 6), never calibrated;
- Abu Mansour dam line, Wadi Derna and its tributaries from OpenStreetMap (Geofabrik Libya extract);
- dam data from the World Bank / UNESCO / ICOLD assessment "Breaking Point" (WB-2026): Abu Mansour rockfill, crest 322 m long at about 227 m
  (ICESat-2 pre-failure 226.5-227.5 m; design 228 m), morning-glory spillway crest 224.5 m, 170 m3/s at 226.0 m; storage 23.7 Mm3 at 224.5 m
  (the reservoir was dry in the DEM, so the storage curve comes from the DEM itself);
- reservoir empty at 18:30 on 10 Sept (t = 0), overtopped (failure mode observed), failed at 02:40 on 11 Sept (eyewitnesses; WB-2026; Nemnem et al.
  2025): a time trigger at 8.17 h, set per case by gs_derna_samples.py (input_pack.py has no time-trigger row; its import is the level-trigger sensitivity);
- inflow, three published estimates used as strata (INFLOWS below): Armon et al. 2025 (peak 1,400 m3/s, 39 Mm3); Nemnem et al. 2025 (4,000 m3/s at
  02:27); midway (geometric-mean peak, peak time halfway). WB-2026 brackets 25-100 Mm3. The pack's flood_hydrograph.csv is the midway estimate;
- breach: CWC (2018) = Froehlich (2016a) overtopping (damastra.breach.relations, k 1.5, side 1.0), Vw = storage above the breach invert at the failure
  level (the reservoir level at 02:40, routed through the reservoir alone: before the breach it depends on neither roughness nor breach). Breach width:
  the post-event Sentinel-2 L2A scenes (12 Sept and 22 Oct 2023, tile T34SFB) do not resolve the breach edges at 10 m against the scoured, mud-covered
  valley, so the relation is used (stated). Formation time from the relation; Nemnem et al.'s 58 min is a sensitivity.
The downstream Derna (Al-Bilad) dam: in this single-dam pack it is cut out of the terrain over a 100 m width at the wadi bed (as Armon et al. 2025);
with DERNA_KEEP_BILAD=1 it is left in the terrain for the cascade split (gs_derna_cascade.py), which is the central setup.
Output: ~/DamAstra_data/global_south/derna/pack/ (or DERNA_OUT), checked with input_pack.py."""
import json, csv, datetime
from pathlib import Path
import numpy as np, rasterio, rasterio.features, rasterio.merge
from rasterio.warp import reproject, Resampling, calculate_default_transform
import geopandas as gpd
from shapely.geometry import LineString, Polygon, shape, mapping, Point
from shapely.ops import unary_union, linemerge, substring
from scipy import ndimage

import os
D = Path.home() / 'DamAstra_data'; G = D / 'global_south' / 'derna'
OUT = Path(os.environ.get('DERNA_OUT', str(G / 'pack'))); OUT.mkdir(parents=True, exist_ok=True)     # DERNA_OUT: another folder (the cascade split reads it)
KEEP_BILAD = os.environ.get('DERNA_KEEP_BILAD') == '1'                       # 1: leave Al-Bilad in the terrain (cascade runs model it as a dam)
CRS = 'EPSG:32634'                                                     # UTM 34N (22.6 E)
CREST, TRIG = 227.0, 227.0                                              # m: pre-failure crest (ICESat-2); failure when the water reaches it (observed: up to about 0.5 m over it)
SPILL_CREST, SPILL_Q, SPILL_H = 224.5, 170.0, 1.5                       # morning glory: 170 m3/s at 226.0 m
T_FAIL_H = 8.0 + 10.0 / 60.0                                            # 02:40 on 11 Sept, hours after 18:30 on 10 Sept (eyewitness failure time)
DT_H, DUR_H = 0.05, 16.0                                                # inflow table step and run length (h)
# the three inflow estimates (strata): gamma shape k 4, Q = Qp (t/tp)^4 exp(4 (1 - t/tp)), from the dry reservoir at 18:30
INFLOWS = {'armon': dict(Qp=1400.0, V=39e6, label='Armon et al. 2025: peak 1,400 m3/s, 39 Mm3'),          # tp fitted to the volume
           'nemnem': dict(Qp=4000.0, tp=7.95, label='Nemnem et al. 2025: peak 4,000 m3/s at 02:27'),      # 133 Mm3 within 16 h
           'midway': dict(label='midway: geometric-mean peak of the two, peak time halfway')}
FLEET_N = [('Tree cover', 0.160, 10), ('Shrubland', 0.080, 20), ('Grassland', 0.050, 30), ('Cropland', 0.035, 40), ('Built-up', 0.100, 50),
           ('Bare / sparse vegetation', 0.035, 60), ('Permanent water bodies', 0.040, 80), ('Herbaceous wetland', 0.080, 90), ('Mangroves', 0.160, 95),
           ('Moss and lichen', 0.050, 100)]                             # design section 6: the fleet table (FIX_CONNECTION section 5); bare as cropland, wetland as
                                                                        # shrubland, mangrove as tree cover, moss as grassland


def inflow(name):
    """(t in h, Q in m3/s) of one inflow estimate, 0-16 h from 18:30, step DT_H; floor 1 m3/s."""
    t = np.round(np.arange(0, DUR_H + 1e-9, DT_H), 4); g = lambda Qp, tp: np.maximum(Qp * (t / tp) ** 4 * np.exp(4 * (1 - t / tp)), 1.0)
    tp_a = min(np.arange(1.0, 12.0, 0.01), key=lambda x: abs(np.trapezoid(g(1400.0, x), t * 3600) - 39e6))
    if name == 'armon': return t, g(1400.0, tp_a)
    if name == 'nemnem': return t, g(4000.0, 7.95)
    return t, g(float(np.sqrt(1400.0 * 4000.0)), 0.5 * (tp_a + 7.95))


def route(lv, V, crest_st, crest_el, t_h, q, z0, coef=1.44, dt=10.0):
    """Reservoir alone (level pool; outflow over the crest profile, spillway and dam crest, as damastra.breach.engine.CrestWeir in the run) before any
    breach: (t in h, level in m). Explicit steps of dt seconds."""
    from damastra.breach.engine import CrestWeir
    cw = CrestWeir(np.asarray(crest_st, float), np.asarray(crest_el, float), coef); lv, V = np.asarray(lv, float), np.asarray(V, float)
    vol = float(np.interp(z0, lv, V)); ts, zs = [0.0], [z0]
    for t in np.arange(0.0, t_h[-1] * 3600, dt):
        z = float(np.interp(vol, V, lv)); vol = max(vol + dt * (np.interp(t / 3600, t_h, q) - cw.flow(z)), 0.0); ts.append((t + dt) / 3600); zs.append(float(np.interp(vol, V, lv)))
    return np.array(ts), np.array(zs)
CITY = (22.639, 32.762)                                                 # Derna town centre (lon, lat)
AL_BILAD = (22.6314, 32.7531)                                           # downstream dam (WB-2026 / Wikipedia)


def ll(geom): return gpd.GeoSeries([geom], crs='EPSG:4326').to_crs(CRS)[0]


def dem_utm(bounds_ll):
    from gs_dem import dem_utm as _d
    z, tr, prod = _d(bounds_ll, CRS, OUT / 'dem.tif'); z[~np.isfinite(z)] = 0.0          # sea / outside the tiles: 0 m (the coast is clipped by WorldCover)
    print('terrain:', prod); globals()['TERRAIN'] = prod
    return z, tr


def landcover(like_tr, shape_):
    src = rasterio.open(D / 'exposure' / 'ESA_WorldCover' / 'v200_2021' / 'ESA_WorldCover_10m_2021_v200_N30E021_Map.tif')
    out = np.zeros(shape_, np.uint8); reproject(rasterio.band(src, 1), out, dst_transform=like_tr, dst_crs=CRS, resampling=Resampling.nearest, init_dest_nodata=False)
    with rasterio.open(OUT / 'landcover.tif', 'w', driver='GTiff', height=shape_[0], width=shape_[1], count=1, dtype='uint8', crs=CRS, transform=like_tr, nodata=0, compress='deflate') as d: d.write(out, 1)
    return out


def main():
    L = {f['id']: f for f in json.load(open(G / 'osm.json'))}
    cd = L[1207192349]['coords']; dam = ll(Polygon(cd) if cd[0] == cd[-1] else LineString(cd))     # Abu Mansour outline (closed in OSM)
    wadi = ll(linemerge([LineString(L[k]['coords']) for k in (224899242, 1207020859)]))     # Wadi Derna, Abu Mansour -> Al-Bilad -> sea
    up = ll(LineString(L[1207190535]['coords']))                        # wadi above Abu Mansour (through the reservoir)
    city = ll(Point(*CITY)); bil = ll(Point(*AL_BILAD))
    damp = dam.buffer(30)                                               # the OSM outline covers the embankment footprint
    corridor = unary_union([wadi.buffer(1500), city.buffer(3500), damp.buffer(600)]).simplify(30)
    # downstream side of a line through the dam (the side the wadi and the city are on); refined below onto the crest seen in the DEM
    P = np.asarray(dam.exterior.coords if dam.geom_type == 'Polygon' else dam.coords); c0 = P.mean(0); u = np.linalg.svd(P - c0)[2][0]; nrm = np.array([-u[1], u[0]])
    if np.dot(nrm, np.array([city.x, city.y]) - c0) < 0: nrm = -nrm
    R_ = 40000; half = Polygon([tuple(c0 - R_ * u - 150 * nrm), tuple(c0 + R_ * u - 150 * nrm), tuple(c0 + R_ * u + R_ * nrm), tuple(c0 - R_ * u + R_ * nrm)])
    corridor = corridor.intersection(half)
    bb = gpd.GeoSeries([corridor.union(up.buffer(3000)).buffer(5000)], crs=CRS).to_crs('EPSG:4326').total_bounds
    z, T = dem_utm(tuple(bb))
    # Al-Bilad cut out at the wadi bed: 100 m across the wadi, 60 m along it
    s_b = wadi.project(bil); p0, p1 = wadi.interpolate(max(s_b - 30, 0)), wadi.interpolate(s_b + 30)
    cut = LineString([p0, p1]).buffer(50, cap_style=2)
    near = rasterio.features.rasterize([(LineString([wadi.interpolate(max(s_b - 400, 0)), wadi.interpolate(s_b + 400)]).buffer(40), 1)], out_shape=z.shape, transform=T).astype(bool)
    cm = rasterio.features.rasterize([(cut, 1)], out_shape=z.shape, transform=T).astype(bool)
    bed_b = float(np.nanpercentile(z[near & ~cm], 5))
    if not KEEP_BILAD: z[cm] = np.minimum(z[cm], bed_b)
    with rasterio.open(OUT / 'dem.tif', 'w', driver='GTiff', height=z.shape[0], width=z.shape[1], count=1, dtype='float32', crs=CRS, transform=T, nodata=-9999.0, compress='deflate') as d: d.write(np.where(np.isfinite(z), z, -9999.0).astype(np.float32), 1)
    # the crest line: the embankment ridge in the DEM (highest ground across the OSM outline), straight-line fit over the stretch below the
    # recorded crest + 5 m, ending where the abutments rise above the crest (WB-2026: crest 322 m long). The half-plane is re-cut on it.
    zs = lambda x, y: z[rasterio.transform.rowcol(T, x, y)]
    rid = []
    for tt in np.arange(-400, 401, 10.0):
        pts = [(c0[0] + tt * u[0] + o * nrm[0], c0[1] + tt * u[1] + o * nrm[1]) for o in np.arange(-150, 151, 10.0)]
        zz = np.array([zs(*q) for q in pts]); k = int(np.nanargmax(zz)); rid.append((tt, pts[k][0], pts[k][1], zz[k], float(np.nanmin(zz))))
    rid = np.array(rid); dam_part = rid[:, 3] < CREST + 5.0
    ilow = int(np.argmin(rid[:, 4])); lo_, hi_ = ilow, ilow                 # contiguous dam stretch around the wadi
    while lo_ > 0 and dam_part[lo_ - 1]: lo_ -= 1
    while hi_ < len(rid) - 1 and dam_part[hi_ + 1]: hi_ += 1
    sel = rid[lo_:hi_ + 1]; A_ = np.column_stack([sel[:, 1], sel[:, 2]]); m_ = A_.mean(0); u2 = np.linalg.svd(A_ - m_)[2][0]
    if np.dot(u2, u) < 0: u2 = -u2
    tt2 = (A_ - m_) @ u2; e0, e1 = m_ + (tt2.min() - 80) * u2, m_ + (tt2.max() + 80) * u2; crest_line = LineString([tuple(e0), tuple(e1)])     # long enough to reach the abutments; trimmed to the dam below
    n2 = np.array([-u2[1], u2[0]]); n2 = n2 if np.dot(n2, nrm) > 0 else -n2; c0, u, nrm = m_, u2, n2
    half = Polygon([tuple(c0 - R_ * u - 5 * nrm), tuple(c0 + R_ * u - 5 * nrm), tuple(c0 + R_ * u + R_ * nrm), tuple(c0 - R_ * u + R_ * nrm)])
    corridor = unary_union([wadi.buffer(1500), city.buffer(3500), damp.buffer(600)]).simplify(30).intersection(half)
    off_ridge = float(np.median(np.abs((np.column_stack([rid[lo_:hi_ + 1, 1], rid[lo_:hi_ + 1, 2]]) - m_) @ n2)))
    # reservoir: the terrain below the crest connected to the wadi just above the dam (dry in the DEM, so the DEM is the bed)
    dm = rasterio.features.rasterize([(damp, 1)], out_shape=z.shape, transform=T).astype(bool)
    lab, _ = ndimage.label((z < CREST + 2.0) & np.isfinite(z) & ~rasterio.features.rasterize([(corridor, 1)], out_shape=z.shape, transform=T).astype(bool))
    J, I = np.meshgrid(np.arange(z.shape[1]), np.arange(z.shape[0])); X_ = T.c + (J + 0.5) * T.a; Y_ = T.f + (I + 0.5) * T.e
    dd = np.hypot(X_ - c0[0], Y_ - c0[1]); upside = ((X_ - c0[0]) * nrm[0] + (Y_ - c0[1]) * nrm[1]) < -60
    cand = (lab > 0) & upside & (dd < 2000); r_, c_ = np.unravel_index(np.nanargmin(np.where(cand, z, np.nan)), z.shape)     # lowest ground just upstream of the dam
    resm = lab == lab[r_, c_]
    res = max([shape(g) for g, v in rasterio.features.shapes(resm.astype(np.uint8), mask=resm, transform=T) if v == 1], key=lambda g: g.area).buffer(30).buffer(-15)
    domain = corridor                                                    # already on the downstream side of the crest line (the reservoir lies beyond it)
    domain = max(domain.geoms, key=lambda g: g.area) if domain.geom_type == 'MultiPolygon' else domain
    domain = Polygon(domain.exterior).simplify(20)
    # clip at the shoreline (sea = WorldCover permanent water connected to the domain's sea side): the flood leaves where it reaches the coast
    lc0 = landcover(T, z.shape); seal, _ = ndimage.label(lc0 == 80); big = np.bincount(seal.ravel())[1:]
    seam = seal == (1 + int(np.argmax(big))) if big.size else np.zeros_like(lc0, bool)
    sea_poly = unary_union([shape(g) for g, v in rasterio.features.shapes(seam.astype(np.uint8), mask=seam, transform=T) if v == 1])
    domain = domain.difference(sea_poly.buffer(-60)); domain = max(domain.geoms, key=lambda g: g.area) if domain.geom_type == 'MultiPolygon' else domain
    domain = Polygon(domain.exterior).simplify(20)
    # dam axis: the stretch of the domain edge along the dam
    ring = list(domain.exterior.coords)[:-1]; far = int(np.argmax([crest_line.distance(Point(c)) for c in ring]))
    ext = LineString(ring[far:] + ring[:far + 1]).segmentize(10); nearp = crest_line.buffer(25)
    ss = [ext.project(Point(c)) for c in ext.coords if nearp.contains(Point(c))]; axis = substring(ext, min(ss), max(ss))     # the edge on the crest, abutment to abutment
    # HEC convention: stations run from the left abutment looking downstream (nrm points downstream, to the city side);
    # cross(downstream, start - centre) < 0 puts the start on the right: then reverse
    a0_ = np.array(axis.coords[0])
    if (nrm[0] * (a0_[1] - c0[1]) - nrm[1] * (a0_[0] - c0[0])) < 0: axis = LineString(list(axis.coords)[::-1])
    # FIX_CONNECTION rule 3: the connection ends where the dam ends, where natural ground reaches the top of dam; never into a hillside
    sa0 = np.arange(0, axis.length, 5.0); za0 = np.array([z[rasterio.transform.rowcol(T, axis.interpolate(v).x, axis.interpolate(v).y)] for v in sa0])
    i0 = int(np.nanargmin(za0)); lo_, hi_ = i0, i0
    while lo_ > 0 and za0[lo_ - 1] < CREST: lo_ -= 1
    while hi_ < len(za0) - 1 and za0[hi_ + 1] < CREST: hi_ += 1
    axis = substring(axis, sa0[max(lo_ - 1, 0)], sa0[min(hi_ + 1, len(sa0) - 1)])      # end on the first point where the ground reaches the top of dam
    # spillway: equivalent ogee length passing 170 m3/s at 1.5 m head (C 1.44), on the right abutment (WB-2026), i.e. the end of the axis
    Lsp = SPILL_Q / (1.44 * SPILL_H ** 1.5)
    sa = np.arange(0, axis.length, 15.0); za = [z[rasterio.transform.rowcol(T, axis.interpolate(v).x, axis.interpolate(v).y)] for v in sa]; s_riv = float(sa[int(np.nanargmin(za))])     # wadi crossing = lowest ground on the axis
    a_len = axis.length
    # the morning glory is a shaft in the reservoir by the right abutment; its tunnel discharges at the toe into the wadi. On the dam line it is
    # represented where the ground is below its crest (so the water lands where the tunnel does), clear of the breach (top width about 180 m),
    # as close to the right abutment (the end of the axis) as that allows
    zax = lambda a_, b_: float(np.nanmax([z[rasterio.transform.rowcol(T, axis.interpolate(v).x, axis.interpolate(v).y)] for v in np.arange(a_, b_ + 0.1, 5.0)]))
    b_lo, b_hi = s_riv - 90.0, s_riv + 90.0; cand = []
    for a_ in np.arange(5.0, a_len - Lsp - 5.0, 5.0):
        if a_ + Lsp <= b_lo or a_ >= b_hi:
            zm = zax(a_, a_ + Lsp); cand.append((zm >= SPILL_CREST - 1.0, -a_, a_, zm))
    ok_, _, sp0, zsp = min(cand); sp1 = sp0 + Lsp
    if ok_: print('WARNING: no stretch of the dam line outside the breach has ground below the spillway crest; spillway at %.0f m (ground up to %.1f m)' % (sp0, zsp))
    ranges = [dict(from_m=0.0, to_m=sp0, type='earthen', crest_m=CREST), dict(from_m=sp0, to_m=sp1, type='ogee', crest_m=SPILL_CREST), dict(from_m=sp1, to_m=a_len, type='earthen', crest_m=CREST)]
    breach_st = float(np.clip(s_riv, 60.0, a_len - 60.0))
    # outlets: the coast (WorldCover permanent water, class 80) at least 300 m long; every other edge closed
    lc = lc0
    ex = LineString(list(domain.exterior.coords)); n_ = int(ex.length // 30); P_ = [ex.interpolate(i * 30) for i in range(n_)]
    rr, cc = rasterio.transform.rowcol(T, [p.x for p in P_], [p.y for p in P_]); sea = lc == 80
    low = np.array([sea[max(a - 2, 0):a + 3, max(b - 2, 0):b + 3].mean() >= 0.5 if sea[max(a - 2, 0):a + 3, max(b - 2, 0):b + 3].size else False for a, b in zip(rr, cc)])
    low &= np.array([p.distance(dam) > 5000 for p in P_]); k_ = np.flatnonzero(low)
    for a_, b_ in zip(k_[:-1], k_[1:]):
        if 1 < b_ - a_ <= 33: low[a_:b_] = True
    runs, i = [], 0
    while i < n_:
        if low[i]:
            j = i
            while j + 1 < n_ and low[j + 1]: j += 1
            if (j - i) * 30 >= 300: runs.append(LineString([(P_[k].x, P_[k].y) for k in range(i, j + 1)]))
            i = j + 1
        else: i += 1
    feats = [dict(type='Feature', properties=dict(role='domain'), geometry=mapping(domain)),
             dict(type='Feature', properties=dict(role='dam_axis', name='Abu Mansour', ranges=ranges), geometry=mapping(axis)),
             dict(type='Feature', properties=dict(role='reservoir'), geometry=mapping(res))] + \
            [dict(type='Feature', properties=dict(role='outlet', friction_slope=0.002, note='Mediterranean coast (WorldCover permanent water): free outflow'), geometry=mapping(o_)) for o_ in runs]
    (OUT / 'geometry.geojson').write_text(json.dumps(dict(type='FeatureCollection', crs=dict(type='name', properties=dict(name=CRS)), features=feats)))
    # storage from the DEM (dry reservoir), 0.5 m steps from the bed to 5 m above the crest
    px = abs(T.a * T.e); zr = z[resm]; lv = np.round(np.arange(np.floor(np.nanmin(zr)), CREST + 5.01, 0.5), 2)
    V = np.array([np.sum(np.clip(l - zr, 0, None)) * px for l in lv])
    with open(OUT / 'se_c.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['elevation_m', 'Storage_1000m3', 'remarks']); [w.writerow([l, round(v / 1e3, 1), '%s, Abu Mansour reservoir (dry in the DEM)' % TERRAIN]) for l, v in zip(lv, V)]
    v_sp = float(np.interp(SPILL_CREST, lv, V)); v_cr = float(np.interp(CREST, lv, V)); bed = float(np.nanmin(zr))
    # inflow: the midway estimate in the pack (the three strata are written per case by gs_derna_samples.py); base flow 1 m3/s
    t, q = inflow('midway')
    for name, vals in (('flood_hydrograph.csv', q), ('baseflow_hydrograph.csv', np.full_like(t, 1.0))):
        with open(OUT / name, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['Time_hr', 'flow_m3s']); [w.writerow([round(a, 2), round(b, 1)]) for a, b in zip(t, vals)]
    with open(OUT / 'manning.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['lulc_class', 'manning_n', 'code']); [w.writerow(r) for r in FLEET_N]
    # breach: CWC 2018 overtopping (k 1.5, side 1.0) at the observed location (the wadi crossing); invert = the storage floor (the receiving ground below the
    # dam is lower; WB-2026 gives the wadi bed as 178 m, the DEM's reservoir floor is used so no storage is left below the invert); Vw above the invert at
    # the failure level = the routed reservoir level at 02:40 (reservoir alone, crest profile as input_pack builds it)
    from damastra.breach.relations import CWCEarthenBreach, storage_volume
    BED = bed; z0 = round(bed + 0.5, 2)
    cst = [v for r_ in ranges for v in (r_['from_m'], r_['to_m'])]; cel = [r_['crest_m'] for r_ in ranges for _ in (0, 1)]
    lev = {}
    for nm in INFLOWS:
        th, zh = route(lv, V, cst, cel, *inflow(nm), z0); lev[nm] = float(np.interp(T_FAIL_H, th, zh))
    zf = lev['midway']; Vw = storage_volume(zf, lv, V) - storage_volume(BED, lv, V); g_ = CWCEarthenBreach('overtopping').geometry(CREST, BED, Vw)
    hb, Bavg, bw, tf, side = g_.h_b_m, g_.b_avg_m, g_.bottom_width_m, g_.formation_time_h, g_.side_slope
    info = [('Dam Name', 'Abu Mansour (Derna)', 'Wadi Derna, Libya; failed 11 Sept 2023 at 02:40 (eyewitnesses), overtopping'), ('Top level of dam', CREST, 'ICESat-2 pre-failure crest 226.5-227.5 m (WB-2026); design 228 m'),
            ('Full Reservoir Level (FRL)', SPILL_CREST, 'morning-glory spillway crest (WB-2026)'), ('Highest Flood Level', 226.0, 'maximum overflow level (WB-2026)'),
            ('Reservoir Lowest Level', round(bed, 2), 'lowest %s point in the reservoir' % TERRAIN), ('Normal depth', 0.002, 'coast outlets'), ('Grid/Mesh Size', 30, 'm'), ('Projected CRS', CRS, ''),
            ('centerline (perimeter 1 to s)', round(breach_st, 1), 'breach at the wadi crossing (observed: the central section washed out, WB-2026)'),
            ('Latitude', '32 39 34', 'WB-2026 / Wikipedia'), ('Longitude', '22 34 38', ''), ('Gross Storage capacity', round(v_sp / 1e6, 2), '%s storage at the spillway crest (WB-2026: 23.7 Mm3)' % TERRAIN),
            ('Length of earthen dam', round(axis.length), 'model axis (WB-2026 crest 322 m)'), ('spillway crest', SPILL_CREST, 'WB-2026'), ('Width of dam', 7, 'WB-2026'),
            ('Spillway Type', 'morning glory, ungated, 170 m3/s at 226.0 m (as an equivalent ogee %.0f m)' % Lsp, 'WB-2026'), ('No of Gates', 0, 'ungated')]
    with open(OUT / 'infofile.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['Key', 'Value', 'Source']); [w.writerow(r) for r in info]
    rows = [('Scenario Type / Failure Mode', ['Dam break - overtopping']), ('Initial water level (m)', [z0]), ('Trigger water level (m)', [TRIG]),
            ('Breach Bottom Width (m)', [round(bw, 1)]), ('Formation Time (hr)', [round(tf, 2)]), ('Side Slope (H:V)', [side]), ('Top Elevation (m)', [CREST]),
            ('Breach Bottom (m)', [round(BED, 2)]), ('Discharge/Weir Coefficient', [1.44]), ('Inflow', ['flood'])]
    with open(OUT / 'breach_parameters.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['Parameter', 'Scenario O']); [w.writerow([k] + list(v)) for k, v in rows]
    src_ = __doc__.split('Sources (')[0].rstrip() + '\n\nSources (' + __doc__.split('Sources (', 1)[1]
    (OUT / 'SOURCES.md').write_text(src_ + '\n\n## As built (%s)\n- terrain: **%s**; land cover ESA WorldCover 2021 (v200); roughness: the fleet table (%s).\n'
        '- storage from the DEM: %.1f Mm3 at the spillway crest (WB-2026 23.7), %.1f Mm3 at the crest; reservoir floor %.2f m = breach invert (WB-2026 wadi bed 178 m).\n'
        '- reservoir level at 02:40 (8.17 h), reservoir alone through the spillway and over the crest, from %.2f m at 18:30: %s; top of dam %.1f m.\n'
        '- breach_parameters.csv (midway estimate): CWC 2018 overtopping, Vw %.1f Mm3 above the invert at %.2f m, hb %.1f m: average width %.0f m, bottom width %.0f m, '
        'side 1.0, formation %.2f h (Nemnem et al. 2025: 58 min, sensitivity). The level trigger of this column (%.1f m) is the level-trigger sensitivity; the central '
        'cases (gs_derna_samples.py) start the breach at 02:40.\n'
        '- breach width not measured: Sentinel-2 L2A S2A_MSIL2A_20230912T090601_R050_T34SFB_20230912T152010 and S2A_MSIL2A_20231022T091021_R050_T34SFB_20231022T150736 '
        '(against S2B_MSIL2A_20230907T090559_R050_T34SFB_20230907T204135 before the event), true colour and brightness profiles along the dam line: the breach '
        'edges are not separable at 10 m from the scoured, sediment-covered valley; the relation is used.\n%s' % (
            datetime.date.today().isoformat(), TERRAIN, ', '.join('%s %.3f' % (a_, n_) for a_, n_, _ in FLEET_N), v_sp / 1e6, v_cr / 1e6, bed, z0,
            '; '.join('%s %.2f m' % (k_, v_) for k_, v_ in lev.items()), CREST, Vw / 1e6, zf, hb, Bavg, bw, tf, TRIG,
            '' if not KEEP_BILAD else '- Al-Bilad left in the terrain (DERNA_KEEP_BILAD=1): the full pack for the cascade split.\n') +
        ('' if KEEP_BILAD else '- Al-Bilad cut to %.1f m (5th percentile of the wadi bed within 400 m): this single-dam pack treats it as gone.\n' % bed_b))
    print('crest line %.0f m long (WB 322), ridge within %.0f m of it (median), DEM ridge %.1f-%.1f m (crest %.1f)' % (crest_line.length, off_ridge, sel[:, 3].min(), sel[:, 3].max(), CREST))
    print('pack written to %s | domain %.0f km2, axis %.0f m, breach at %.0f m, spillway %.0f-%.0f m | storage %.1f Mm3 at spillway crest (WB 23.7), %.1f at crest | bed %.1f | CWC %.0f m avg, %.2f h | levels at 02:40 %s | Al-Bilad cut to %.1f m | %d outlets %.1f km' % (
        OUT, domain.area / 1e6, axis.length, breach_st, sp0, sp1, v_sp / 1e6, v_cr / 1e6, bed, Bavg, tf, {k_: round(v_, 2) for k_, v_ in lev.items()}, bed_b, len(runs), sum(r.length for r in runs) / 1e3))


if __name__ == '__main__':
    main()
