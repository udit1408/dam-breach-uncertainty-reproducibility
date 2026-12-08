"""Build a DamAstra input pack for the Sardoba reservoir dam failure (Syrdarya region, Uzbekistan, 1 May 2020) from open data.
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs in ~/DamAstra_analysis_venv.
Sources (references in GLOBAL_SOUTH_FAILURES_EVIDENCE.md, notes folder):
- terrain FABDEM V1-2 (Copernicus GLO-30 with forests and buildings removed) where on disk, else Copernicus; land cover ESA WorldCover 2021;
- the embankment footprint (OSM way 913524955, an off-stream horseshoe about 28 km long) and the breach site (OSM 800678194, "To'g'onni buzish joyi",
  "dam breach site") from OpenStreetMap;
- Xie et al. 2022: earth fill up to 32 m high; level at failure 258.2 m with about 0.76 x 10^9 m3 stored and 54.5 km2 of water (30 April 2020);
  failure about 06:00 on 1 May by a concentrated leak along transverse cracks; two outlets by about 08:58; breach about 260 m long;
  about 0.7 x 10^9 m3 released; ICESat-2 level 239.6 m on 14 Aug 2020 (the pool left behind, used as the breach bottom);
- no crest record: the 99th percentile of the DEM over the wall (the DEM caught the wall unfinished at the breach site; stated).
Connection: the stretch of the western wall within 2.5 km of the breach site, ending where the ground reaches the crest (FIX_CONNECTION rule 3);
the rest of the wall is a closed edge (the reservoir stays below the crest). Model area: the plain outside the wall, 67.85-68.55 E,
40.22-40.95 N (the mapped flood of about 350 km2 runs west and north into Kazakhstan's Maktaaral district).
Output: ~/DamAstra_data/global_south/sardoba/pack/."""
import json, csv
from pathlib import Path
import numpy as np, rasterio, rasterio.features
from rasterio.warp import reproject, Resampling
import geopandas as gpd
from shapely.geometry import LineString, Polygon, shape, mapping, Point, box
from shapely.ops import unary_union, substring
from scipy import ndimage
from gs_dem import dem_utm as _dem

D = Path.home() / 'DamAstra_data'; G = D / 'global_south' / 'sardoba'; OUT = G / 'pack'; OUT.mkdir(parents=True, exist_ok=True)
CRS = 'EPSG:32642'; CELL = 60
Z0, V0, BOT, TF = 258.2, 0.76e9, 239.6, 3.0
BOX = (67.85, 40.22, 68.82, 41.08)


def ll(g): return gpd.GeoSeries([g], crs='EPSG:4326').to_crs(CRS)[0]


def landcover(tr, shp):
    s = rasterio.open(D / 'exposure' / 'ESA_WorldCover' / 'v200_2021' / 'ESA_WorldCover_10m_2021_v200_N39E066_Map.tif')
    out = np.zeros(shp, np.uint8); reproject(rasterio.band(s, 1), out, dst_transform=tr, dst_crs=CRS, resampling=Resampling.nearest, init_dest_nodata=False)
    with rasterio.open(OUT / 'landcover.tif', 'w', driver='GTiff', height=shp[0], width=shp[1], count=1, dtype='uint8', crs=CRS, transform=tr, nodata=0, compress='deflate') as d: d.write(out, 1)
    return out


def main():
    L = {f['id']: f for f in json.load(open(G / 'osm.json'))}
    wall = ll(Polygon(L[913524955]['coords']).buffer(0)); site = ll(LineString(L[800678194]['coords']))
    rivers = [ll(LineString(f['coords'])) for f in L.values() if f['tags'].get('waterway') == 'river' and 'Syr' in (f['tags'].get('name:en') or f['tags'].get('name') or '') and len(f['coords']) > 1]
    z, T, prod = _dem((BOX[0] - 0.03, BOX[1] - 0.03, BOX[2] + 0.03, BOX[3] + 0.03), CRS, OUT / 'dem.tif'); H, W = z.shape; px = abs(T.a * T.e)
    # datum: the paper's levels (ICESat-2 / AW3D30) and the DEM's differ by a constant; tie them with the paper's own area: the DEM level at which the
    # water inside the wall covers 54.5 km2 is the paper's 258.2 m (Xie et al. 2022, 30 Apr 2020). All paper levels are shifted by that offset.
    des = ll(Polygon(L[332396317]['coords']).buffer(0)); wm = rasterio.features.rasterize([(wall.buffer(15), 1)], out_shape=z.shape, transform=T).astype(bool)
    dmk = rasterio.features.rasterize([(des.buffer(-100), 1)], out_shape=z.shape, transform=T).astype(bool)
    def fill(level):
        lab, _ = ndimage.label((z < level) & np.isfinite(z) & ~wm); ids = np.bincount(lab[dmk & (lab > 0)])
        return (lab == int(np.argmax(ids))) if ids.size > 1 or (ids.size == 1 and ids[0] > 0) else np.zeros_like(wm)
    lvls = np.arange(np.nanpercentile(z[dmk], 1), np.nanmax(z[wm]) + 2.0, 0.25); areas = np.array([fill(l).sum() * px / 1e6 for l in lvls])
    k = int(np.argmin(np.abs(areas - 54.5))); OFF = float(lvls[k] - 258.2); Z0_, BOT_ = Z0 + OFF, BOT + OFF
    print('datum tie: DEM level %.2f m holds %.1f km2 inside the wall (paper 54.5 km2 at 258.2 m): offset %+.2f m' % (lvls[k], areas[k], OFF))
    im = fill(Z0_ + 1.0)
    inside = max([shape(g) for g, v in rasterio.features.shapes(im.astype(np.uint8), mask=im, transform=T) if v == 1], key=lambda g: g.area).buffer(45).buffer(-30)
    hull = unary_union([inside, wall]).buffer(30).buffer(-30)
    # crest: no record; the DEM (2011-2015) caught the wall unfinished at the breach site (built 2010-2017), so the crest is the 99th percentile of the
    # DEM over the wall, where it was complete (stated; about 4 m above the failure level, the reservoir being at about 80 % of its useful volume)
    CREST = float(np.round(np.nanpercentile(z[wm], 99), 2))
    # storage: the DEM below each level inside the horseshoe, scaled below the level the DEM shows as water (if any) to the paper's 0.76e9 m3 at 258.2 m
    zr = z[im & np.isfinite(z)]; lv = np.round(np.arange(np.floor(np.nanpercentile(zr, 0.5)), CREST + 3.01, 0.5), 2)
    V = np.array([np.sum(np.clip(l - zr, 0, None)) * px for l in lv]); vz0 = float(np.interp(Z0_, lv, V)); scale = V0 / vz0 if vz0 > 0 else 1.0
    a0 = float(np.sum(zr < Z0_) * px)
    # model area: the box outside the wall; connection: the domain edge along the wall within 2.5 km of the breach site
    # the plain all round the reservoir out to the Syr Darya (the flood crossed into Maktaaral, Kazakhstan); a 60 m closed slit from the far (east)
    # side of the wall to the box edge keeps the outline simply connected (no hole), away from the breach
    bx = ll(box(*BOX)); hb_ = hull.buffer(30); far_pt = max(list(hb_.exterior.coords), key=lambda c: Point(c).distance(site))
    edge_pt = bx.exterior.interpolate(bx.exterior.project(Point(far_pt))); slit = LineString([far_pt, edge_pt.coords[0]]).buffer(30)
    domain = bx.difference(hb_).difference(slit); parts = list(domain.geoms) if domain.geom_type == 'MultiPolygon' else [domain]
    domain = max(parts, key=lambda g: g.area); domain = Polygon(domain.exterior).simplify(30)
    ring = list(domain.exterior.coords)[:-1]; far = int(np.argmax([site.distance(Point(c)) for c in ring]))
    ext = LineString(ring[far:] + ring[:far + 1]).segmentize(30); near = site.buffer(2500)
    ss = [ext.project(Point(c)) for c in ext.coords if near.contains(Point(c)) and Point(c).distance(wall) < 120]; axis = substring(ext, min(ss), max(ss))
    sa = np.arange(0, axis.length, 10.0); za = np.array([z[rasterio.transform.rowcol(T, axis.interpolate(v).x, axis.interpolate(v).y)] for v in sa])
    s_b = axis.project(site.interpolate(0.5, normalized=True))
    # rule 3: keep the part around the breach where the ground is below the crest
    ib = int(np.argmin(np.abs(sa - s_b))); lo_, hi_ = ib, ib
    while lo_ > 0 and za[lo_ - 1] < CREST: lo_ -= 1
    while hi_ < len(za) - 1 and za[hi_ + 1] < CREST: hi_ += 1
    a_, b_ = sa[max(lo_ - 1, 0)], sa[min(hi_ + 1, len(sa) - 1)]; axis = substring(axis, a_, b_); s_b -= a_
    # HEC convention: stations from the left abutment looking downstream (downstream = away from the reservoir)
    a0_ = np.array(axis.coords[0]); cb = np.array(axis.interpolate(s_b).coords[0]); dnv = cb - np.array(inside.representative_point().coords[0])
    if (dnv[0] * (a0_[1] - cb[1]) - dnv[1] * (a0_[0] - cb[0])) < 0: axis = LineString(list(axis.coords)[::-1]); s_b = axis.length - s_b
    ranges = [dict(from_m=0.0, to_m=axis.length, type='earthen', crest_m=CREST)]
    # outlets: where a mapped river (Syr Darya) leaves the box, on the lowest edge ground; edge check decides if more are needed
    ex = LineString(list(domain.exterior.coords)); n_ = int(ex.length // 30); P_ = [ex.interpolate(i * 30) for i in range(n_)]
    rr, cc = rasterio.transform.rowcol(T, [p.x for p in P_], [p.y for p in P_]); ze = np.array([z[min(max(a, 0), H - 1), min(max(b, 0), W - 1)] for a, b in zip(rr, cc)])
    rv = unary_union(rivers) if rivers else None; cross = ex.intersection(rv) if rv is not None else None
    cpts = [] if cross is None or cross.is_empty else ([cross] if cross.geom_type == 'Point' else list(getattr(cross, 'geoms', [])))
    cpts = [max(cpts, key=lambda c: c.y)] if cpts else []                     # the downstream exit (the river flows north-west out of the box)
    zmin = np.nanmin(ze); low = np.array([np.isfinite(zz) and zz < zmin + 5 and any(p.distance(c) < 2000 for c in cpts) for p, zz in zip(P_, ze)])
    runs, i = [], 0
    while i < n_:
        if low[i]:
            j = i
            while j + 1 < n_ and low[j + 1]: j += 1
            if (j - i) * 30 >= 300: runs.append(LineString([(P_[k].x, P_[k].y) for k in range(i, j + 1)]))
            i = j + 1
        else: i += 1
    lc = landcover(T, z.shape)
    res = inside.buffer(-30); res = max(res.geoms, key=lambda g: g.area) if res.geom_type == 'MultiPolygon' else res
    feats = [dict(type='Feature', properties=dict(role='domain'), geometry=mapping(domain)),
             dict(type='Feature', properties=dict(role='dam_axis', name='Sardoba', ranges=ranges), geometry=mapping(axis)),
             dict(type='Feature', properties=dict(role='reservoir'), geometry=mapping(res))] + \
            [dict(type='Feature', properties=dict(role='outlet', friction_slope=0.0003, note='Syr Darya leaving the model area: normal depth'), geometry=mapping(o_)) for o_ in runs]
    (OUT / 'geometry.geojson').write_text(json.dumps(dict(type='FeatureCollection', crs=dict(type='name', properties=dict(name=CRS)), features=feats)))
    Vs = V * scale
    with open(OUT / 'se_c.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['elevation_m', 'Storage_1000m3', 'remarks']); [w.writerow([l, round(v / 1e3, 1), '%s inside the wall, scaled x%.3f to 0.76e9 m3 at the failure level (Xie et al. 2022)' % (prod, scale)]) for l, v in zip(lv, Vs)]
    t = np.arange(0, 96.01, 1.0)
    for name in ('flood_hydrograph.csv', 'baseflow_hydrograph.csv'):
        with open(OUT / name, 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['Time_hr', 'flow_m3s']); [w.writerow([int(a), 1.0]) for a in t]
    man = [('Tree cover', 0.160, 10), ('Shrubland', 0.080, 20), ('Grassland', 0.050, 30), ('Cropland', 0.035, 40), ('Built-up', 0.100, 50),   # the programme's fleet table
           ('Bare / sparse vegetation', 0.035, 60), ('Permanent water bodies', 0.040, 80), ('Herbaceous wetland', 0.080, 90), ('Mangroves', 0.160, 95),  # (docs/EXPERIMENT_DESIGN.md s6;
           ('Moss and lichen', 0.050, 100)]                                                                                                           # FIX_CONNECTION.md s5)
    with open(OUT / 'manning.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['lulc_class', 'manning_n', 'code']); [w.writerow(r) for r in man]
    hb = CREST - BOT_; side = 0.7; topw = 260.0; bw = max(topw - 2 * side * hb, 20.0)
    lon, lat = gpd.GeoSeries([site.interpolate(0.5, normalized=True)], crs=CRS).to_crs('EPSG:4326')[0].coords[0]
    info = [('Dam Name', 'Sardoba', 'Syrdarya region, Uzbekistan; failed 1 May 2020'), ('Top level of dam', CREST, 'no record: 99th percentile of the DEM over the wall (the wall was unfinished at the breach site in the 2011-2015 DEM)'),
            ('Full Reservoir Level (FRL)', round(Z0_, 2), 'level on 30 Apr 2020: 258.2 m in the paper datum (Xie et al. 2022), %+.2f m to the DEM' % OFF), ('Highest Flood Level', round(Z0_, 2), 'as FRL'), ('Reservoir Lowest Level', float(lv[0]), 'DEM'),
            ('Normal depth', 0.0003, 'flat plain'), ('Grid/Mesh Size', CELL, 'm'), ('Projected CRS', CRS, ''), ('centerline (perimeter 1 to s)', round(float(np.clip(s_b, 150, axis.length - 150)), 1), 'OSM breach site'),
            ('Latitude', '%.4f' % lat, 'OSM 800678194'), ('Longitude', '%.4f' % lon, ''), ('Gross Storage capacity', round(V0 / 1e6, 1), 'stored on 30 Apr 2020 (Xie et al. 2022); 922 Mm3 useful at full level'),
            ('Length of earthen dam', round(axis.length), 'connection near the breach (the wall is about 28 km)'), ('spillway crest', CREST, 'off-stream reservoir; no spillway on this stretch'),
            ('Width of dam', 8, 'assumed'), ('Spillway Type', 'none on this stretch', ''), ('No of Gates', 0, '')]
    with open(OUT / 'infofile.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['Key', 'Value', 'Source']); [w.writerow(r) for r in info]
    rows = [('Scenario Type / Failure Mode', ['Dam break - piping']), ('Initial water level (m)', [round(Z0_, 2)]), ('Trigger water level (m)', [round(Z0_, 2)]), ('Breach Bottom Width (m)', [round(bw, 1)]),
            ('Formation Time (hr)', [TF]), ('Side Slope (H:V)', [side]), ('Top Elevation (m)', [CREST]), ('Breach Bottom (m)', [round(BOT_, 2)]), ('Piping Coefficient', [0.5]),
            ('Init. Piping Elev. (m)', [round(BOT_ + 2.0, 2)]), ('Discharge/Weir Coefficient', [1.44]), ('Inflow', ['baseflow'])]
    with open(OUT / 'breach_parameters.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['Parameter', 'Scenario O']); [w.writerow([k] + list(v)) for k, v in rows]
    (OUT / 'SOURCES.md').write_text(__doc__ + '\n\nTerrain used: %s. Datum tie: the paper\'s levels are %+.2f m from the DEM (the DEM level holding 54.5 km2 inside the wall is the paper\'s 258.2 m); '
                                    'failure level %.2f m and breach bottom %.2f m in the DEM datum.\nDerived: crest %.2f m (99th percentile of the DEM over the wall; height above the breach bottom %.1f m); DEM storage %.0f Mm3 at the failure level, scaled x%.3f to 760; '
                                    'breach top 260 m (Xie), bottom width %.0f m at side 0.7, formation 3.0 h (06:00 to the second outlet at 08:58).\n' % (prod, OFF, Z0_, BOT_, CREST, hb, vz0 / 1e6, scale, bw))
    print('terrain %s | datum offset %+.2f | crest %.2f, failure level %.2f, breach bottom %.2f | DEM storage %.0f Mm3 at failure level (x%.3f to 760) | domain %.0f km2, connection %.0f m, breach at %.0f m | bottom width %.0f m | %d outlets %.1f km' % (
        prod, OFF, CREST, Z0_, BOT_, vz0 / 1e6, scale, domain.area / 1e6, axis.length, s_b, bw, len(runs), sum(r.length for r in runs) / 1e3))


if __name__ == '__main__':
    main()
