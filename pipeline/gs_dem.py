"""Terrain for the Global South packs: FABDEM V1-2 (Copernicus GLO-30 with forests and buildings removed; Hawker et al. 2022, CC BY-NC-SA 4.0),
read straight from the downloaded 10-degree packages; Copernicus GLO-30 (a surface model) only where FABDEM is not on disk.
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs in ~/DamAstra_analysis_venv."""
import math, zipfile
from pathlib import Path
import numpy as np, rasterio, rasterio.merge
from rasterio.warp import reproject, Resampling, calculate_default_transform

TER = Path.home() / 'DamAstra_data' / 'terrain'


def _tag(lat, lon):
    return '%s%02d%s%03d' % ('N' if lat >= 0 else 'S', abs(lat), 'E' if lon >= 0 else 'W', abs(lon))


ELSEWHERE = [Path.home() / 'research' / 'flood_models' / 'flood_model' / 'outputs' / 'terrain_sources' / 'fabdem_cache']     # packages other projects already hold (one copy on disk)


def _pack(lat, lon):
    la0 = math.floor(lat / 10) * 10; lo0 = math.floor(lon / 10) * 10
    name = '%s-%s_FABDEM_V1-2.zip' % (_tag(la0, lo0), _tag(la0 + 10, lo0 + 10)); own = TER / 'FABDEM_V1-2' / name
    if not own.exists():
        for d in ELSEWHERE:
            if (d / name).exists() and zipfile.is_zipfile(d / name): return d / name
    return own


def _complete(z):
    """Our own downloads carry a .ok marker; a package held by another project counts when it opens as a zip."""
    return z.exists() and ((z.parent / (z.name + '.ok')).exists() or (z.parent != TER / 'FABDEM_V1-2' and zipfile.is_zipfile(z)))


def sources(bounds_ll):
    """(rasterio datasets, product name) covering (W, S, E, N); FABDEM if every 1-degree tile is on disk, else Copernicus."""
    W, S, E, N = bounds_ll; cells = [(la, lo) for la in range(math.floor(S), math.ceil(N)) for lo in range(math.floor(W), math.ceil(E))]
    fab = []
    for la, lo in cells:
        z = _pack(la, lo); ok = _complete(z)
        name = '%s_FABDEM_V1-2.tif' % _tag(la, lo)
        if ok:
            inner = [n for n in zipfile.ZipFile(z).namelist() if n.endswith(name)]
            if inner: fab.append('zip://%s!/%s' % (z, inner[0])); continue
        fab = None; break
    if fab: return [rasterio.open(p) for p in fab], 'FABDEM V1-2'
    cop = []
    for la, lo in cells:
        t = 'Copernicus_DSM_COG_10_%s%02d_00_%s%03d_00_DEM.tif' % ('N' if la >= 0 else 'S', abs(la), 'E' if lo >= 0 else 'W', abs(lo))
        cop.append(rasterio.open(TER / 'Copernicus_GLO30' / t))
    return cop, 'Copernicus GLO-30 (surface model)'


def dem_utm(bounds_ll, crs, out_path, res=30):
    """Merge, reproject to crs at res m (bilinear), write out_path; returns (z with NaN for no data, transform, product name)."""
    srcs, prod = sources(bounds_ll)
    a, T = rasterio.merge.merge(srcs, bounds=bounds_ll); src_crs = srcs[0].crs; nod = srcs[0].nodata
    a = a[0].astype(np.float32)
    if nod is not None: a[a == nod] = np.nan
    tr, w, h = calculate_default_transform(src_crs, crs, a.shape[1], a.shape[0], *rasterio.transform.array_bounds(a.shape[0], a.shape[1], T), resolution=res)
    out = np.full((h, w), np.nan, np.float32); reproject(a, out, src_transform=T, src_crs=src_crs, dst_transform=tr, dst_crs=crs, resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    with rasterio.open(out_path, 'w', driver='GTiff', height=h, width=w, count=1, dtype='float32', crs=crs, transform=tr, nodata=-9999.0, compress='deflate') as d:
        d.write(np.where(np.isfinite(out), out, -9999.0).astype(np.float32), 1)
    for s in srcs: s.close()
    return out, tr, prod
