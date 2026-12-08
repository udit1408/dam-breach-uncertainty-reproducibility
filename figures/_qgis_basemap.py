#!/usr/bin/env python3
"""Disk-cached QGIS-grade XYZ tile basemap fetcher and CRS warper for publication figures.

Fetches label-free standard XYZ basemap layers (CartoDB Positron No-Labels,
Esri World Hillshade, Esri World Imagery), stitches tiles in EPSG:3857, warps
cleanly onto the target panel's exact CRS and bounding box via rasterio, and
applies muted Nature-journal color grading (desaturation + white lift) so vector
overlays and flood layers remain primary.
"""
from __future__ import annotations

import hashlib
import io
import math
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

CACHE_ROOT = Path(__file__).resolve().parent / "_cache" / "basemaps"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

TILE_URLS = {
    "esri_light_gray": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    "esri_shaded_relief": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Shaded_Relief/MapServer/tile/{z}/{y}/{x}",
    "esri_hillshade": "https://server.arcgisonline.com/ArcGIS/rest/services/Elevation/World_Hillshade/MapServer/tile/{z}/{y}/{x}",
    "esri_imagery": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
}

EARTH_HALF_CIRC = 20037508.342789244
USER_AGENT = "Mozilla/5.0 (compatible; DamSafetyResearch/1.0)"


def _lonlat_to_tile_xy(lon: float, lat: float, z: int) -> tuple[float, float]:
    lat = max(-85.0511, min(85.0511, lat))
    n = 2.0 ** z
    xt = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    yt = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return xt, yt


def _tile_xy_to_3857(xt: float, yt: float, z: int) -> tuple[float, float]:
    n = 2.0 ** z
    x = (xt / n) * (2.0 * EARTH_HALF_CIRC) - EARTH_HALF_CIRC
    y = EARTH_HALF_CIRC - (yt / n) * (2.0 * EARTH_HALF_CIRC)
    return x, y


def _fetch_tile(layer: str, z: int, x: int, y: int) -> np.ndarray:
    n = 1 << z
    x_wrapped = x % n
    if y < 0 or y >= n:
        return np.full((256, 256, 3), 244, dtype=np.uint8)
    tile_path = CACHE_ROOT / "tiles" / layer / f"{z}_{x_wrapped}_{y}.png"
    tile_path.parent.mkdir(parents=True, exist_ok=True)
    if not tile_path.exists():
        url = TILE_URLS[layer].format(z=z, x=x_wrapped, y=y)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        tile_path.write_bytes(data)
    with Image.open(tile_path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _fetch_layer_warped(
    bounds_dst: tuple[float, float, float, float],
    dst_crs: str,
    layer: str,
    target_px: int = 1200,
    max_zoom: int = 16,
) -> np.ndarray:
    """Fetch XYZ layer, stitch in EPSG:3857, and warp to (out_h, out_w, 3) in dst_crs."""
    xmin, ymin, xmax, ymax = [float(v) for v in bounds_dst]
    aspect = max(1e-6, (xmax - xmin) / max(1e-6, (ymax - ymin)))
    if aspect >= 1.0:
        out_w = int(target_px)
        out_h = max(64, int(round(target_px / aspect)))
    else:
        out_h = int(target_px)
        out_w = max(64, int(round(target_px * aspect)))

    key = hashlib.md5(
        f"{layer}|{dst_crs}|{xmin:.3f},{ymin:.3f},{xmax:.3f},{ymax:.3f}|{out_w}x{out_h}".encode()
    ).hexdigest()[:16]
    warped_cache = CACHE_ROOT / "warped" / f"{layer}_{key}.npy"
    warped_cache.parent.mkdir(parents=True, exist_ok=True)
    if warped_cache.exists():
        return np.load(warped_cache)

    # Sample bounding box corners + edge midpoints to get lon/lat bounds cleanly
    tr = Transformer.from_crs(dst_crs, "EPSG:4326", always_xy=True)
    xs = np.linspace(xmin, xmax, 5)
    ys = np.linspace(ymin, ymax, 5)
    gx, gy = np.meshgrid(xs, ys)
    lons, lats = tr.transform(gx.ravel(), gy.ravel())
    lon_min, lon_max = float(np.min(lons)), float(np.max(lons))
    lat_min, lat_max = float(np.min(lats)), float(np.max(lats))

    # Choose zoom so pixel resolution matches target_px cleanly while bounding <= 120 tiles
    chosen_z = 4
    for z in range(2, max_zoom + 1):
        x0, y1 = _lonlat_to_tile_xy(lon_min, lat_min, z)
        x1, y0 = _lonlat_to_tile_xy(lon_max, lat_max, z)
        px_span = max((x1 - x0) * 256.0, (y1 - y0) * 256.0)
        tx0, tx1 = int(math.floor(x0)), int(math.floor(x1))
        ty0, ty1 = int(math.floor(y0)), int(math.floor(y1))
        ntiles = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
        chosen_z = z
        if px_span >= 0.9 * max(out_w, out_h) or ntiles >= 80:
            break
    while True:
        x0, y1 = _lonlat_to_tile_xy(lon_min, lat_min, chosen_z)
        x1, y0 = _lonlat_to_tile_xy(lon_max, lat_max, chosen_z)
        tx0, tx1 = int(math.floor(x0)), int(math.floor(x1))
        ty0, ty1 = int(math.floor(y0)), int(math.floor(y1))
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= 121 or chosen_z <= 2:
            break
        chosen_z -= 1

    nx = tx1 - tx0 + 1
    ny = ty1 - ty0 + 1
    canvas = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)
    for iy, ty in enumerate(range(ty0, ty1 + 1)):
        for ix, tx in enumerate(range(tx0, tx1 + 1)):
            canvas[iy * 256 : (iy + 1) * 256, ix * 256 : (ix + 1) * 256] = _fetch_tile(
                layer, chosen_z, tx, ty
            )

    mx_min, my_max = _tile_xy_to_3857(float(tx0), float(ty0), chosen_z)
    mx_max, my_min = _tile_xy_to_3857(float(tx1 + 1), float(ty1 + 1), chosen_z)
    src_transform = from_bounds(mx_min, my_min, mx_max, my_max, nx * 256, ny * 256)
    dst_transform = from_bounds(xmin, ymin, xmax, ymax, out_w, out_h)

    src_chw = np.transpose(canvas, (2, 0, 1))
    dst_chw = np.zeros((3, out_h, out_w), dtype=np.uint8)
    for band in range(3):
        reproject(
            source=src_chw[band],
            destination=dst_chw[band],
            src_transform=src_transform,
            src_crs="EPSG:3857",
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
        )
    rgb = np.transpose(dst_chw, (1, 2, 0))
    np.save(warped_cache, rgb)
    return rgb


def grade_muted_basemap(
    rgb: np.ndarray,
    saturation: float = 0.35,
    lift: float = 0.42,
    contrast: float = 1.0,
) -> np.ndarray:
    """Desaturate and lift XYZ raster toward white for crisp Nature-grade vector overlay."""
    f = rgb.astype(np.float32) / 255.0
    if contrast != 1.0:
        f = np.clip((f - 0.5) * contrast + 0.5, 0.0, 1.0)
    lum = (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2])[..., None]
    f = lum + saturation * (f - lum)
    f = f * (1.0 - lift) + lift
    return np.clip(f * 255.0, 0.0, 255.0).astype(np.uint8)


def get_imagery_hillshade_basemap(
    bounds_dst: tuple[float, float, float, float],
    dst_crs: str,
    target_px: int = 1100,
    imagery_weight: float = 0.72,
    saturation: float = 0.54,
    lift: float = 0.22,
    hillshade_strength: float | None = None,
    contrast: float = 1.10,
    warmth: tuple[float, float, float] = (1.01, 1.00, 0.98),
    max_zoom: int = 16,
) -> np.ndarray:
    """Blend Esri World Imagery + Esri World Hillshade with multiplicative terrain relief."""
    if hillshade_strength is None:
        hillshade_strength = max(0.30, min(0.60, (1.0 - imagery_weight) * 1.6))
    img = (
        _fetch_layer_warped(
            bounds_dst, dst_crs, "esri_imagery", target_px=target_px, max_zoom=max_zoom
        ).astype(np.float32)
        / 255.0
    )
    hs = (
        _fetch_layer_warped(
            bounds_dst, dst_crs, "esri_hillshade", target_px=target_px, max_zoom=min(max_zoom, 16)
        ).astype(np.float32)
        / 255.0
    )
    hs_lum = (0.299 * hs[..., 0] + 0.587 * hs[..., 1] + 0.114 * hs[..., 2])[..., None]
    shade = np.clip(1.0 - hillshade_strength * (0.74 - hs_lum), 0.68, 1.14)
    out = np.clip(img * shade, 0.0, 1.0)
    out = np.clip(out * np.asarray(warmth, dtype=np.float32), 0.0, 1.0)
    return grade_muted_basemap(
        np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8),
        saturation=saturation,
        lift=lift,
        contrast=contrast,
    )


def get_positron_hillshade_basemap(
    bounds_dst: tuple[float, float, float, float],
    dst_crs: str,
    target_px: int = 1100,
    hillshade_strength: float = 0.35,
    lift: float = 0.18,
) -> np.ndarray:
    """Blend Esri World Shaded Relief (capped at z<=10) + Esri World Hillshade for clean thematic maps."""
    base = _fetch_layer_warped(
        bounds_dst, dst_crs, "esri_shaded_relief", target_px=target_px, max_zoom=10
    ).astype(np.float32) / 255.0
    hs = _fetch_layer_warped(bounds_dst, dst_crs, "esri_hillshade", target_px=target_px).astype(np.float32) / 255.0
    hs_lum = (0.299 * hs[..., 0] + 0.587 * hs[..., 1] + 0.114 * hs[..., 2])[..., None]
    shade_factor = np.clip(1.0 - hillshade_strength * (0.75 - hs_lum), 0.72, 1.06)
    out = np.clip(base * shade_factor, 0.0, 1.0)
    # Slightly desaturate + lift so vector borders, rivers, and dam markers dominate cleanly
    lum = (0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2])[..., None]
    out = lum + 0.45 * (out - lum)
    out = out * (1.0 - lift) + lift
    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
