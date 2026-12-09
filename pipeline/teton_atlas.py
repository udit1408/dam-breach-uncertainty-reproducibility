"""Compare a Teton run with the USGS 1976 flood extent (Hydrologic Investigations Atlas HA-565..570, scanned 1:24,000 quadrangles; flood shaded light blue).
Usage: teton_atlas.py SPEC.json [RESULT_NAME]
Georeferencing: each sheet is a 7.5' quadrangle on NAD27; the map frame (neatline) corners are found in the 300 dpi scan and pixel -> lon/lat is linear inside the frame
(error far below one 30 m cell). Model cell centres are converted UTM12 (NAD83) -> NAD27 lon/lat -> sheet pixel, and the observed flood is read there.
Nothing here changes the run."""
import sys, numpy as np
from pathlib import Path
from PIL import Image
from scipy import ndimage as ndi
from rasterio.warp import transform
from spec_case import SpecCase
from case import RUNS
Image.MAX_IMAGE_PIXELS = None
SRC = Path.home() / 'DamAstra_runs/teton_src/usgs_ha'
# sheet: (pdf, frame left, right, top, bottom in 300 dpi pixels, west lon, east lon, north lat, south lat (NAD27), regions to ignore as pixel boxes x0,x1,y0,y1)
SHEETS = {'565': dict(frame=(669, 5608, 407, 7237), lon=(-111.625, -111.5), lat=(44.0, 43.875), ignore=[(0, 1900, 0, 1500)]),         # Newdale; ignore = Henrys Fork river, not flood
          '566': dict(frame=None, lon=(-111.75, -111.625), lat=(44.0, 43.875), ignore=[]),                                            # St. Anthony
          '567': dict(frame=None, lon=(-111.875, -111.75), lat=(44.0, 43.875), ignore=[]),                                            # Parker
          '570': dict(frame=None, lon=(-112.0, -111.875), lat=(43.875, 43.75), ignore=[]),                                             # Menan Buttes
          '568': dict(frame=None, lon=(-111.75, -111.625), lat=(43.875, 43.75), ignore=[]),                                           # Moody (Sugar City at the top left)
          '569': dict(frame=None, lon=(-111.875, -111.75), lat=(43.875, 43.75), ignore=[])}                                           # Rexburg: the built-up area is tinted pink, not blue, so the town is only counted where the blue surrounds it


def find_frame(a, guess=(669, 5608, 407, 7237), win=520, width=4935, height=6830):
    """Map frame (neatline) of a 300 dpi sheet. The scans are offset by up to ~450 px, so the dark column/row of the neatline is searched in a wide window and the left/right
    (top/bottom) pair is chosen so that their separation equals the known quadrangle size at 300 dpi (7.5 arc-min: about 4935 x 6830 px); the pair is scored by the dark pixels along both lines."""
    dark = a.max(2) < 120; l0, r0, t0, b0 = guess
    def pair(prof, lo, hi, size):
        best = (-1, None)
        for x in range(lo, hi):
            for dx in range(size - 25, size + 26):
                if x + dx < len(prof): sc = prof[x] + prof[x + dx]; best = max(best, (sc, (x, x + dx)))
        return best[1]
    sub = dark[t0 + 300:b0 - 300]; colp = sub.sum(0).astype(float)
    l, r = pair(colp, l0 - win, l0 + win, width)
    sub = dark[:, l + 300:r - 300]; rowp = sub.sum(1).astype(float)
    t, b = pair(rowp, t0 - 140, t0 + 140, height)
    return (l, r, t, b)


def observed(sheet):
    """Boolean mask of the flood shading on the scan (300 dpi pixels), holes filled."""
    import subprocess, tempfile
    cfg = SHEETS[sheet]; tmp = Path(tempfile.mkdtemp(prefix='atlas_'))
    subprocess.run(['pdfimages', '-j', str(SRC / ('ha%s.pdf' % sheet)), str(tmp / 'p')], check=True)
    a = np.asarray(Image.open(next(tmp.glob('p-*.jpg'))).convert('RGB')).astype(int); R, G, B = a[..., 0], a[..., 1], a[..., 2]
    if cfg['frame'] is None: cfg['frame'] = find_frame(a); print('HA-%s frame found at' % sheet, cfg['frame'])
    m = (B - R >= 22) & (G - R >= 12) & (B >= 225) & (R <= 238)
    if __import__('os').environ.get('OBS_SMOOTH', '1') == '1':     # dot-screened flood shading (HA-567, parts of others): the individual dots are saturated but sparse, so also test the local mean colour
        k = 15; sm = [ndi.uniform_filter(c.astype(float), size=k) for c in (R, G, B)]
        m = m | ((sm[2] - sm[0] >= 10) & (sm[1] - sm[0] >= 6) & (sm[0] <= 240) & (sm[2] >= 215))
    if __import__('os').environ.get('OBS_URBAN', '1') == '1':      # built-up areas are tinted pink and the flood dot-screen is printed over the tint (Rexburg, HA-569): the local mean is
        bl = ((B - R >= 22) & (B >= 120)).astype(float)                # not blue there, so count the blue dots instead: at least 8 % of pixels in a 31 px window (dry ground 0 %, flooded town 14 %)
        pk = (ndi.uniform_filter(R.astype(float), size=31) - ndi.uniform_filter(G.astype(float), size=31) >= 12)    # only inside the pink tint, so blue river lines and labels on white do not count
        m = m | ((ndi.uniform_filter(bl, size=31) >= 0.08) & pk)
    l, r, t, b = cfg['frame']; m[:t] = 0; m[b:] = 0; m[:, :l] = 0; m[:, r:] = 0
    for x0, x1, y0, y1 in cfg['ignore']: m[y0:y1, x0:x1] = 0
    m = ndi.binary_opening(ndi.binary_closing(m, iterations=3), iterations=2)
    lab, n = ndi.label(m); sz = ndi.sum(m, lab, range(1, n + 1)); m = np.isin(lab, [i + 1 for i, s in enumerate(sz) if s > 20000])
    m = ndi.binary_closing(m, iterations=15); m = ndi.binary_fill_holes(m)           # contour lines and labels cut the shading; close them
    for f in tmp.iterdir(): f.unlink()
    tmp.rmdir(); return m


if __name__ == '__main__':
    c = SpecCase(sys.argv[1]); c.use_own_mesh(); E = np.load(RUNS / ((sys.argv[2] if len(sys.argv) > 2 else c.key) + '.npz')); m = c.mesh
    dep = E['wmax'] - E['zmin']; real = m.area >= 1.0; wet = (dep > 0.05) & real
    for sheet, cfg in SHEETS.items():
        obs = observed(sheet); l, r, t, b = cfg['frame']
        # Flooded pixels on the 30 m terrain, as flood-map software does: each terrain pixel takes the maximum water level of the model cell that contains it (nearest cell
        # point) and is flooded where that level is above the pixel's own ground; a cell's whole area is NOT counted because its lowest point is wet.
        import rasterio; from scipy.spatial import cKDTree
        ds = rasterio.open(Path.home() / 'DamAstra_runs/teton/teton_30m_utm12.tif'); zg = ds.read(1).astype(float); zg[zg < 0] = np.nan
        xy = np.column_stack([m.xc, m.yc]); tree = cKDTree(xy[real]); ridx = np.flatnonzero(real); csize = float(np.sqrt(np.median(m.area[real])))
        W0 = max(ds.index(0, 0)[0], 0)
        cols = np.arange(ds.shape[1]); rows = np.arange(ds.shape[0]); X = ds.transform.c + (cols + 0.5) * ds.transform.a; Y = ds.transform.f + (rows + 0.5) * ds.transform.e
        lonq = np.array([cfg['lon'][0], cfg['lon'][1]]); xs, ys = transform('EPSG:4267', 'EPSG:32612', [lonq[0], lonq[1], lonq[0], lonq[1]], [cfg['lat'][0], cfg['lat'][0], cfg['lat'][1], cfg['lat'][1]])
        j0, j1 = max(int((min(xs) - ds.transform.c) / ds.transform.a) - 5, 0), min(int((max(xs) - ds.transform.c) / ds.transform.a) + 5, ds.shape[1]); i0, i1 = max(int((max(ys) - ds.transform.f) / ds.transform.e) - 5, 0), min(int((min(ys) - ds.transform.f) / ds.transform.e) + 5, ds.shape[0])
        JJ, II = np.meshgrid(np.arange(j0, j1), np.arange(i0, i1)); PX, PY = X[JJ], Y[II]
        dist, k = tree.query(np.column_stack([PX.ravel(), PY.ravel()])); k = ridx[k]; inmod = (dist < 0.75 * csize * 1.5 + 1.0).reshape(PX.shape)
        lon, lat = transform('EPSG:32612', 'EPSG:4267', list(PX.ravel()), list(PY.ravel())); lon = np.array(lon); lat = np.array(lat)
        px = (l + (lon - cfg['lon'][0]) / (cfg['lon'][1] - cfg['lon'][0]) * (r - l)).reshape(PX.shape); py = (t + (cfg['lat'][0] - lat) / (cfg['lat'][0] - cfg['lat'][1]) * (b - t)).reshape(PX.shape)
        inq = inmod & (px >= l) & (px < r) & (py >= t) & (py < b) & np.isfinite(zg[II, JJ]); ix = np.clip(px.astype(int), 0, obs.shape[1] - 1); iy = np.clip(py.astype(int), 0, obs.shape[0] - 1)
        if not inq.any(): print('sheet HA-%s: no model cells inside the quadrangle' % sheet); continue
        w = ((E['wmax'][k].reshape(PX.shape) - zg[II, JJ]) > float(__import__('os').environ.get('WET_M', '0.05'))) & inq & wet[k].reshape(PX.shape); o = obs[iy, ix] & inq; A = 900.0
        hit = A * (o & w).sum(); miss = A * (o & ~w).sum(); fa = A * (~o & w).sum()
        print('sheet HA-%s (30 m pixels): observed flood %.2f km2 | model %.2f | both %.2f | missed (observed, model dry) %.2f | extra (model wet, observed dry) %.2f' % (
            sheet, A * o.sum() / 1e6, A * w.sum() / 1e6, hit / 1e6, miss / 1e6, fa / 1e6))
        print('  CSI (hits / (hits + misses + false alarms)) = %.2f ; bias (model / observed area) = %.2f' % (hit / (hit + miss + fa), A * w.sum() / max(A * o.sum(), 1)))
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 10)); img = np.zeros((obs.shape[0] // 4, obs.shape[1] // 4, 3)) + 1; sm = obs[::4, ::4]; img[sm] = (0.55, 0.75, 0.95)
        ax.imshow(img, extent=(0, obs.shape[1], obs.shape[0], 0));         ax.scatter(px[w][::3], py[w][::3], s=1, c='r', alpha=.5, label='model wet (>5 cm)'); ax.set_xlim(l, r); ax.set_ylim(b, t); ax.set_title('HA-%s: observed flood (blue) and model (red), CSI %.2f' % (sheet, hit / (hit + miss + fa))); ax.legend()
        out = Path.home() / ('DamAstra_runs/teton/atlas_%s.png' % sheet); fig.savefig(out, dpi=100); print('figure', out)
