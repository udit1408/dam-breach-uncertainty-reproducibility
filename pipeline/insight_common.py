"""Shared machinery for the main-text insight analyses (docs/EXPERIMENT_DESIGN.md Part B: sections 11-14, 16, 17; docs/ENSEMBLE_DESIGN.md
sections 4-5; lock docs/EXPERIMENT_LOCK.md A1-A12): v2 ensemble runs -> per-cell zone frequencies; people per model cell and per 100 m pixel;
HAND; a 100 m district grid with the matching covariates; census villages with the deprivation indicators; rigid zone moves for the spatial-
permutation null; the 5 km block bootstrap. Used by insight_zones.py, insight_change.py and insight_inequality.py.
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar.
Runs in ~/DamAstra_analysis_venv with PYTHONPATH=../src (needs geopandas, rasterio, pyproj, scipy, osmium; no GPU stack).

Rules kept here (section 12, 14):
- runs: status 'ok' only; ensemble members are run id >= 0; the last CSV row of a run counts (retries); -1 is the official map (our run of the
  accepted plan); -100 the F no-breach base-flow reference. Arrival 'arr' is hours from run start (every 60 s; inf/NaN = never reached) and
  't_breach_h' hours from run start, so arrival from breach start = arr - t_breach_h (hours).
- H3+ = CWC class >= 3 (classes are already computed with the 0.05 m wet threshold by the harness).
- Every bin, threshold and channel-initiation area is a constant below, fixed before any population outcome is read; nothing is tuned on outcomes.
CRS: the mesh is in the plan terrain's CRS (UTM); GHSL is Mollweide (ESRI:54009, 100 m); WorldPop, SHRUG polygons, FABDEM, WorldCover and OSM are
EPSG:4326. All district-grid work is on the GHSL Mollweide 100 m grid."""
import os, csv, json, zipfile
from pathlib import Path
import numpy as np

from case import ROOT as HDF_ROOT, RUNS, DAMS as CASE_DAMS, DEFAULT_SCENARIO

X = Path.home() / 'DamAstra_data' / 'exposure'; SH = X / 'SHRUG' / '2.2'; DER = X / 'derived'
ENS = Path(os.environ.get('DAMASTRA_ENSEMBLE_DIR', str(RUNS / 'ensemble_v2')))         # v2 harness output (ensemble_v2.py)
SCEN = {'F': 'S_EG_00__S02-FW-PIP', 'D': 'S_EG_03__S05-DF-PIP'}                         # as ensemble_v2.SCEN (not imported: it needs the GPU stack)
MOLL = 'ESRI:54009'

# ---- fixed constants (design section 12; chosen before any result)
CORE, PLAUS = 0.50, 0.10                       # core zone: H3+ in >= 50 % of a scenario's runs; plausible zone: >= 10 %
REACH_H = (0.5, 1.0)                           # W: reached within 30 and 60 min of breach start (hours)
BLOCK_M = 5000.0                               # spatial block bootstrap: 5 km blocks (section 14.1)
PIX = 100.0                                    # district grid: the GHSL 100 m grid
CHANNEL_KM2 = 5.0                              # HAND: a cell is drainage when its contributing area is >= 5 km2 (fixed a priori)
BUF_M = 5000.0                                 # district grid buffer, so HAND and distances are not cut at the district edge
HAND_BINS = (2.0, 5.0, 10.0, 20.0, 50.0)       # m      -> 6 classes (coarsened exact matching)
SLOPE_BINS = (1.0, 2.0, 5.0, 10.0)             # degree -> 5 classes
ROAD_BINS = (0.5, 1.0, 2.0, 5.0)               # km     -> 5 classes
TOWN_BINS = (2.0, 5.0, 10.0, 20.0)             # km     -> 5 classes
POP75_BINS = (1e-6, 1.0, 5.0, 20.0, 100.0)     # people per 100 m pixel in 1975 -> 6 classes (0 is its own class)
ROADS = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link'}
GUJ_LL = (68.0, 20.0, 75.0, 25.0)              # Gujarat window (lon/lat) for the OSM and SHRUG extracts
WATER_CLASS = 80                               # ESA WorldCover 2021: permanent water bodies


def out_dir():
    d = ENS / '_insight'; d.mkdir(parents=True, exist_ok=True); return d


def case_name(dam):
    k = dam.lower().replace(' ', '_'); return k, {'und_iii': 'Und III'}.get(k, CASE_DAMS.get(k, CASE_DAMS.get(dam, dam)))


def case_key(dam, scen):
    k, _ = case_name(dam); s = SCEN[scen]; return k + ('' if s == DEFAULT_SCENARIO else '__' + s.split('__')[-1].lower())


def terrain(dam, scen):
    _, name = case_name(dam); t = sorted((HDF_ROOT / name / SCEN[scen] / 'Terrain').glob('*.tif'))
    if not t: raise FileNotFoundError('no plan terrain for %s %s under %s' % (dam, scen, HDF_ROOT / name / SCEN[scen] / 'Terrain'))
    return t[0]


def model_crs(dam, scen):
    import rasterio
    with rasterio.open(terrain(dam, scen)) as r: return r.crs


def stem(dam, scen):
    return '%s_%s' % (dam.lower().replace(' ', '_'), scen)


def available(root=None):
    """(dam stem, scenario) pairs with a CSV in the ensemble folder."""
    root = Path(root or ENS); out = []
    for f in sorted(root.glob('*_[FD].csv')):
        d, s = f.stem.rsplit('_', 1); out.append((d, s))
    return out


# ============================================================== runs
class Runs:
    """Ensemble members of one dam and scenario, read one run at a time (memory: only bit-packed masks are kept).
    Masks per member j: h3 (CWC class >= 3), r30 / r60 (H3+, not wet before the breach, arrival from breach start in [0, 0.5] / [0, 1] h),
    pre (wet at breach start, or F: wet in the no-breach base-flow run -100). official = H3+ of run -1."""

    def __init__(self, dam, scen, root=None):
        root = Path(root or ENS); self.dam, self.scen, self.stem = dam, scen, stem(dam, scen); d = root / self.stem
        rows = {}
        with open(root / (self.stem + '.csv')) as f:
            for r in csv.DictReader(f): rows[int(r['run'])] = r                    # the last row of a run counts (retries)
        self.rows = rows; M = np.load(d / 'mesh.npz'); self.mesh = {k: M[k] for k in M.files}; n = self.n = len(self.mesh['xc'])
        self.real = self.mesh['area'] >= 1.0
        self.excluded = {i: r['status'] for i, r in rows.items() if i >= 0 and r['status'] != 'ok'}
        ids = [i for i, r in rows.items() if i >= 0 and r['status'] == 'ok']
        self.missing_files = [i for i in ids if not (d / ('run_%d.npz' % i)).exists()]
        self.ids = sorted(i for i in ids if i not in self.missing_files)
        self.reps = np.array([int(rows[i]['rep']) if rows[i].get('rep', '') not in ('', None) else -1 for i in self.ids])
        self.th = [{k[3:]: float(v) for k, v in rows[i].items() if k.startswith('th_') and v not in ('', None)} for i in self.ids]
        self.mode = [rows[i].get('mode', '') for i in self.ids]
        self.base = None
        if scen == 'F' and rows.get(-100, {}).get('status') == 'ok' and (d / 'run_-100.npz').exists():
            self.base = np.load(d / 'run_-100.npz')['cls'][:n] > 0                  # wet by base flow alone: never 'reached by the breach'
        self.official = None
        if rows.get(-1, {}).get('status') == 'ok' and (d / 'run_-1.npz').exists():
            self.official = self._masks(d / 'run_-1.npz')
        nb = (n + 7) // 8; R = len(self.ids)
        self.pk = {k: np.zeros((R, nb), np.uint8) for k in ('h3', 'r30', 'r60', 'pre')}
        self.cnt = {k: np.zeros(n, np.int32) for k in ('h3', 'r30', 'r60')}
        self.cnt_rep = {}
        self.t_breach = np.full(R, np.nan)
        for j, i in enumerate(self.ids):                                            # stream: one run in memory at a time
            m = self._masks(d / ('run_%d.npz' % i)); self.t_breach[j] = m['tb']
            for k in self.pk: self.pk[k][j] = np.packbits(m[k])
            self.cnt['h3'] += m['h3']; self.cnt['r30'] += m['r30']; self.cnt['r60'] += m['r60']                  # r30/r60 lie inside H3+ by construction
            c = self.cnt_rep.setdefault(int(self.reps[j]), np.zeros(n, np.int32)); c += m['h3']

    def _masks(self, path):
        E = np.load(path); n = self.n; cls = E['cls'][:n].astype(np.int16); h3 = cls >= 3
        tb = float(E['t_breach_h']) if 't_breach_h' in E.files else np.nan
        a = E['arr'][:n].astype(np.float64) - tb                                    # hours from breach start; NaN / inf stay non-finite
        pre = E['wet_at_breach'][:n].astype(bool) if 'wet_at_breach' in E.files else np.zeros(n, bool)
        if self.base is not None: pre = pre | self.base
        fin = np.isfinite(a)
        with np.errstate(invalid='ignore'):
            r30 = h3 & ~pre & fin & (a >= 0) & (a <= REACH_H[0]); r60 = h3 & ~pre & fin & (a >= 0) & (a <= REACH_H[1])
        return dict(h3=h3, r30=r30, r60=r60, pre=pre, tb=tb)

    @property
    def R(self): return len(self.ids)

    def mask(self, kind, j):
        return np.unpackbits(self.pk[kind][j], count=self.n).astype(bool)

    def freq(self, kind='h3', reps=None):
        """Share of members with the mask set, per cell (optionally for a subset of replicates)."""
        if reps is None: return self.cnt[kind] / max(self.R, 1)
        sel = np.flatnonzero(np.isin(self.reps, list(reps))); c = np.zeros(self.n, np.int32)
        for j in sel: c += self.mask(kind, j)
        return c / max(len(sel), 1)

    def summary(self):
        return dict(members_ok=self.R, replicates=sorted(set(int(r) for r in self.reps)), excluded_status=self.excluded, missing_files=self.missing_files,
                    official=self.official is not None, base_flow_reference=self.base is not None, cells=self.n)


# ============================================================== people per model cell
def ghsl_tiles(product, epoch, bounds_moll=None):
    """GHSL R2023A 100 m tiles on disk for a product and epoch, optionally only those overlapping bounds (Mollweide); tile lookup by bounds."""
    import rasterio
    out = []
    for z in sorted((X / 'GHSL' / 'R2023A').glob('GHS_%s_E%d_GLOBE_R2023A_54009_100_V1_0_R*_C*.zip' % (product, epoch))):
        if not (z.parent / (z.name + '.ok')).exists(): continue
        p = 'zip://%s!/%s' % (z, next(n for n in zipfile.ZipFile(z).namelist() if n.endswith('.tif')))
        if bounds_moll is not None:
            with rasterio.open(p) as r:
                b = r.bounds
            if b.right <= bounds_moll[0] or b.left >= bounds_moll[2] or b.top <= bounds_moll[1] or b.bottom >= bounds_moll[3]: continue
        out.append(p)
    return out


def worldpop(year, iso='ind'):
    p = X / 'WorldPop' / 'Global2_R2025A' / ('%s_pop_%d_CN_100m_R2025A_v1.tif' % (iso, year))
    if not p.exists(): raise FileNotFoundError(p)
    return p


def cell_weights(R):
    """People per model cell, GHSL 1975 / 2025 and WorldPop 2025: each 100 m pixel goes to the nearest real cell centre within
    max(2 sqrt(median cell area), 150 m) (the method of ensemble_analysis.weights, with tile lookup instead of fixed tiles). Cached."""
    import rasterio
    from rasterio.warp import transform_bounds
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    key = case_key(R.dam, R.scen); f = out_dir() / ('weights_%s.npz' % key)
    if f.exists():
        W = dict(np.load(f))
        if all(len(v) == R.n for v in W.values()): return W
    m = R.mesh; real = np.flatnonzero(R.real); tree = cKDTree(np.column_stack([m['xc'][real], m['yc'][real]])); mcrs = model_crs(R.dam, R.scen)
    dmax = max(2.0 * float(np.sqrt(np.median(m['area'][real]))), 150.0); x0, x1, y0, y1 = m['xc'].min(), m['xc'].max(), m['yc'].min(), m['yc'].max()
    layers = {'ghsl1975': ('GHSL', 'POP', 1975), 'ghsl2025': ('GHSL', 'POP', 2025), 'worldpop2025': ('WP', None, 2025)}
    out = {}
    for name, (src, prod, ep) in layers.items():
        w = np.zeros(R.n)
        paths = ghsl_tiles(prod, ep, transform_bounds(mcrs, MOLL, x0, y0, x1, y1)) if src == 'GHSL' else [str(worldpop(ep))]
        if not paths: raise FileNotFoundError('no %s %s %d tile covers %s' % (src, prod, ep, R.dam))
        for p in paths:
            with rasterio.open(p) as r:
                bx = transform_bounds(mcrs, r.crs, x0, y0, x1, y1)
                win = rasterio.windows.from_bounds(*bx, r.transform).round_offsets().round_lengths()
                a = r.read(1, window=win, boundless=True, fill_value=0).astype(float); a[~np.isfinite(a) | (a < 0)] = 0.0
                T = r.window_transform(win); ii, jj = np.nonzero(a > 0)
                if not len(ii): continue
                px, py = rasterio.transform.xy(T, ii, jj); tr = Transformer.from_crs(r.crs, mcrs, always_xy=True)
                mx_, my_ = tr.transform(np.asarray(px), np.asarray(py)); d, k = tree.query(np.column_stack([mx_, my_])); keep = d <= dmax
                np.add.at(w, real[k[keep]], a[ii[keep], jj[keep]])
        out[name] = w
    np.savez(f, **out); return out


def cell_blocks(R):
    """5 km block id per model cell (model CRS)."""
    bx = np.floor(R.mesh['xc'] / BLOCK_M).astype(np.int64); by = np.floor(R.mesh['yc'] / BLOCK_M).astype(np.int64)
    _, b = np.unique(bx * 1000003 + by, return_inverse=True); return b


def block_draws(nblocks, B, rng):
    """B multiplicity vectors for a block bootstrap (blocks drawn with replacement)."""
    return np.stack([np.bincount(rng.integers(0, nblocks, nblocks), minlength=nblocks) for _ in range(B)]).astype(np.float64)


def pct(v, q=(10, 50, 90)):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v): return dict(n=0)
    p = np.percentile(v, q); return dict(n=int(len(v)), p10=float(p[0]), median=float(p[1]), p90=float(p[2]), mean=float(v.mean()))


# ============================================================== HAND (height above nearest drainage)
def hand(z, cell_m, channel_km2=CHANNEL_KM2):
    """HAND on a 2-D grid z (NaN = no data). Method (stated in the paper):
    1. depressions filled by priority flood with epsilon (Barnes, Lehman and Mulla 2014, Comput. Geosci. 62:117-127), seeded on the grid edge
       and on cells next to no-data;
    2. each cell drains to the neighbour that reached it in the flood (its lowest neighbour on the filled surface: D8 on the conditioned DEM);
    3. contributing area by accumulation along that tree; drainage = cells with area >= channel_km2;
    4. HAND = elevation minus the elevation of the first drainage cell downstream (Renno et al. 2008; Nobre et al. 2011), floored at 0.
    Cells that reach the grid edge without meeting a drainage cell take the edge cell as their drainage (an edge effect; the district grids carry a
    5 km buffer for that reason). Returns (hand, contributing area km2), NaN outside the data."""
    import heapq
    H, W = z.shape; N = H * W; valid = np.isfinite(z); zl = np.where(valid, z, np.inf).ravel().tolist()
    pad = np.pad(~valid, 1, constant_values=True)
    nbinv = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:] | pad[:-2, :-2] | pad[:-2, 2:] | pad[2:, :-2] | pad[2:, 2:]
    seeds = np.flatnonzero((valid & nbinv).ravel()).tolist()
    done = bytearray((~valid).ravel().astype(np.uint8).tobytes()); par = list(range(N)); order = []
    heap = [(zl[s], s) for s in seeds]; heapq.heapify(heap)
    for s in seeds: done[s] = 1
    eps = 1e-5; push, pop = heapq.heappush, heapq.heappop
    while heap:
        zc, i = pop(heap); order.append(i); r, c = divmod(i, W)
        for dr in (-1, 0, 1):
            rr = r + dr
            if rr < 0 or rr >= H: continue
            base = rr * W
            for dc in (-1, 0, 1):
                cc = c + dc
                if (dr == 0 and dc == 0) or cc < 0 or cc >= W: continue
                j = base + cc
                if done[j]: continue
                done[j] = 1; par[j] = i; zj = zl[j]
                if zj <= zc: zj = zc + eps; zl[j] = zj
                push(heap, (zj, j))
    a1 = (cell_m * cell_m) / 1e6; acc = [0.0] * N
    for i in order: acc[i] = a1
    for i in reversed(order):
        p = par[i]
        if p != i: acc[p] += acc[i]
    zo = z.ravel().tolist(); dz = [np.nan] * N
    for i in order:
        p = par[i]; dz[i] = zo[i] if (acc[i] >= channel_km2 or p == i) else dz[p]
    h = np.maximum(np.asarray(zo, float) - np.asarray(dz, float), 0.0).reshape(H, W); h[~valid] = np.nan
    A = np.asarray(acc, float).reshape(H, W); A[~valid] = np.nan
    return h, A


def mesh_hand(R):
    """HAND per model cell from the plan terrain (design section 12) resampled (average) to the mesh's median cell size; each cell takes the
    pixel under its centre. Cached per plan."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    key = case_key(R.dam, R.scen); f = out_dir() / ('hand_mesh_%s.npz' % key)
    if f.exists():
        v = np.load(f)['hand']
        if len(v) == R.n: return v
    cs = float(np.sqrt(np.median(R.mesh['area'][R.real]))); cs = max(cs, 10.0)
    with rasterio.open(terrain(R.dam, R.scen)) as r:
        b = r.bounds; Wd = int(np.ceil((b.right - b.left) / cs)); Hd = int(np.ceil((b.top - b.bottom) / cs))
        T = rasterio.transform.from_origin(b.left, b.top, cs, cs); z = np.full((Hd, Wd), np.nan, np.float32)
        reproject(rasterio.band(r, 1), z, src_transform=r.transform, src_crs=r.crs, dst_transform=T, dst_crs=r.crs, resampling=Resampling.average,
                  src_nodata=r.nodata, dst_nodata=np.nan)
    z = z.astype(np.float64); z[(z < -1000) | (z > 9000)] = np.nan
    h, _ = hand(z, cs)
    col = np.clip(((R.mesh['xc'] - b.left) / cs).astype(int), 0, Wd - 1); row = np.clip(((b.top - R.mesh['yc']) / cs).astype(int), 0, Hd - 1)
    v = h[row, col]; np.savez(f, hand=v, cell_m=cs); return v


def mesh_water(R):
    """ESA WorldCover 2021 permanent water (class 80) sampled at model cell centres. Cached per plan."""
    import rasterio
    from rasterio.transform import rowcol
    from pyproj import Transformer
    key = case_key(R.dam, R.scen); f = out_dir() / ('water_mesh_%s.npz' % key)
    if f.exists():
        v = np.load(f)['water'].astype(bool)
        if len(v) == R.n: return v
    mcrs = model_crs(R.dam, R.scen); xc = R.mesh['xc']; yc = R.mesh['yc']
    out = np.zeros(R.n, bool)
    for t in sorted((X / 'ESA_WorldCover' / 'v200_2021').glob('*_Map.tif')):
        with rasterio.open(t) as r:
            tx, ty = Transformer.from_crs(mcrs, r.crs, always_xy=True).transform(xc, yc)
            b = r.bounds
            inb = (tx >= b.left) & (tx < b.right) & (ty >= b.bottom) & (ty < b.top)
            if not inb.any(): continue
            rr, cc = rowcol(r.transform, tx[inb], ty[inb])
            rr = np.asarray(rr, int); cc = np.asarray(cc, int)
            valid = (rr >= 0) & (rr < r.height) & (cc >= 0) & (cc < r.width)
            if not valid.any(): continue
            rr_v = rr[valid]; cc_v = cc[valid]
            r0, r1 = int(rr_v.min()), int(rr_v.max()) + 1; c0, c1 = int(cc_v.min()), int(cc_v.max()) + 1
            win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
            arr = r.read(1, window=win)
            wvals = arr[rr_v - r0, cc_v - c0] == WATER_CLASS
            idx_inb = np.flatnonzero(inb)[valid]
            out[idx_inb] |= wvals
    np.savez(f, water=out); return out


# ============================================================== OSM lines (Gujarat), cached
def osm_lines():
    """Main roads (motorway-tertiary and links) and rivers (waterway=river) inside GUJ_LL from the Geofabrik western-zone extract (lon/lat).
    Cached at derived/osm_gujarat_lines.npz. Raises if the extract is missing."""
    f = DER / 'osm_gujarat_lines.npz'
    if f.exists():
        A = np.load(f); return {k: np.split(A[k + '_xy'], A[k + '_off'][1:-1]) for k in ('road', 'river')}
    import osmium
    pbf = X / 'OSM' / 'geofabrik_20261204' / 'western-zone-latest.osm.pbf'
    if not pbf.exists(): raise FileNotFoundError('India roads: %s missing' % pbf)
    W_, S_, E_, N_ = GUJ_LL; got = {'road': [], 'river': []}

    class Hd(osmium.SimpleHandler):
        def way(self, w):
            t = w.tags; k = 'road' if t.get('highway') in ROADS else ('river' if t.get('waterway') == 'river' else None)
            if k is None: return
            try: xy = np.array([(n.lon, n.lat) for n in w.nodes], float)
            except osmium.InvalidLocationError: return
            if len(xy) < 2 or xy[:, 0].max() < W_ or xy[:, 0].min() > E_ or xy[:, 1].max() < S_ or xy[:, 1].min() > N_: return
            got[k].append(xy)
    Hd().apply_file(str(pbf), locations=True, idx='flex_mem')
    save = {}
    for k, L in got.items():
        save[k + '_xy'] = np.concatenate(L) if L else np.zeros((0, 2)); save[k + '_off'] = np.concatenate([[0], np.cumsum([len(x) for x in L])]).astype(np.int64)
    DER.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, **save); return got


# ============================================================== census villages (SHRUG 2.2), Gujarat
def _table(zipname, csvname, cols):
    import pandas as pd
    with zipfile.ZipFile(SH / zipname) as z:
        head = z.open(csvname).readline().decode().strip().split(',')
        use = ['shrid2'] + [c for c in cols if c in head]
        return pd.read_csv(z.open(csvname), usecols=use, dtype={'shrid2': str})


def villages():
    """One row per Gujarat shrid (state 24): census 1991 / 2011 counts and the deprivation indicators (higher = more deprived). No caste variables."""
    import pandas as pd
    f = out_dir() / 'villages_gujarat.parquet'
    if f.exists(): return pd.read_parquet(f)
    p11 = _table('shrug-pca11-csv.zip', 'pc11_pca_clean_shrid.csv', ['pc11_pca_tot_p', 'pc11_pca_p_06', 'pc11_pca_p_lit', 'pc11_pca_tot_work_p', 'pc11_pca_main_al_p', 'pc11_pca_mainwork_p'])
    p91 = _table('shrug-pca91-csv.zip', 'pc91_pca_clean_shrid.csv', ['pc91_pca_tot_p', 'pc91_pca_p_06', 'pc91_pca_p_lit', 'pc91_pca_mainwork_p', 'pc91_pca_main_al_p'])
    sr = _table('shrug-secc-cons-rural-csv.zip', 'secc_cons_rural_shrid.csv', ['secc_cons_pc_rural', 'secc_pov_rate_rural'])
    su = _table('shrug-secc-cons-urban-csv.zip', 'secc_cons_urban_shrid.csv', ['secc_cons_pc_urban', 'secc_pov_rate_urban'])
    an = _table('shrug-antyodaya-csv.zip', 'antyodaya_shrid.csv', ['total_hhd', 'total_hhd_with_kuccha_wall_kucch', 'is_village_connected_to_all_weat'])
    with zipfile.ZipFile(SH / 'shrug-pc-keys-csv.zip') as z:
        ku = pd.read_csv(z.open('pc11u_shrid_key.csv'), dtype=str); kr = pd.read_csv(z.open('pc11r_shrid_key.csv'), dtype=str)
    ku = ku[ku['pc11_state_id'] == '24']; kr = kr[kr['pc11_state_id'] == '24']
    pu = ku.assign(p=pd.to_numeric(ku['pc11_pca_tot_p'], errors='coerce')).groupby('shrid2')['p'].sum()
    pr = kr.assign(p=pd.to_numeric(kr['pc11_pca_tot_p'], errors='coerce')).groupby('shrid2')['p'].sum()
    dist = pd.concat([ku[['shrid2', 'pc11_district_id']], kr[['shrid2', 'pc11_district_id']]]).drop_duplicates('shrid2').set_index('shrid2')['pc11_district_id']
    v = p11[p11['shrid2'].str.startswith('11-24-')]
    for t in (p91, sr, su, an): v = v.merge(t, on='shrid2', how='left')
    v['district'] = v['shrid2'].map(dist)
    v['urban'] = v['shrid2'].map(pu).fillna(0) > v['shrid2'].map(pr).fillna(0)      # a town when its urban population exceeds its rural one
    P = v['pc11_pca_tot_p'].where(v['pc11_pca_tot_p'] > 0)
    v['illiterate'] = 1 - v['pc11_pca_p_lit'] / (P - v['pc11_pca_p_06']).where(lambda s: s > 0)
    v['ag_labour'] = v['pc11_pca_main_al_p'] / v['pc11_pca_tot_work_p'].where(v['pc11_pca_tot_work_p'] > 0)
    v['kuccha'] = v['total_hhd_with_kuccha_wall_kucch'] / v['total_hhd'].where(v['total_hhd'] > 0)
    v['no_allweather_road'] = 1 - pd.to_numeric(v['is_village_connected_to_all_weat'], errors='coerce')
    v['low_consumption_urban'] = -np.log(v['secc_cons_pc_urban'].where(v['secc_cons_pc_urban'] > 0))
    P91 = v['pc91_pca_tot_p'].where(v['pc91_pca_tot_p'] > 0)                        # I4: the two indicators 1991 supports (and the same pair for 2011)
    v['illiterate91'] = 1 - v['pc91_pca_p_lit'] / (P91 - v['pc91_pca_p_06']).where(lambda s: s > 0)
    v['ag_labour91'] = v['pc91_pca_main_al_p'] / v['pc91_pca_mainwork_p'].where(v['pc91_pca_mainwork_p'] > 0)
    v['ag_labour11m'] = v['pc11_pca_main_al_p'] / v['pc11_pca_mainwork_p'].where(v['pc11_pca_mainwork_p'] > 0)
    for c in ('illiterate', 'ag_labour', 'kuccha', 'no_allweather_road', 'illiterate91', 'ag_labour91', 'ag_labour11m'):
        v[c] = v[c].clip(0, 1)
    v = v.reset_index(drop=True); v.to_parquet(f); return v


RURAL = ['illiterate', 'ag_labour', 'secc_pov_rate_rural', 'kuccha', 'no_allweather_road']
RURAL_NOPROXY = ['illiterate', 'secc_pov_rate_rural', 'kuccha']                 # without the rurality proxies (agricultural labour, road)
URBAN = ['illiterate', 'low_consumption_urban']


def pca_score(df, cols, min_present):
    """First principal component of the standardised indicators, loadings fixed on ALL Gujarat units of the sector (not on any zone), oriented so
    that a higher score is more deprived. Missing indicators take the state mean (0 after standardising); units with fewer than min_present
    indicators get NaN. Returns (score, loadings, variance share)."""
    Z = df[cols].astype(float); ok = Z.notna().sum(1) >= min_present; Zs = ((Z - Z[ok].mean()) / Z[ok].std()).fillna(0.0)
    u, s, vt = np.linalg.svd(Zs[ok].values - Zs[ok].values.mean(0), full_matrices=False); pc = vt[0] * np.sign(vt[0].sum())
    sc = np.where(ok, Zs.values @ pc, np.nan); return sc, dict(zip(cols, np.round(pc, 3).tolist())), float(s[0] ** 2 / (s ** 2).sum())


def dem_tiles(bounds_ll):
    """1-degree terrain tiles over (W, S, E, N): FABDEM V1-2 (gs_dem packages) where on disk, else Copernicus GLO-30 (a surface model), else
    missing. Returns (open datasets, {product: count}, [missing tile names]). Missing tiles leave the grid without terrain there: such pixels have
    no HAND or slope and are not used (the coverage is reported)."""
    import math, rasterio
    from gs_dem import _pack, _complete, _tag, TER
    W_, S_, E_, N_ = bounds_ll; out = []; got = {}; miss = []
    for la in range(math.floor(S_), math.ceil(N_)):
        for lo in range(math.floor(W_), math.ceil(E_)):
            z = _pack(la, lo); name = '%s_FABDEM_V1-2.tif' % _tag(la, lo); inner = []
            if _complete(z): inner = [n for n in zipfile.ZipFile(z).namelist() if n.endswith(name)]
            if inner: out.append(rasterio.open('zip://%s!/%s' % (z, inner[0]))); got['FABDEM V1-2'] = got.get('FABDEM V1-2', 0) + 1; continue
            c = TER / 'Copernicus_GLO30' / ('Copernicus_DSM_COG_10_%s%02d_00_%s%03d_00_DEM.tif' % ('N' if la >= 0 else 'S', abs(la), 'E' if lo >= 0 else 'W', abs(lo)))
            if c.exists(): out.append(rasterio.open(c)); got['Copernicus GLO-30'] = got.get('Copernicus GLO-30', 0) + 1; continue
            miss.append(_tag(la, lo))
    return out, got, miss


# ============================================================== the 100 m district grid
class Grid:
    """GHSL Mollweide 100 m grid over the districts touched by a zone (+5 km buffer). 2-D arrays (H, W):
    dist (district number, 0 outside), cell (model cell under the pixel or -1), pop{epoch} (GHSL POP), built{1975,2025} (GHSL BUILT_S, m2),
    wp2015 / wp2025 (WorldPop R2025A summed onto the grid), hand (m, FABDEM), slope (degree), road_km, river_km, town_km, water (WorldCover 80),
    vid (village index into self.v, -1 none). self.v: the villages on the grid (Gujarat shrids) with district, town flag, centroid block."""

    EPOCHS = (1975, 1990, 2000, 2010, 2020, 2025)

    @classmethod
    def for_zone(cls, R, plaus_cells):
        import geopandas as gpd
        from pyproj import Transformer
        D = gpd.read_file(DER / 'shrug_pc11dist' / 'district.gpkg'); D = D[D['pc11_state_id'] == '24'].reset_index(drop=True)
        mcrs = model_crs(R.dam, R.scen); tr = Transformer.from_crs(mcrs, 'EPSG:4326', always_xy=True)
        idx = np.flatnonzero(plaus_cells & R.real)
        if not len(idx): raise ValueError('empty plausible zone')
        lon, lat = tr.transform(R.mesh['xc'][idx], R.mesh['yc'][idx])
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs='EPSG:4326'); j = gpd.sjoin(pts, D, predicate='within')
        ids = sorted(set(j['pc11_district_id']))
        if not ids: raise ValueError('zone lies in no Gujarat district')
        key = 'districts_' + '-'.join(ids)                                              # shared by every dam whose zone touches the same districts
        return cls(R, D[D['pc11_district_id'].isin(ids)].reset_index(drop=True), key)

    def __init__(self, R, districts, key):
        self.key = key; f = out_dir() / ('grid_%s.npz' % key); self.districts = [str(x) for x in districts['pc11_district_id']]
        self.district_names = [str(x) for x in districts['district_name']]
        if f.exists():
            A = np.load(f, allow_pickle=False); self.T = tuple(A['T']); self.a = {k: A[k] for k in A.files if k != 'T'}
        else:
            self._build(R, districts); np.savez_compressed(f, T=np.array(self.T), **self.a)
        self.H, self.W = self.a['dist'].shape
        import pandas as pd
        V = villages(); g = pd.read_parquet(out_dir() / ('grid_%s_villages.parquet' % key))
        self.v = g.merge(V, on='shrid2', how='left')
        self._map_cells(R)

    # ---- geometry helpers
    def xy(self, rows, cols):
        x0, y1 = self.T[0], self.T[1]; return x0 + (cols + 0.5) * PIX, y1 - (rows + 0.5) * PIX

    def _build(self, R, districts):
        import rasterio, rasterio.features, geopandas as gpd
        from rasterio.warp import reproject, Resampling, transform_bounds
        from scipy import ndimage
        dm = districts.to_crs(MOLL); b = dm.total_bounds
        x0 = np.floor((b[0] - BUF_M) / PIX) * PIX; x1 = np.ceil((b[2] + BUF_M) / PIX) * PIX; y0 = np.floor((b[1] - BUF_M) / PIX) * PIX; y1 = np.ceil((b[3] + BUF_M) / PIX) * PIX
        W = int(round((x1 - x0) / PIX)); H = int(round((y1 - y0) / PIX)); self.T = (x0, y1); Tr = rasterio.transform.from_origin(x0, y1, PIX, PIX)
        a = {}; print('  grid %s: %d x %d pixels (%.0f km2)' % (self.key, H, W, H * W * 0.01), flush=True)
        a['dist'] = rasterio.features.rasterize([(g, k + 1) for k, g in enumerate(dm.geometry)], out_shape=(H, W), transform=Tr, fill=0, dtype='int16')
        bounds = (x0, y0, x1, y1)
        for ep in self.EPOCHS:
            a['pop%d' % ep] = self._ghsl('POP', ep, bounds, H, W)
        for ep in (1975, 2025):
            a['built%d' % ep] = self._ghsl('BUILT_S', ep, bounds, H, W)
        for yr in (2015, 2025):
            a['wp%d' % yr] = self._worldpop(yr, Tr, H, W)
        # terrain: FABDEM (Copernicus GLO-30 only if FABDEM is missing), average-resampled to the grid; HAND and slope on it
        ll = transform_bounds(MOLL, 'EPSG:4326', *bounds, densify_pts=51); srcs, got, miss = dem_tiles(ll)
        z = np.full((H, W), np.nan, np.float32)
        for s in srcs:
            tmp = np.full((H, W), np.nan, np.float32)
            reproject(rasterio.band(s, 1), tmp, src_transform=s.transform, src_crs=s.crs, dst_transform=Tr, dst_crs=MOLL, resampling=Resampling.average,
                      src_nodata=s.nodata, dst_nodata=np.nan); z = np.where(np.isfinite(tmp), tmp, z); s.close()
        z = z.astype(np.float64); z[(z < -1000) | (z > 9000)] = np.nan
        a['terrain_product'] = np.array('; '.join('%s: %d tiles' % (k, v) for k, v in got.items())); a['dem_missing_tiles'] = np.array(' '.join(miss))
        print('  HAND on %s, missing %s (%d cells) ...' % (a['terrain_product'], miss or 'none', np.isfinite(z).sum()), flush=True)
        a['hand'], _ = hand(z, PIX); a['hand'] = a['hand'].astype(np.float32)
        gy, gx = np.gradient(z, PIX); a['slope'] = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
        # permanent water (ESA WorldCover 2021, class 80; nearest sample at the pixel centre)
        wc = np.zeros((H, W), np.uint8)
        for t in sorted((X / 'ESA_WorldCover' / 'v200_2021').glob('*_Map.tif')):
            with rasterio.open(t) as s:
                bb = transform_bounds(MOLL, s.crs, *bounds)
                if bb[2] <= s.bounds.left or bb[0] >= s.bounds.right or bb[3] <= s.bounds.bottom or bb[1] >= s.bounds.top: continue
                tmp = np.zeros((H, W), np.uint8)
                reproject(rasterio.band(s, 1), tmp, src_transform=s.transform, src_crs=s.crs, dst_transform=Tr, dst_crs=MOLL, resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
                wc = np.where(tmp > 0, tmp, wc)
        a['water'] = wc == WATER_CLASS; a['wc_covered'] = wc > 0
        # distances (km) to main roads and rivers (OSM) and to census towns
        from shapely.geometry import LineString
        L = osm_lines(); tr_ = None
        for k in ('road', 'river'):
            geoms = gpd.GeoSeries([LineString(x) for x in L[k] if len(x) >= 2], crs='EPSG:4326').to_crs(MOLL)
            geoms = geoms[geoms.intersects(gpd.GeoSeries.from_xy([x0, x1], [y0, y1]).union_all().envelope)]
            r_ = rasterio.features.rasterize([(g, 1) for g in geoms], out_shape=(H, W), transform=Tr, fill=0, all_touched=True, dtype='uint8') if len(geoms) else np.zeros((H, W), np.uint8)
            a['%s_km' % k] = (ndimage.distance_transform_edt(r_ == 0) * PIX / 1000.0).astype(np.float32) if r_.any() else np.full((H, W), np.nan, np.float32)
            a['n_%s_lines' % k] = np.array(len(geoms))
        # villages and towns (SHRUG shrid polygons, Gujarat)
        vg = gpd.read_file(DER / 'shrug_shrid_poly' / 'shrid2_open.gpkg', bbox=ll); vg = vg[vg['shrid2'].astype(str).str.startswith('11-24-')].to_crs(MOLL).reset_index(drop=True)
        a['vid'] = rasterio.features.rasterize([(g, k + 1) for k, g in enumerate(vg.geometry)], out_shape=(H, W), transform=Tr, fill=0, dtype='int32') - 1
        V = villages().set_index('shrid2'); town = vg['shrid2'].map(V['urban']).fillna(False).to_numpy(bool)
        tm = np.isin(a['vid'], np.flatnonzero(town))
        a['town_km'] = (ndimage.distance_transform_edt(~tm) * PIX / 1000.0).astype(np.float32) if tm.any() else np.full((H, W), np.nan, np.float32)
        c = vg.geometry.representative_point()
        vg[['shrid2']].assign(cx=c.x.to_numpy(), cy=c.y.to_numpy()).to_parquet(out_dir() / ('grid_%s_villages.parquet' % self.key))
        self.a = a

    def _ghsl(self, product, epoch, bounds, H, W):
        import rasterio
        out = np.zeros((H, W), np.float32); paths = ghsl_tiles(product, epoch, bounds)
        if not paths: raise FileNotFoundError('GHSL %s E%d: no tile on disk covers %s' % (product, epoch, self.key))
        for p in paths:
            with rasterio.open(p) as r:
                win = rasterio.windows.from_bounds(*bounds, r.transform).round_offsets().round_lengths()
                a = r.read(1, window=win, boundless=True, fill_value=0, out_shape=(H, W)).astype(np.float32); a[~np.isfinite(a) | (a < 0)] = 0
                out += a
        return out

    def _worldpop(self, year, Tr, H, W):
        import rasterio
        from rasterio.warp import transform_bounds
        from pyproj import Transformer
        out = np.zeros((H, W), np.float32)
        with rasterio.open(worldpop(year)) as r:
            bb = transform_bounds(MOLL, r.crs, Tr.c, Tr.f - H * PIX, Tr.c + W * PIX, Tr.f, densify_pts=51)
            win = rasterio.windows.from_bounds(*bb, r.transform).round_offsets().round_lengths()
            a = r.read(1, window=win, boundless=True, fill_value=0).astype(np.float64); a[~np.isfinite(a) | (a < 0)] = 0
            ii, jj = np.nonzero(a > 0); px, py = rasterio.transform.xy(r.window_transform(win), ii, jj)
            mx, my = Transformer.from_crs(r.crs, MOLL, always_xy=True).transform(np.asarray(px), np.asarray(py))
        col = np.floor((mx - Tr.c) / PIX).astype(int); row = np.floor((Tr.f - my) / PIX).astype(int); k = (row >= 0) & (row < H) & (col >= 0) & (col < W)
        np.add.at(out, (row[k], col[k]), a[ii[k], jj[k]]); return out

    def _map_cells(self, R):
        """Model cell under each grid pixel: the nearest real cell centre within max(2 sqrt(median area), 150 m), as for the cell weights."""
        from pyproj import Transformer
        from scipy.spatial import cKDTree
        mcrs = model_crs(R.dam, R.scen); real = np.flatnonzero(R.real); m = R.mesh
        dmax = max(2.0 * float(np.sqrt(np.median(m['area'][real]))), 150.0)
        tr = Transformer.from_crs(mcrs, MOLL, always_xy=True); bx, by = tr.transform(m['xc'][real], m['yc'][real])
        r0 = max(int((self.T[1] - by.max() - dmax) // PIX) - 1, 0); r1 = min(int((self.T[1] - by.min() + dmax) // PIX) + 2, self.H)
        c0 = max(int((bx.min() - dmax - self.T[0]) // PIX) - 1, 0); c1 = min(int((bx.max() + dmax - self.T[0]) // PIX) + 2, self.W)
        cell = np.full((self.H, self.W), -1, np.int64)
        if r1 > r0 and c1 > c0:
            rr, cc = np.mgrid[r0:r1, c0:c1]; px, py = self.xy(rr.ravel(), cc.ravel())
            mx, my = Transformer.from_crs(MOLL, mcrs, always_xy=True).transform(px, py)
            d, k = cKDTree(np.column_stack([m['xc'][real], m['yc'][real]])).query(np.column_stack([mx, my])); k = np.where(d <= dmax, real[k], -1)
            cell[r0:r1, c0:c1] = k.reshape(rr.shape)
        self.cell = cell; self.in_model = cell >= 0

    def on_grid(self, cell_values, fill=0.0):
        """A per-cell array laid onto the grid (fill outside the model area)."""
        v = np.asarray(cell_values); out = np.full(self.cell.shape, fill, dtype=np.result_type(v.dtype, type(fill)))
        k = self.in_model; out[k] = v[self.cell[k]]; return out

    def blocks(self):
        nbx = self.W // 50 + 1; rr, cc = np.mgrid[0:self.H, 0:self.W]; return (rr // 50) * nbx + (cc // 50)

    def load_epoch(self, ep):
        """Return GHSL POP for epoch ep on this grid, reading and caching E1980/E1985/E1995 if absent from grid_*.npz."""
        key_ep = 'pop%d' % int(ep)
        if key_ep in self.a: return self.a[key_ep]
        cf = out_dir() / ('grid_%s_%s.npz' % (self.key, key_ep))
        if cf.exists():
            arr = np.load(cf)[key_ep]; self.a[key_ep] = arr; return arr
        x0, y1 = self.T[0], self.T[1]; x1 = x0 + self.W * PIX; y0 = y1 - self.H * PIX
        arr = self._ghsl('POP', int(ep), (x0, y0, x1, y1), self.H, self.W)
        np.savez_compressed(cf, **{key_ep: arr}); self.a[key_ep] = arr; return arr

    def strata_nopost(self):
        """CEM strata without post-treatment road_km and town_km (time-invariant HAND, slope, 1975 pop only)."""
        a = self.a; ok = (a['dist'] > 0) & ~a['water']
        cols = []
        for v, bins in ((a['hand'], HAND_BINS), (a['slope'], SLOPE_BINS), (a['pop1975'], POP75_BINS)):
            ok &= np.isfinite(v); cols.append((np.digitize(np.nan_to_num(v, nan=0.0), bins), len(bins) + 1))
        s = np.zeros(self.cell.shape, np.int64); mult = 1
        for c, k in cols: s += c * mult; mult *= k
        return np.where(ok, s, -1), mult

    def strata(self):
        """Coarsened-exact-matching stratum per pixel (-1 when not usable: outside the districts, permanent water, missing covariate)."""
        a = self.a; ok = (a['dist'] > 0) & ~a['water']
        cols = []
        for v, bins in ((a['hand'], HAND_BINS), (a['slope'], SLOPE_BINS), (a['road_km'], ROAD_BINS), (a['town_km'], TOWN_BINS), (a['pop1975'], POP75_BINS)):
            ok &= np.isfinite(v); cols.append((np.digitize(np.nan_to_num(v, nan=0.0), bins), len(bins) + 1))
        s = np.zeros(self.cell.shape, np.int64); mult = 1
        for c, k in cols: s += c * mult; mult *= k
        return np.where(ok, s, -1), mult


# ============================================================== rigid zone moves (spatial-permutation null, section 14.2)
class Mover:
    """Moves a set of masks (2-D bool, same grid) by one rigid transform: rotation by a uniform angle about the first mask's centroid and a
    shift of that centroid to a uniformly drawn pixel of 'inside' (the usable district pixels). Accepted when the moved first mask's share on
    'inside' is at least 95 % of the original's and its permanent-water share exceeds the original's by at most 5 points ('avoiding water'). Inverse mapping, so the moved shape has no holes."""

    def __init__(self, inside, water):
        self.inside = inside; self.water = water; self.cand = np.flatnonzero(inside.ravel()); self.H, self.W = inside.shape

    def move(self, masks, rng, tries=500):
        ref = masks[0]; r0, c0 = np.nonzero(ref)
        if not len(r0): return None
        cy, cx = r0.mean(), c0.mean(); w0 = float(self.water[ref].mean()); v0 = float(self.inside[ref].mean()); n0 = len(r0)
        U = np.logical_or.reduce(masks); ur, uc = np.nonzero(U); rad = int(np.ceil(np.sqrt(((ur - cy) ** 2 + (uc - cx) ** 2).max()))) + 1
        for _ in range(tries):
            th = rng.uniform(0, 2 * np.pi); t = self.cand[rng.integers(len(self.cand))]; ty, tx = divmod(int(t), self.W)
            ra = np.arange(max(ty - rad, 0), min(ty + rad + 1, self.H)); ca = np.arange(max(tx - rad, 0), min(tx + rad + 1, self.W))
            rr, cc = np.meshgrid(ra, ca, indexing='ij'); dy = rr - ty; dx = cc - tx; co, si = np.cos(th), np.sin(th)
            sy = np.rint(cy + co * dy + si * dx).astype(np.int64); sx = np.rint(cx - si * dy + co * dx).astype(np.int64)
            ok = (sy >= 0) & (sy < self.H) & (sx >= 0) & (sx < self.W); sy = np.where(ok, sy, 0); sx = np.where(ok, sx, 0)
            out = [ok & m[sy, sx] for m in masks]; k = out[0]
            if k.sum() < 0.9 * n0: continue                                          # cut by the grid edge
            tr_, tc_ = rr[k], cc[k]
            if self.inside[tr_, tc_].mean() < 0.95 * v0 or self.water[tr_, tc_].mean() > w0 + 0.05: continue
            return [(rr[o] * self.W + cc[o]) for o in out]                           # flat pixel indices per mask
        return None


def jdump(path, obj):
    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, (np.bool_,)): return bool(o)
        raise TypeError(type(o))
    def clean(o):
        if isinstance(o, float) and not np.isfinite(o): return None
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        return o
    Path(path).write_text(json.dumps(clean(obj), indent=1, default=conv))
