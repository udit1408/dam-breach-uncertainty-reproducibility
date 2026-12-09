"""I1-I4 of the paper (docs/EXPERIMENT_DESIGN.md sections 11-14, 16, 17): are deprived communities over-represented in the dam-break danger
zone (I1) and among those reached fastest (I2); is the gap more than geography (I3); and how did it look in 1991 (I4)? No caste variables.
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs in ~/DamAstra_analysis_venv with PYTHONPATH=../src.

Per dam and scenario (F primary, D beside it), on the district grid of insight_common.Grid (the same grid as insight_change.py):
- villages: SHRUG 2.2 shrid polygons (Gujarat). The frame of a dam: villages with at least half of their GHSL 2010 people inside the model area
  (the valley the plan models). Resolution of an ambiguity: the design says 'computed within each dam' without naming the village set; the
  Erreygers index of a [0, 1] share scales with its mean, so a frame of whole districts (where almost every village has zero exposure) would
  make CI <= -0.05 unreachable by construction. The district frame is reported beside it as a sensitivity.
- village exposure (section 12): the population-weighted share of the village in the zone: GHSL 2010 (nearest epoch to the 2011 census) and,
  as the second source, WorldPop 2015 (the earliest WorldPop R2025A epoch on disk); area share where the source has no people in the village.
- zones: I1 the core zone (H3+ in >= 50 % of the members); I2 cells H3+ AND reached within 60 min of breach start (not wet before it) in >= 50 %
  of the members. Per-run zones (each member's H3+, and H3+ reached within 60 min) give the hydraulic spread.
- deprivation (2011): unified all-Gujarat three-indicator Census 2011 + SECC 2011-12 index across rural villages and urban towns: illiteracy
  (age 7+), low SECC consumption per person (-log), and SECC poverty rate. PC1 loadings are fixed on all complete Gujarat units
  (n = 17,923; never on any zone). Missing SECC values (161 census towns and 32 rural villages statewide) are imputed via sector-specific OLS
  on Census illiteracy within complete units of the same sector, retaining all units; the complete-case sensitivity (>= 2 indicators,
  no imputation) is reported in parallel. Population-weighted fractional rank R is computed across all Gujarat settlements jointly
  (0 = most deprived); rural and urban settlements are also checked separately.
- I1 / I2: Erreygers-corrected concentration index E = 8 cov_w(y, R) (y in [0, 1]; weights = census 2011 population). E < 0: exposure
  concentrated among the most deprived. Pooled with dam fixed effects (ranks and means within dams): population-weighted (sum_d W_d E_d / sum W_d,
  W_d the frame population) and dam-equal (mean of E_d). RR: exposure share of the most-deprived fifth (R < 0.2) over the least-deprived (R >= 0.8).
- decision (section 14.3; lock A13): the normalised index W = CI / (1 - mu) <= -0.05 (E reported beside it) in >= 90 % of combined draws (a random member's zone x a 5 km block bootstrap of villages, ranks
  recomputed), beats the spatial-permutation null at 5 % (999 rigid moves of zone and model area together within the districts, avoiding water;
  frame and ranks recomputed on each move; one-sided p = (1 + #{E_perm <= E}) / (1 + 999)), and holds for both population sources.
- I3: village regression (WLS, census 2011 weights, dam fixed effects, standard errors clustered by 5 km block): core-zone share on deprivation
  (1 - R: higher = more deprived), HAND (people-weighted mean, FABDEM), distance to the nearest OSM river (km) and town status. Holds if the
  deprivation coefficient > 0.
- I4: the two-indicator index the 1991 census supports (illiteracy, agricultural labourers among main workers; the mean of their state-wide
  z-scores, since the two are nearly uncorrelated across Gujarat villages and a first component would be arbitrary), 1991 and 2011, on the same core
  zone (y from GHSL 1990 and 2010; weights census 1991 and 2011). Reported, no sign claimed.
Outputs: <ensemble>/_insight/inequality_<dam>_<F|D>.json, inequality_pooled_<F|D>.json.
Usage: insight_inequality.py [DAM ...] [--scen F D] [--perm 999] [--draws 1000] [--seed 0]"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from insight_common import (Runs, Grid, Mover, pct, out_dir, available, jdump, villages, pca_score, CORE, PLAUS, ENS)

E_MIN = -0.05
UNI_COLS = ['illiterate', 'low_cons_uni', 'pov_rate_uni']


def indices():
    """State-wide unified 3-indicator deprivation scores per Gujarat shrid (higher = more deprived) and their loadings."""
    V = villages().copy()
    V['cons_pc_uni'] = np.where(V['urban'], V['secc_cons_pc_urban'], V['secc_cons_pc_rural'])
    V['pov_rate_uni'] = np.where(V['urban'], V['secc_pov_rate_urban'], V['secc_pov_rate_rural'])
    V['low_cons_uni'] = -np.log(np.where(V['cons_pc_uni'] > 0, V['cons_pc_uni'], np.nan))
    L = {}

    # Standardize each indicator across all finite Gujarat units; fit PC1 on complete units only
    Z = pd.DataFrame(index=V.index)
    for c in UNI_COLS:
        x = pd.to_numeric(V[c], errors='coerce').to_numpy(float)
        ok = np.isfinite(x)
        Z[c] = (x - x[ok].mean()) / x[ok].std()
    comp = Z.dropna()
    Xc = comp.to_numpy(float)
    _, s, vt = np.linalg.svd(Xc - Xc.mean(0), full_matrices=False)
    pc = vt[0] * np.sign(vt[0].sum())
    if np.corrcoef(Xc @ pc, comp['illiterate'].to_numpy(float))[0, 1] < 0:
        pc = -pc
    var_share = float(s[0] ** 2 / (s ** 2).sum())

    # Primary index: impute missing SECC via sector-specific OLS on z_illiterate (complete units of same sector)
    Z_sec = Z.copy()
    imputed_counts = {}
    for uflag, sec_name in ((False, 'rural'), (True, 'urban')):
        m_sec = V['urban'].fillna(False).to_numpy(bool) == uflag
        m_fit = m_sec & Z.notna().all(axis=1).to_numpy(bool)
        x_fit = Z.loc[m_fit, 'illiterate'].to_numpy(float)
        X_des = np.column_stack([np.ones(len(x_fit)), x_fit])
        for c in ('low_cons_uni', 'pov_rate_uni'):
            y_fit = Z.loc[m_fit, c].to_numpy(float)
            b = np.linalg.lstsq(X_des, y_fit, rcond=None)[0]
            m_mis = m_sec & Z[c].isna().to_numpy(bool) & Z['illiterate'].notna().to_numpy(bool)
            Z_sec.loc[m_mis, c] = b[0] + b[1] * Z.loc[m_mis, 'illiterate'].to_numpy(float)
            imputed_counts[f'{sec_name}_{c}'] = int(m_mis.sum())
    V['dep_full'] = np.where(Z_sec.notna().all(axis=1), Z_sec.to_numpy(float) @ pc, np.nan)
    L['unified'] = dict(
        cols=UNI_COLS,
        loadings=dict(zip(UNI_COLS, np.round(pc, 4).tolist())),
        variance_share=var_share,
        n_complete=int(len(comp)),
        n_total=int(np.isfinite(V['dep_full']).sum()),
        imputation='sector-specific OLS (z_col ~ 1 + z_illiterate) on complete units per sector',
        imputed_counts=imputed_counts,
    )

    # Sensitivity: complete-case unified index (>= 2 indicators present, zero imputation)
    s_np, l_np, v_np = pca_score(V, UNI_COLS, 2)
    V['dep_noproxy'] = s_np
    L['unified_complete_case'] = dict(
        cols=UNI_COLS, min_present=2, loadings=l_np, variance_share=v_np, n_valid=int(np.isfinite(s_np).sum())
    )

    for col, pair in (('dep91', ['illiterate91', 'ag_labour91']), ('dep11two', ['illiterate', 'ag_labour11m'])):  # equal-weight mean of z-scores: the two are nearly
        Z2 = V[pair].astype(float); V[col] = ((Z2 - Z2.mean()) / Z2.std()).mean(axis=1, skipna=False)               # uncorrelated (r ~ 0), so a first component is arbitrary
        L['two_indicator_' + col] = dict(method='mean of state-wide z-scores', corr=float(Z2.corr().iloc[0, 1]))

    # State-wide unified population-weighted fractional ranks (0 = most deprived across all Gujarat units)
    p11_w = pd.to_numeric(V['pc11_pca_tot_p'], errors='coerce').fillna(0.0).to_numpy(float)
    p91_w = pd.to_numeric(V['pc91_pca_tot_p'], errors='coerce').fillna(0.0).to_numpy(float)
    def _state_rank(sc_col, w_arr):
        s_arr = V[sc_col].to_numpy(float)
        ok = np.isfinite(s_arr) & (w_arr > 0)
        rk = np.full(len(V), np.nan)
        if ok.any(): rk[ok] = frank(s_arr[ok], w_arr[ok], None)
        return rk
    V['R_state_full'] = _state_rank('dep_full', p11_w)
    V['R_state_noproxy'] = _state_rank('dep_noproxy', p11_w)
    V['R_state_dep91'] = _state_rank('dep91', p91_w)
    V['R_state_dep11two'] = _state_rank('dep11two', p11_w)
    return V.set_index('shrid2'), L


def frank(score, w, sector=None):
    """Population-weighted fractional rank, 0 = most deprived (highest score). With sectors: ranked within each sector, then combined by ranks."""
    score = np.asarray(score, float); w = np.asarray(w, float)
    def one(s, ww):
        o = np.argsort(-s, kind='stable'); c = np.cumsum(ww[o]); r = np.empty(len(s)); r[o] = (c - ww[o] / 2) / max(c[-1], 1e-12); return r
    if sector is None: return one(score, w)
    rs = np.empty(len(score))
    for k in np.unique(sector):
        m = sector == k; rs[m] = one(score[m], w[m])
    return one(-rs, w)                                                               # combine: lower within-sector rank = more deprived


def erreygers(y, R, w):
    W = w.sum()
    if W <= 0: return np.nan
    yb = (w * y).sum() / W; rb = (w * R).sum() / W; return 8.0 * (w * (y - yb) * (R - rb)).sum() / W


def wagstaff(y, R, w):
    """Normalised concentration index (Wagstaff 2005): CI / (1 - mu), CI = 2 cov_w(y, R) / mu; range -1..1 for y in [0, 1]. The decision statistic of
    I1/I2 (lock A13: the Erreygers index is bounded by 4 mu, so -0.05 would be unreachable at mean shares near 1 %)."""
    W = w.sum()
    if W <= 0: return np.nan
    yb = (w * y).sum() / W; rb = (w * R).sum() / W
    if yb <= 0 or yb >= 1: return np.nan
    return 2.0 * (w * (y - yb) * (R - rb)).sum() / W / yb / (1.0 - yb)


def rr(y, R, w):
    lo, hi = R < 0.2, R >= 0.8
    a = (w[lo] * y[lo]).sum() / max(w[lo].sum(), 1e-12); b = (w[hi] * y[hi]).sum() / max(w[hi].sum(), 1e-12); return a / b if b > 0 else np.nan


class Villages:
    """Village-level shares on one grid."""

    def __init__(self, G, V):
        a = G.a; self.G = G; vid = a['vid']; self.inv = (vid >= 0) & (a['dist'] > 0); self.vid = vid[self.inv]; nv = self.nv = len(G.v)
        self.pix = {'ghsl': a['pop2010'][self.inv].astype(float), 'worldpop': a['wp2015'][self.inv].astype(float), 'ghsl1990': a['pop1990'][self.inv].astype(float)}
        self.tot = {k: np.bincount(self.vid, weights=v, minlength=nv) for k, v in self.pix.items()}; self.cnt = np.bincount(self.vid, minlength=nv)
        J = V.reindex(G.v['shrid2'])
        self.P11 = J['pc11_pca_tot_p'].to_numpy(float); self.P91 = J['pc91_pca_tot_p'].to_numpy(float); self.urban = J['urban'].fillna(False).to_numpy(bool)
        self.dep = {k: J['dep_' + k].to_numpy(float) for k in ('full', 'noproxy')}; self.dep91 = J['dep91'].to_numpy(float); self.dep11two = J['dep11two'].to_numpy(float)
        self.R_state = {k: J['R_state_' + k].to_numpy(float) for k in ('full', 'noproxy')}; self.R_state_i4 = {1991: J['R_state_dep91'].to_numpy(float), 2011: J['R_state_dep11two'].to_numpy(float)}
        self.cx = G.v['cx'].to_numpy(float); self.cy = G.v['cy'].to_numpy(float); self.shrid2 = G.v['shrid2'].to_numpy(str)
        self.district = J['district'].to_numpy(object)
        h = a['hand'][self.inv].astype(float); rv = a['river_km'][self.inv].astype(float); wq = self.pix['ghsl'] + 1e-6
        ok = np.isfinite(h); self.hand = np.bincount(self.vid[ok], weights=(h * wq)[ok], minlength=nv) / np.maximum(np.bincount(self.vid[ok], weights=wq[ok], minlength=nv), 1e-12)
        self.hand[np.bincount(self.vid[ok], minlength=nv) == 0] = np.nan
        ok = np.isfinite(rv); self.river = np.bincount(self.vid[ok], weights=(rv * wq)[ok], minlength=nv) / np.maximum(np.bincount(self.vid[ok], weights=wq[ok], minlength=nv), 1e-12)
        rows_ = np.clip(((G.T[1] - G.v['cy'].to_numpy()) // 100).astype(int), 0, G.H - 1); cols_ = np.clip(((G.v['cx'].to_numpy() - G.T[0]) // 100).astype(int), 0, G.W - 1)
        self.block = G.blocks()[rows_, cols_]

    def share(self, Z, src='ghsl'):
        """Share of each village's people (source src) in the 2-D mask Z (area share where the source has none)."""
        z = Z[self.inv]
        num = np.bincount(self.vid[z], weights=self.pix[src][z], minlength=self.nv); na = np.bincount(self.vid[z], minlength=self.nv)
        return np.where(self.tot[src] > 0, num / np.where(self.tot[src] > 0, self.tot[src], 1), na / np.maximum(self.cnt, 1))

    def frame(self, model_mask, dep):
        f = self.share(model_mask, 'ghsl') >= 0.5
        return f & (self.P11 > 0) & np.isfinite(dep)


def stat_set(y, R, w):
    return dict(W=wagstaff(y, R, w), E=erreygers(y, R, w), RR=rr(y, R, w), mean_share=float((w * y).sum() / max(w.sum(), 1e-12)))


def analyse(dam, scen, root, K, ND, rng, V, frames=('model', 'district')):
    R = Runs(dam, scen, root); info = R.summary()
    if R.R == 0: return dict(dam=dam, scenario=scen, runs=info, skipped='no ensemble members with status ok'), None
    P = R.freq('h3'); P60 = R.freq('r60'); plaus_c = (P >= PLAUS) & R.real
    G = Grid.for_zone(R, plaus_c); a = G.a; inside = a['dist'] > 0; VV = Villages(G, V)
    core = (G.on_grid(P, 0.0) >= CORE) & inside; core60 = (G.on_grid(P60, 0.0) >= CORE) & inside; model = G.in_model & inside
    dep = VV.dep['full']
    res = dict(dam=dam, scenario=scen, runs=info, districts=dict(zip(G.districts, G.district_names)),
               zone_km2=dict(core=float(core.sum() * 0.01), core_reached60=float(core60.sum() * 0.01), model_area=float(model.sum() * 0.01)))
    # ---- sanity: census vs GHSL totals over the districts
    dmask = np.isin(V['district'].to_numpy(object), G.districts)
    res['population_check'] = dict(census2011_districts=float(V.loc[dmask, 'pc11_pca_tot_p'].sum()), ghsl2010_districts=float(a['pop2010'][inside].sum()),
                                   worldpop2015_districts=float(a['wp2015'][inside].sum()), census2011_villages_on_grid=float(np.nansum(VV.P11)),
                                   villages_on_grid=int(VV.nv), villages_missing_index=int(np.isnan(dep).sum()))
    fr = {'model': VV.frame(model, dep), 'district': (VV.P11 > 0) & np.isfinite(dep) & (VV.cnt > 0)}
    nb = int(G.blocks().max()) + 1; out = {}; mults = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(ND)]).astype(float)
    pick = rng.integers(0, R.R, ND); runZ = {'core': [G.on_grid(R.mask('h3', j), False) & inside for j in range(R.R)],
                                             'core_reached60': [G.on_grid(R.mask('r60', j), False) & inside for j in range(R.R)]}
    for fname in frames:
        f = fr[fname]; w = VV.P11[f]; sec = VV.urban[f].astype(int); Rk = VV.R_state['full'][f]; Rk_np = VV.R_state['noproxy'][f]
        o = dict(villages=int(f.sum()), population2011=float(w.sum()), towns=int(sec.sum()))
        eval_ok = (f.sum() >= 5) and np.isfinite(Rk).all()
        for zname, Z in (('core', core), ('core_reached60', core60)):
            zo = {}
            for src in ('ghsl', 'worldpop'):
                y = VV.share(Z, src)[f]
                if not eval_ok:
                    s = dict(W=np.nan, E=np.nan, RR=np.nan, mean_share=float((w * y).sum() / max(w.sum(), 1e-12)) if len(w) else np.nan)
                    s['noproxy'] = dict(s); s['rural_only'] = None; s['urban_only'] = None
                    if fname == 'model':
                        s['per_run'] = pct([]); s['per_run_E'] = pct([]); s['per_run_C'] = pct([])
                        s['C'] = np.nan; s['combined'] = pct([]); s['share_combined_le_min'] = None; s['_comb'] = np.full(ND, np.nan)
                    zo[src] = s; continue
                s = stat_set(y, Rk, w)
                ok_np = np.isfinite(Rk_np)
                s['noproxy'] = stat_set(y[ok_np], Rk_np[ok_np], w[ok_np]) if ok_np.sum() >= 5 else dict(W=np.nan, E=np.nan, RR=np.nan, mean_share=np.nan)
                for nm, m in (('rural_only', sec == 0), ('urban_only', sec == 1)):
                    s[nm] = stat_set(y[m], Rk[m], w[m]) if m.sum() >= 5 else None
                if fname == 'model':
                    pr = [wagstaff(VV.share(z, src)[f], Rk, w) for z in runZ[zname]]; s['per_run'] = pct(pr)
                    for key_, fn_ in (('per_run_E', erreygers), ('per_run_C', None)):          # lock A23: E and the plain index C = W (1 - mu) per run
                        s[key_] = pct([(fn_(VV.share(z, src)[f], Rk, w) if fn_ else wagstaff(VV.share(z, src)[f], Rk, w) * (1 - (w * VV.share(z, src)[f]).sum() / w.sum())) for z in runZ[zname]])
                    if R.official:                                                             # lock A22: official map alone
                        yo = VV.share(G.on_grid(R.official['h3' if zname == 'core' else 'r60'] & R.real, False) & inside, src)[f]; o_ = stat_set(yo, Rk, w)
                        s['official'] = dict(o_, C=o_['W'] * (1 - o_['mean_share']))
                    s['C'] = s['W'] * (1 - s['mean_share'])
                    comb = []
                    for d in range(ND):
                        wm = w * mults[d][VV.block[f]]; yy = VV.share(runZ[zname][pick[d]], src)[f]
                        comb.append(wagstaff(yy, Rk, wm) if wm.sum() > 0 else np.nan)
                    comb = np.asarray(comb); s['combined'] = pct(comb); s['share_combined_le_min'] = float(np.nanmean(comb <= E_MIN)) if np.isfinite(comb).any() else None; s['_comb'] = comb
                zo[src] = s
            o[zname] = zo
        out[fname] = o
    # ---- spatial-permutation null (model frame): zone, I2 zone and model area moved together
    mv = Mover(inside & ~a['water'], a['water']); nulls = {(z, s): [] for z in ('core', 'core_reached60') for s in ('ghsl', 'worldpop')}; fails = 0
    for k in range(K):
        m_ = mv.move([core, core60, model], rng)
        if m_ is None: fails += 1; continue
        Ms = []
        for idx in m_:
            z = np.zeros(core.shape, bool); z.ravel()[idx] = True; Ms.append(z & inside)
        f = VV.frame(Ms[2], dep)
        if f.sum() < 5:
            for key in nulls: nulls[key].append(np.nan)
            continue
        w = VV.P11[f]; Rk = VV.R_state['full'][f]
        for (zn, src) in nulls: nulls[(zn, src)].append(wagstaff(VV.share(Ms[0] if zn == 'core' else Ms[1], src)[f], Rk, w))
    for (zn, src), nl in nulls.items():
        nl = np.asarray(nl, float); s = out['model'][zn][src]; ok = np.isfinite(nl); e = s['W']   # same statistic as the null (lock A13)
        s['perm'] = dict(n=int(ok.sum()), failed_placements=fails, p_one_sided=(float((1 + (nl[ok] <= e).sum()) / (1 + ok.sum())) if (np.isfinite(e) and ok.any()) else None), null=pct(nl))
        s['_null'] = nl if len(nl) == K else np.full(K, np.nan)
        if len(nl) < K:
            tmp_nl = np.full(K, np.nan); tmp_nl[:len(nl)] = nl; s['_null'] = tmp_nl
    for zn, lab in (('core', 'I1'), ('core_reached60', 'I2')):
        ok_ = []
        for src in ('ghsl', 'worldpop'):
            s = out['model'][zn][src]; ok_.append(bool(s.get('share_combined_le_min') is not None and s['share_combined_le_min'] >= 0.9 and s['perm']['p_one_sided'] is not None and s['perm']['p_one_sided'] < 0.05))
        out[lab + '_holds'] = bool(all(ok_))
    # ---- I4: two-indicator index, 1991 vs 2011, same core zone, model frame
    f = fr['model']; i4 = {}
    for yr, sc, P_, src in ((1991, VV.dep91, VV.P91, 'ghsl1990'), (2011, VV.dep11two, VV.P11, 'ghsl')):
        m = f & np.isfinite(sc) & (np.nan_to_num(P_) > 0)
        if m.sum() < 5: i4[yr] = None; continue
        w = P_[m]; y = VV.share(core, src)[m]; i4[yr] = dict(villages=int(m.sum()), **stat_set(y, VV.R_state_i4[yr][m], w))
    out['I4'] = i4
    # ---- I3 inputs (regression pooled over dams in main; global 5 km Mollweide block IDs)
    f = fr['model']; Rk = VV.R_state['full'][f]
    g_blk = ['%d_%d' % (int(np.floor(x / 5000.0)), int(np.floor(y / 5000.0))) for x, y in zip(VV.cx[f], VV.cy[f])]
    reg = pd.DataFrame(dict(dam=dam, shrid2=VV.shrid2[f], y=VV.share(core, 'ghsl')[f], y_wp=VV.share(core, 'worldpop')[f], deprivation=1 - Rk, hand=VV.hand[f], river_km=VV.river[f],
                            town=VV.urban[f].astype(float), w=VV.P11[f], block=g_blk))
    res['inequality'] = out
    return res, dict(out=out, reg=reg, W=float(VV.P11[fr['model']].sum()))


def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if not str(k).startswith('_')}
    return o


def regression(df):
    import statsmodels.api as sm
    d = df.dropna(subset=['y', 'deprivation', 'hand', 'river_km']); d = d[d['w'] > 0]
    if len(d) < 10: return dict(note='fewer than 10 villages with all covariates', n=int(len(d)))
    out = {}
    def _fit(cols, yv):
        X = d[cols].copy()
        if d['dam'].nunique() > 1: X = X.join(pd.get_dummies(d['dam'], prefix='dam', drop_first=True, dtype=float))
        X = sm.add_constant(X, has_constant='add'); groups = pd.factorize(d['block'])[0]
        m = sm.WLS(d[yv].astype(float), X.astype(float), weights=d['w'].astype(float)).fit(cov_type='cluster', cov_kwds={'groups': groups})
        return dict(coef=dict(m.params.round(5)), se=dict(m.bse.round(5)), p=dict(m.pvalues.round(4)), n=int(m.nobs),
                    n_clusters=int(groups.max() + 1), deprivation_coef_positive=bool(m.params['deprivation'] > 0))
    n_uniq = int(d['shrid2'].nunique()) if 'shrid2' in d.columns else int(len(d))
    for yv in ('y', 'y_wp'):
        m1 = _fit(['deprivation'], yv)
        m2 = _fit(['deprivation', 'town'], yv)
        m3 = _fit(['deprivation', 'hand', 'river_km', 'town'], yv)
        res_src = dict(m3)
        res_src['n_unique_villages'] = n_uniq
        res_src['m1_uncond'] = m1
        res_src['m2_town'] = m2
        res_src['m3_full'] = m3
        out['ghsl' if yv == 'y' else 'worldpop'] = res_src
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('dams', nargs='*'); ap.add_argument('--scen', nargs='+', default=['F', 'D'])
    ap.add_argument('--root', default=str(ENS)); ap.add_argument('--perm', type=int, default=999); ap.add_argument('--draws', type=int, default=1000); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); root = Path(a.root); rng = np.random.default_rng(a.seed); od = out_dir() if root == ENS else (root / '_insight'); od.mkdir(exist_ok=True)
    V, L = indices(); print('deprivation loadings (state-wide):', L, flush=True)
    pairs = [(d, s) for d, s in available(root) if s in a.scen and (not a.dams or d in [x.lower().replace(' ', '_') for x in a.dams])]
    for scen in a.scen:
        per = {}
        for dam, s in pairs:
            if s != scen: continue
            print('%s %s ...' % (dam, scen), flush=True)
            res, o = analyse(dam, scen, root, a.perm, a.draws, rng, V); res['index'] = L; jdump(od / ('inequality_%s_%s.json' % (dam, scen)), strip(res))
            if o is None: print('  skipped:', res.get('skipped')); continue
            per[dam] = o; q = o['out']; pc = res['population_check']
            print('  districts %s | census 2011 %.0f vs GHSL 2010 %.0f (x%.2f) | frame: %d villages (%d towns), %.0f people'
                  % (', '.join(res['districts'].values()), pc['census2011_districts'], pc['ghsl2010_districts'], pc['ghsl2010_districts'] / max(pc['census2011_districts'], 1),
                     q['model']['villages'], q['model']['towns'], q['model']['population2011']), flush=True)
            for zn, lab in (('core', 'I1'), ('core_reached60', 'I2')):
                for src in ('ghsl', 'worldpop'):
                    s = q['model'][zn][src]
                    print('  %s %-8s W %+.3f E %+.3f (RR %.2f, mean share %.3f) | per run %+.3f [%+.3f, %+.3f] | combined <= -0.05: %s | perm p %s | no-proxy E %+.3f | district frame E %+.3f'
                          % (lab, src, s['W'], s['E'], s['RR'], s['mean_share'], s['per_run'].get('median', np.nan), s['per_run'].get('p10', np.nan), s['per_run'].get('p90', np.nan),
                             s['share_combined_le_min'], s['perm']['p_one_sided'], s['noproxy']['E'], q['district'][zn][src]['E']), flush=True)
            print('  I4 (two indicators): 1991 %s | 2011 %s' % ({k: round(v, 3) for k, v in (q['I4'][1991] or {}).items()}, {k: round(v, 3) for k, v in (q['I4'][2011] or {}).items()}))
        if not per: continue
        dams = sorted(per); Wd = np.array([per[d]['W'] for d in dams]); pool = dict(dams=dams)
        for zn, lab in (('core', 'I1'), ('core_reached60', 'I2')):
            for src in ('ghsl', 'worldpop'):
                Es = np.array([per[d]['out']['model'][zn][src]['W'] for d in dams], float)   # pooled on the decision statistic (lock A13)
                ms = np.array([per[d]['out']['model'][zn][src]['mean_share'] for d in dams], float)
                W_exp = Wd * np.nan_to_num(ms, nan=0.0)
                C = np.array([per[d]['out']['model'][zn][src]['_comb'] for d in dams], float)
                Nn = min(len(per[d]['out']['model'][zn][src]['_null']) for d in dams); Nl = np.array([per[d]['out']['model'][zn][src]['_null'][:Nn] for d in dams], float)
                ok = np.isfinite(Es)
                pw = float(np.nansum(Wd[ok] * Es[ok]) / Wd[ok].sum()) if ok.any() else np.nan
                pw_exp = float(np.nansum(W_exp[ok] * Es[ok]) / W_exp[ok].sum()) if (ok.any() and W_exp[ok].sum() > 0) else np.nan
                de = float(np.nanmean(Es)) if ok.any() else np.nan
                c_den = np.sum(Wd[:, None] * np.isfinite(C), 0); cpw = np.where(c_den > 0, np.nansum(Wd[:, None] * C, 0) / np.where(c_den > 0, c_den, 1.0), np.nan)
                n_den = np.sum(Wd[:, None] * np.isfinite(Nl), 0); npw = np.where(n_den > 0, np.nansum(Wd[:, None] * Nl, 0) / np.where(n_den > 0, n_den, 1.0), np.nan)
                ce_den = np.sum(W_exp[:, None] * np.isfinite(C), 0); cpw_exp = np.where(ce_den > 0, np.nansum(W_exp[:, None] * C, 0) / np.where(ce_den > 0, ce_den, 1.0), np.nan)
                ne_den = np.sum(W_exp[:, None] * np.isfinite(Nl), 0); npw_exp = np.where(ne_den > 0, np.nansum(W_exp[:, None] * Nl, 0) / np.where(ne_den > 0, ne_den, 1.0), np.nan)
                cpw_de = np.nanmean(C, 0); npw_de = np.nanmean(Nl, 0)
                ok_npw = np.isfinite(npw); ok_exp = np.isfinite(npw_exp); ok_de = np.isfinite(npw_de)
                pool['%s_%s' % (lab, src)] = dict(
                    E_popweighted=pw, E_exposed_weighted=pw_exp, E_damequal=de,
                    combined_popweighted=pct(cpw), combined_exposed_weighted=pct(cpw_exp), combined_damequal=pct(cpw_de),
                    share_combined_le_min=float(np.nanmean(cpw <= E_MIN)),
                    perm_p=(float((1 + (npw[ok_npw] <= pw).sum()) / (1 + ok_npw.sum())) if (ok_npw.any() and np.isfinite(pw)) else None),
                    perm_p_exposed=(float((1 + (npw_exp[ok_exp] <= pw_exp).sum()) / (1 + ok_exp.sum())) if (ok_exp.any() and np.isfinite(pw_exp)) else None),
                    perm_p_damequal=(float((1 + (npw_de[ok_de] <= de).sum()) / (1 + ok_de.sum())) if (ok_de.any() and np.isfinite(de)) else None),
                    dams_E_negative=int((Es[ok] < 0).sum()), dams=int(ok.sum()))
        pool['I1_holds_at'] = '%d of %d' % (sum(per[d]['out']['I1_holds'] for d in dams), len(dams)); pool['I2_holds_at'] = '%d of %d' % (sum(per[d]['out']['I2_holds'] for d in dams), len(dams))
        pool['I3'] = regression(pd.concat([per[d]['reg'] for d in dams], ignore_index=True))
        jdump(od / ('inequality_pooled_%s.json' % scen), pool)
        print('POOLED %s:' % scen, {k: v for k, v in pool.items() if k != 'I3'}, flush=True)
        print('I3 %s:' % scen, pool['I3'], flush=True)
    print('wrote', od)


if __name__ == '__main__':
    main()
