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
- deprivation (2011): rural villages: first principal component of illiteracy (age 7+), agricultural labourers among workers, SECC rural poverty
  rate, kuccha walls and no all-weather road (Antyodaya 2019-20); towns (census 2011 urban): illiteracy and low SECC urban consumption per person
  (-log). Loadings are fixed on all Gujarat units of each sector (never on a zone). Each sector is ranked within the dam's frame (population-
  weighted fractional rank, most deprived first), then the sectors are combined by those ranks into one fractional rank R (0 = most deprived).
  Variant without the rurality proxies (agricultural labour, road); rural and urban villages separately.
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
from insight_common import (Runs, Grid, Mover, pct, out_dir, available, jdump, villages, pca_score, RURAL, RURAL_NOPROXY, URBAN, CORE, PLAUS, ENS)

E_MIN = -0.05


def indices():
    """State-wide deprivation scores per Gujarat shrid (higher = more deprived) and their loadings."""
    V = villages().copy(); ru = ~V['urban'].to_numpy(bool); ur = ~ru; L = {}
    for name, cols, mp in (('full', RURAL, 3), ('noproxy', RURAL_NOPROXY, 2)):
        sc = np.full(len(V), np.nan); s_r, l_r, v_r = pca_score(V[ru], cols, mp); sc[ru] = s_r; L['rural_' + name] = dict(loadings=l_r, variance_share=v_r)
        s_u, l_u, v_u = pca_score(V[ur], URBAN, 1); sc[ur] = s_u; L['urban'] = dict(loadings=l_u, variance_share=v_u); V['dep_' + name] = sc
    for col, pair in (('dep91', ['illiterate91', 'ag_labour91']), ('dep11two', ['illiterate', 'ag_labour11m'])):  # equal-weight mean of z-scores: the two are nearly
        Z = V[pair].astype(float); V[col] = ((Z - Z.mean()) / Z.std()).mean(axis=1, skipna=False)                 # uncorrelated (r ~ 0), so a first component is arbitrary
        L['two_indicator_' + col] = dict(method='mean of state-wide z-scores', corr=float(Z.corr().iloc[0, 1]))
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
        f = fr[fname]; w = VV.P11[f]; sec = VV.urban[f].astype(int); Rk = frank(dep[f], w, sec); o = dict(villages=int(f.sum()), population2011=float(w.sum()), towns=int(sec.sum()))
        for zname, Z in (('core', core), ('core_reached60', core60)):
            zo = {}
            for src in ('ghsl', 'worldpop'):
                y = VV.share(Z, src)[f]; s = stat_set(y, Rk, w)
                s['noproxy'] = stat_set(y, frank(VV.dep['noproxy'][f], w, sec), w)
                for nm, m in (('rural_only', sec == 0), ('urban_only', sec == 1)):
                    s[nm] = stat_set(y[m], frank(dep[f][m], w[m]), w[m]) if m.sum() >= 5 else None
                if fname == 'model':
                    pr = [wagstaff(VV.share(z, src)[f], Rk, w) for z in runZ[zname]]; s['per_run'] = pct(pr)
                    comb = []
                    for d in range(ND):
                        wm = w * mults[d][VV.block[f]]; yy = VV.share(runZ[zname][pick[d]], src)[f]
                        comb.append(wagstaff(yy, frank(dep[f], wm, sec), wm) if wm.sum() > 0 else np.nan)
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
        w = VV.P11[f]; Rk = frank(dep[f], w, VV.urban[f].astype(int))
        for (zn, src) in nulls: nulls[(zn, src)].append(wagstaff(VV.share(Ms[0] if zn == 'core' else Ms[1], src)[f], Rk, w))
    for (zn, src), nl in nulls.items():
        nl = np.asarray(nl, float); s = out['model'][zn][src]; ok = np.isfinite(nl); e = s['W']   # same statistic as the null (lock A13)
        s['perm'] = dict(n=int(ok.sum()), failed_placements=fails, p_one_sided=(float((1 + (nl[ok] <= e).sum()) / (1 + ok.sum())) if np.isfinite(e) and ok.any() else None), null=pct(nl))
        s['_null'] = nl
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
        w = P_[m]; y = VV.share(core, src)[m]; i4[yr] = dict(villages=int(m.sum()), **stat_set(y, frank(sc[m], w), w))
    out['I4'] = i4
    # ---- I3 inputs (regression pooled over dams in main)
    f = fr['model']; Rk = frank(dep[f], VV.P11[f], VV.urban[f].astype(int))
    reg = pd.DataFrame(dict(dam=dam, y=VV.share(core, 'ghsl')[f], y_wp=VV.share(core, 'worldpop')[f], deprivation=1 - Rk, hand=VV.hand[f], river_km=VV.river[f],
                            town=VV.urban[f].astype(float), w=VV.P11[f], block=['%s_%d' % (dam, b) for b in VV.block[f]]))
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
    for yv in ('y', 'y_wp'):
        X = d[['deprivation', 'hand', 'river_km', 'town']].copy()
        if d['dam'].nunique() > 1: X = X.join(pd.get_dummies(d['dam'], prefix='dam', drop_first=True, dtype=float))
        X = sm.add_constant(X, has_constant='add'); groups = pd.factorize(d['block'])[0]
        m = sm.WLS(d[yv].astype(float), X.astype(float), weights=d['w'].astype(float)).fit(cov_type='cluster', cov_kwds={'groups': groups})
        out['ghsl' if yv == 'y' else 'worldpop'] = dict(coef=dict(m.params.round(5)), se=dict(m.bse.round(5)), p=dict(m.pvalues.round(4)), n=int(m.nobs),
                                                         deprivation_coef_positive=bool(m.params['deprivation'] > 0))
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
                C = np.array([per[d]['out']['model'][zn][src]['_comb'] for d in dams])
                Nn = min(len(per[d]['out']['model'][zn][src]['_null']) for d in dams); Nl = np.array([per[d]['out']['model'][zn][src]['_null'][:Nn] for d in dams])
                ok = np.isfinite(Es); pw = float(np.nansum(Wd[ok] * Es[ok]) / Wd[ok].sum()) if ok.any() else np.nan
                cpw = np.nansum(Wd[:, None] * C, 0) / Wd.sum(); npw = np.nansum(Wd[:, None] * Nl, 0) / Wd.sum()
                pool['%s_%s' % (lab, src)] = dict(E_popweighted=pw, E_damequal=float(np.nanmean(Es)), combined_popweighted=pct(cpw),
                                                   share_combined_le_min=float(np.mean(cpw <= E_MIN)), perm_p=float((1 + (npw <= pw).sum()) / (1 + Nn)) if Nn else None,
                                                   dams_E_negative=int((Es < 0).sum()), dams=int(ok.sum()))
        pool['I1_holds_at'] = '%d of %d' % (sum(per[d]['out']['I1_holds'] for d in dams), len(dams)); pool['I2_holds_at'] = '%d of %d' % (sum(per[d]['out']['I2_holds'] for d in dams), len(dams))
        pool['I3'] = regression(pd.concat([per[d]['reg'] for d in dams], ignore_index=True))
        jdump(od / ('inequality_pooled_%s.json' % scen), pool)
        print('POOLED %s:' % scen, {k: v for k, v in pool.items() if k != 'I3'}, flush=True)
        print('I3 %s:' % scen, pool['I3'], flush=True)
    print('wrote', od)


if __name__ == '__main__':
    main()
