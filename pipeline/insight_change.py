"""C1, C2 and C-after of the paper (docs/EXPERIMENT_DESIGN.md sections 11-14, 16, 17): did people (C1) and built-up land (C2) grow faster in
the dam-break danger zone than on matched land outside it?
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs in ~/DamAstra_analysis_venv with PYTHONPATH=../src.

Per dam and scenario (F primary, D beside it; never mixed), on the GHSL Mollweide 100 m grid of the districts the plausible zone touches
(SHRUG PC11 districts; insight_common.Grid):
- zone: the core zone (H3+ in >= 50 % of the members), a pixel taking the model cell under it. Per-run zones (each member's H3+) give the
  hydraulic spread.
- matched control (section 12): pixels of the same districts outside the plausible zone (H3+ in >= 10 %), not permanent water (WorldCover 80),
  matched by coarsened exact matching on HAND (FABDEM 100 m, insight_common.hand), slope, distance to the nearest main road (OSM motorway-
  tertiary), distance to the nearest census town (SHRUG 2011 towns) and 1975 population per pixel (GHSL); bins are fixed in insight_common.
  CEM weights: in each stratum the control pixels count n_zone / n_control each, the expected value of a one-to-one random match. Zone pixels in
  strata without controls are dropped (the matched share is reported).
- G = (zone growth) / (matched-control growth), growth = sum at the end epoch / sum at the start epoch.
  C1 primary: GHSL POP 1975 -> 2025. C1 second source: census villages 1991 -> 2011 (SHRUG PCA): each village's 1991 and 2011 counts are split
  between zone, matched control and the rest by the share of its GHSL 2010 people on those pixels (area share where GHSL has no people);
  villages without a 1991 or 2011 count are left out. C2: GHSL BUILT_S 1975 -> 2025.
- decision (section 14.3): G >= 1.1 in at least 90 % of the combined draws (a random member's zone x a 5 km block-bootstrap draw), beats the
  spatial-permutation null at 5 % (999 rigid moves of the core and plausible zones within their districts, rotation and shift, avoiding water;
  one-sided p = (1 + #{G_perm >= G}) / (1 + 999)), and holds for both sources (GHSL and census).
- C-after (secondary): the five dams completed after 1975 (Wanakbori 1980, Ingorala 1985, Dijio 1986, Dholi 1995, Und III 1999): the zone's
  relative growth (G) per year after completion against before: (G_after^(1/years_after)) / (G_before^(1/years_before)); holds if > 1.
  Periods use the GHSL epochs on disk: before = 1975 to the last epoch at or before completion, after = the first epoch at or after completion
  to 2025. A period of zero length is reported as not computable (the epochs it needs are named).
- a dam whose zone held under 200 people in 1975 (GHSL) is flagged 'small_base' (rule of q3q4_first.py: a ratio from almost nothing); the
  dam-equal pool is also given without such dams.
- moved zones (null) must land on usable pixels: in the districts, with terrain and covariates.
- pooled over dams: population-weighted (sums over dams of zone and CEM-weighted control totals) and dam-equal (geometric mean of G); per-dam
  'holds at k of n' with a one-sided sign test on G > 1.
Outputs: <ensemble>/_insight/change_<dam>_<F|D>.json and change_pooled_<F|D>.json.
Usage: insight_change.py [DAM ...] [--scen F D] [--perm 999] [--draws 1000] [--seed 0]"""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from insight_common import Runs, Grid, Mover, pct, out_dir, available, jdump, CORE, PLAUS, ENS

AFTER = {'wanakbori': 1980, 'ingorala': 1985, 'dijio': 1986, 'dholi': 1995, 'und_iii': 1999}       # completion years (design section 11)
ALL_EPOCHS = (1975, 1980, 1985, 1990, 1995, 2000, 2010, 2020, 2025)
G_MIN = 1.1


class Matcher:
    """CEM bookkeeping on one grid: strata, the valid pixels, block ids, per-pixel values for each measure."""

    def __init__(self, G, strata_fn=None):
        a = G.a; self.G = G; self.st, self.nst = strata_fn() if strata_fn else G.strata(); self.valid = self.st >= 0; self.blk = G.blocks(); self.nblk = int(self.blk.max()) + 1
        self.vals = {'POP': (a['pop1975'], a['pop2025']), 'BUILT_S': (a['built1975'], a['built2025']), 'POP9025': (a['pop1990'], a['pop2025'])}
        for e in Grid.EPOCHS: self.vals['POP%d' % e] = (a['pop%d' % e], a['pop%d' % e])                 # single epochs (C-after)
        # census apportioning: village of each pixel, GHSL 2010 share of the village (area share where GHSL is empty)
        vid = a['vid']; self.vid = vid; nv = len(G.v); self.nv = nv; inv = vid >= 0
        p10 = a['pop2010'].astype(np.float64); tot = np.bincount(vid[inv], weights=p10[inv], minlength=nv); cnt = np.bincount(vid[inv], minlength=nv)
        self.pshare = np.zeros(vid.shape); v_ = vid[inv]
        self.pshare[inv] = np.where(tot[v_] > 0, p10[inv] / np.where(tot[v_] > 0, tot[v_], 1), 1.0 / np.maximum(cnt[v_], 1))
        P91 = G.v['pc91_pca_tot_p'].to_numpy(float); P11 = G.v['pc11_pca_tot_p'].to_numpy(float); ok = (P91 > 0) & (P11 > 0)
        self.P91 = np.where(ok, P91, 0.0); self.P11 = np.where(ok, P11, 0.0); self.vblk = None
        self.total = {k: self._sums(self.valid, k) for k in ('POP', 'BUILT_S', 'POP9025')}

    def _sums(self, mask, key, flat=False):
        st = self.st.ravel()[mask] if flat else self.st[mask]; v0, v1 = self.vals[key]; v0 = v0.ravel()[mask] if flat else v0[mask]; v1 = v1.ravel()[mask] if flat else v1[mask]
        return np.stack([np.bincount(st, minlength=self.nst), np.bincount(st, weights=v0, minlength=self.nst), np.bincount(st, weights=v1, minlength=self.nst)])

    @staticmethod
    def ratio(T, C):
        m = (T[0] > 0) & (C[0] > 0)
        if not m.any(): return np.nan, 0.0, (np.nan,) * 4
        w = T[0][m] / C[0][m]; z0, z1 = T[1][m].sum(), T[2][m].sum(); c0, c1 = (w * C[1][m]).sum(), (w * C[2][m]).sum()
        g = (z1 / z0) / (c1 / c0) if min(z0, c0) > 0 and c1 > 0 else np.nan
        return g, float(T[0][m].sum() / max(T[0].sum(), 1)), (z0, z1, c0, c1)

    def G_for(self, treated, plaus, key):
        """treated, plaus: 2-D bool masks. Control = valid and outside plaus."""
        T = self._sums(treated & self.valid, key); C = self.total[key] - self._sums(plaus & self.valid, key)
        return self.ratio(T, C)

    def cem_weights(self, treated, plaus):
        """Per-pixel control weight n_zone/n_control in matched strata (0 elsewhere) and the matched-treated mask."""
        T = np.bincount(self.st[treated & self.valid], minlength=self.nst); ctrl = self.valid & ~plaus; C = np.bincount(self.st[ctrl], minlength=self.nst)
        m = (T > 0) & (C > 0); wst = np.where(m, T / np.maximum(C, 1), 0.0); w = np.zeros(self.st.shape); w[ctrl] = wst[self.st[ctrl]]
        return w, treated & self.valid & m[np.maximum(self.st, 0)] & (self.st >= 0)

    def census(self, treated, plaus, vmult=None):
        """C1 on the census: villages' 1991 and 2011 counts apportioned by GHSL 2010 shares to the matched zone and the CEM-weighted control."""
        w, tm = self.cem_weights(treated, plaus); inv = self.vid >= 0
        s = np.bincount(self.vid[inv & tm], weights=self.pshare[inv & tm], minlength=self.nv)
        c = np.bincount(self.vid[inv], weights=(w * self.pshare)[inv], minlength=self.nv)
        P91, P11 = self.P91, self.P11
        if vmult is not None: P91, P11 = P91 * vmult, P11 * vmult
        z91, z11, c91, c11 = (s * P91).sum(), (s * P11).sum(), (c * P91).sum(), (c * P11).sum()
        g = (z11 / z91) / (c11 / c91) if min(z91, c91, c11) > 0 else np.nan
        return g, (z91, z11, c91, c11)

    def pairs(self, mask, key):
        """(block, stratum) aggregates of a pixel set: block, stratum, count, start sum, end sum."""
        b = self.blk[mask]; st = self.st[mask]; v0, v1 = self.vals[key]; u, inv = np.unique(b * self.nst + st, return_inverse=True)
        return u // self.nst, u % self.nst, np.bincount(inv), np.bincount(inv, weights=v0[mask]), np.bincount(inv, weights=v1[mask])

    def boot_G(self, treated, plaus, key, mult, ctrl=None):
        """G under a block-bootstrap multiplicity vector (one weight per 5 km block); ctrl = precomputed control pairs."""
        def s(pr):
            b, st, n, v0, v1 = pr; wm = mult[b]
            return np.stack([np.bincount(st, weights=wm * n, minlength=self.nst), np.bincount(st, weights=wm * v0, minlength=self.nst), np.bincount(st, weights=wm * v1, minlength=self.nst)])
        return self.ratio(s(self.pairs(treated & self.valid, key)), s(ctrl if ctrl is not None else self.pairs(self.valid & ~plaus, key)))


def analyse(dam, scen, root, K, ND, rng):
    R = Runs(dam, scen, root); info = R.summary()
    if R.R == 0: return dict(dam=dam, scenario=scen, runs=info, skipped='no ensemble members with status ok'), None
    P = R.freq('h3'); core_c = (P >= CORE) & R.real; plaus_c = (P >= PLAUS) & R.real
    G = Grid.for_zone(R, plaus_c); a = G.a; M = Matcher(G); inside = a['dist'] > 0
    Pg = G.on_grid(P, 0.0); core = (Pg >= CORE) & inside; plaus = (Pg >= PLAUS) & inside
    res = dict(dam=dam, scenario=scen, runs=info, districts=dict(zip(G.districts, G.district_names)),
               grid=dict(key=G.key, km2_districts=float(inside.sum() * 0.01), zone_km2=float(core.sum() * 0.01), plausible_km2=float(plaus.sum() * 0.01),
                         zone_pixels_usable=int((core & M.valid).sum()), control_pixels=int((M.valid & ~plaus).sum()), terrain=str(a.get('terrain_product', '')),
                         osm_road_lines=int(a['n_road_lines']), osm_river_lines=int(a['n_river_lines']), strata=int(M.nst),
                         worldcover_coverage=float(a['wc_covered'][inside].mean())))
    if not (core & M.valid).any(): res['skipped'] = 'core zone has no usable pixel in the districts'; return res, None
    # ---- covariate balance (zone vs CEM-weighted control)
    w, tm = M.cem_weights(core, plaus); bal = {}
    for k in ('hand', 'slope', 'road_km', 'town_km', 'pop1975'):
        v = a[k].astype(float); bal[k] = dict(zone_all=float(np.nanmean(v[core & M.valid])), zone_matched=float(np.nanmean(v[tm])),
                                                 control_weighted=float(np.nansum(w * np.nan_to_num(v)) / max(w.sum(), 1e-12)), control_unweighted=float(np.nanmean(v[M.valid & ~plaus])))
    res['balance'] = bal
    # ---- point estimates, per run, bootstrap, combined draws
    out = {}; per_run_masks = [G.on_grid(R.mask('h3', j), False) & inside for j in range(R.R)]
    mults = np.stack([np.bincount(rng.integers(0, M.nblk, M.nblk), minlength=M.nblk) for _ in range(ND)]).astype(float)
    rows_ = np.clip(((G.T[1] - G.v['cy'].to_numpy()) // 100).astype(int), 0, G.H - 1); cols_ = np.clip(((G.v['cx'].to_numpy() - G.T[0]) // 100).astype(int), 0, G.W - 1)
    vblk = M.blk[rows_, cols_]; pick = rng.integers(0, R.R, ND)
    for key in ('POP', 'BUILT_S', 'POP9025'):
        g, ms, sums = M.G_for(core, plaus, key); pr = [M.G_for(z, plaus, key)[0] for z in per_run_masks]; cp = M.pairs(M.valid & ~plaus, key)
        comb = np.array([M.boot_G(per_run_masks[pick[d]], plaus, key, mults[d], cp)[0] for d in range(ND)])
        bt = np.array([M.boot_G(core, plaus, key, mults[d], cp)[0] for d in range(ND)])
        out[key] = dict(G=g, matched_share=ms, sums=dict(zip(('zone0', 'zone1', 'ctrl0', 'ctrl1'), sums)), per_run=pct(pr), block_bootstrap=pct(bt), combined=pct(comb),
                        share_combined_ge_min=float(np.nanmean(comb >= G_MIN)) if np.isfinite(comb).any() else None, _comb=comb, _bt=bt)
    M_np = Matcher(G, G.strata_nopost)
    g_np, ms_np, sums_np = M_np.G_for(core, plaus, 'POP'); cp_np = M_np.pairs(M_np.valid & ~plaus, 'POP')
    bt_np = np.array([M_np.boot_G(core, plaus, 'POP', mults[d], cp_np)[0] for d in range(ND)])
    out['POP_nopost'] = dict(G=g_np, matched_share=ms_np, sums=dict(zip(('zone0', 'zone1', 'ctrl0', 'ctrl1'), sums_np)), block_bootstrap=pct(bt_np))
    out['POP_1990_2025'] = out.pop('POP9025')
    off = G.on_grid(R.official['h3'] & R.real, False) & inside if R.official else None     # lock A22: official map alone; its own cells never serve as its control
    if off is not None:
        for key in ('POP', 'BUILT_S'): out[key]['G_official'] = M.G_for(off, plaus | off, key)[0]
    gc, sc = M.census(core, plaus); prc = [M.census(z, plaus)[0] for z in per_run_masks]
    combc = np.array([M.census(per_run_masks[pick[d]], plaus, mults[d][vblk])[0] for d in range(ND)])
    out['census'] = dict(G=gc, sums=dict(zip(('zone1991', 'zone2011', 'ctrl1991', 'ctrl2011'), sc)), per_run=pct(prc), combined=pct(combc),
                         share_combined_ge_min=float(np.nanmean(combc >= G_MIN)) if np.isfinite(combc).any() else None,
                         villages_with_1991_and_2011=int((M.P91 > 0).sum()), villages_on_grid=int(M.nv), _comb=combc)
    if off is not None: out['census']['G_official'] = M.census(off, plaus | off)[0]
    # ---- spatial-permutation null
    mv = Mover(M.valid, a['water']); nulls = {'POP': [], 'BUILT_S': [], 'census': []}; fails = 0
    for k in range(K):
        moved = mv.move([core, plaus], rng)
        if moved is None: fails += 1; continue
        zc = np.zeros(core.shape, bool); zc.ravel()[moved[0]] = True; zp = np.zeros(core.shape, bool); zp.ravel()[moved[1]] = True; zp |= zc
        for key in ('POP', 'BUILT_S'): nulls[key].append(M.G_for(zc & inside, zp, key)[0])
        nulls['census'].append(M.census(zc & inside, zp)[0])
    for key, nl in nulls.items():
        nl = np.asarray(nl, float); g = out[key]['G']; ok = np.isfinite(nl)
        out[key]['perm'] = dict(n=int(ok.sum()), failed_placements=fails, p_one_sided=(float((1 + (nl[ok] >= g).sum()) / (1 + ok.sum())) if np.isfinite(g) and ok.any() else None),
                                null=pct(nl), _null=nl)
    for key in ('POP', 'census'):
        o = out[key]; o['holds_min_size'] = bool(o['share_combined_ge_min'] is not None and o['share_combined_ge_min'] >= 0.9)
        o['beats_null'] = bool(o['perm']['p_one_sided'] is not None and o['perm']['p_one_sided'] < 0.05)
    out['POP']['small_base'] = bool(out['POP']['sums']['zone0'] < 200)          # under 200 people in the zone in 1975: a ratio from almost nothing (rule of q3q4_first.py)
    out['C1_holds'] = bool(out['POP']['holds_min_size'] and out['POP']['beats_null'] and out['census']['holds_min_size'] and out['census']['beats_null'])
    out['C2_holds'] = bool(out['BUILT_S']['G'] == out['BUILT_S']['G'] and out['BUILT_S']['share_combined_ge_min'] is not None and out['BUILT_S']['share_combined_ge_min'] >= 0.9
                           and out['BUILT_S']['perm']['p_one_sided'] is not None and out['BUILT_S']['perm']['p_one_sided'] < 0.05)
    # ---- C-after (using all 9 GHSL epochs on disk including E1980 and E1985)
    yr = AFTER.get(dam.lower())
    if yr:
        b0, b1 = 1975, max(e for e in ALL_EPOCHS if e <= yr); a0, a1 = min(e for e in ALL_EPOCHS if e >= yr), 2025
        ca = dict(completed=yr, before=[b0, b1], after=[a0, a1], before_after_1985=[1985, 2025])
        def gp(e0, e1):
            p0 = G.load_epoch(e0); p1 = G.load_epoch(e1)
            M.vals['_p'] = (p0, p1); M.total['_p'] = M._sums(M.valid, '_p'); return M.G_for(core, plaus, '_p')
        gb, _, sb = gp(b0, b1); ga, _, sa = gp(a0, a1)
        ca.update(G_before=gb, G_after=ga, sums_before=dict(zip(('zone0', 'zone1', 'ctrl0', 'ctrl1'), sb)),
                  sums_after=dict(zip(('zone0', 'zone1', 'ctrl0', 'ctrl1'), sa)),
                  ratio_per_year=((ga ** (1 / (a1 - a0))) / (gb ** (1 / (b1 - b0))) if min(gb, ga) > 0 and b1 > b0 else None))
        if yr in (1985, 1986):
            g85_25, _, _ = gp(1985, 2025); ca['G_1985_2025'] = g85_25
        ca['holds'] = bool(ca['ratio_per_year'] is not None and ca['ratio_per_year'] > 1)
        res['C_after'] = ca
    res['C'] = out
    return res, out


def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if not str(k).startswith('_')}
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('dams', nargs='*'); ap.add_argument('--scen', nargs='+', default=['F', 'D'])
    ap.add_argument('--root', default=str(ENS)); ap.add_argument('--perm', type=int, default=999); ap.add_argument('--draws', type=int, default=1000); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); root = Path(a.root); rng = np.random.default_rng(a.seed); od = out_dir() if root == ENS else (root / '_insight'); od.mkdir(exist_ok=True)
    pairs = [(d, s) for d, s in available(root) if s in a.scen and (not a.dams or d in [x.lower().replace(' ', '_') for x in a.dams])]
    for scen in a.scen:
        per = {}
        for dam, s in pairs:
            if s != scen: continue
            print('%s %s ...' % (dam, scen), flush=True)
            res, out = analyse(dam, scen, root, a.perm, a.draws, rng); jdump(od / ('change_%s_%s.json' % (dam, scen)), strip(res))
            if out is None: print('  skipped:', res.get('skipped')); continue
            per[dam] = out; p = out['POP']; c = out['census']; b = out['BUILT_S']
            print('  districts %s | zone %.1f km2 (matched %.0f %%) | C1 GHSL G %.2f [runs %.2f-%.2f; combined >=1.1: %.0f %%; perm p %s] | census G %.2f [>=1.1: %s; p %s] | C2 built G %.2f (p %s) | C1 holds %s'
                  % (', '.join(res['districts'].values()), res['grid']['zone_km2'], 100 * p['matched_share'], p['G'], p['per_run'].get('p10', np.nan), p['per_run'].get('p90', np.nan),
                     100 * (p['share_combined_ge_min'] or 0), p['perm']['p_one_sided'], c['G'], c['share_combined_ge_min'], c['perm']['p_one_sided'], b['G'], b['perm']['p_one_sided'], out['C1_holds']), flush=True)
            if 'C_after' in res: print('  C-after:', strip(res['C_after']))
            print('  balance:', {k: (round(v['zone_matched'], 2), round(v['control_weighted'], 2), round(v['control_unweighted'], 2)) for k, v in res['balance'].items()})
        if not per: continue
        dams = sorted(per); pool = dict(dams=dams)
        for key, sum_keys in (('POP', ('zone0', 'zone1', 'ctrl0', 'ctrl1')),
                              ('BUILT_S', ('zone0', 'zone1', 'ctrl0', 'ctrl1')),
                              ('POP_nopost', ('zone0', 'zone1', 'ctrl0', 'ctrl1')),
                              ('POP_1990_2025', ('zone0', 'zone1', 'ctrl0', 'ctrl1')),
                              ('census', ('zone1991', 'zone2011', 'ctrl1991', 'ctrl2011'))):
            S = np.array([[per[d][key]['sums'][k] for k in sum_keys] for d in dams], float)
            gw = (S[:, 1].sum() / S[:, 0].sum()) / (S[:, 3].sum() / S[:, 2].sum()); gs = np.array([per[d][key]['G'] for d in dams], float)
            k = int((gs > 1).sum()); n = int(np.isfinite(gs).sum())
            big = np.array([not per[d]['POP'].get('small_base', False) for d in dams])
            pool[key] = dict(G_popweighted=gw, G_damequal_geomean=float(np.exp(np.nanmean(np.log(gs)))),
                             G_damequal_geomean_without_small_base=(float(np.exp(np.nanmean(np.log(gs[big])))) if big.any() else None),
                             dams_small_base=[d for d, b_ in zip(dams, big) if not b_], dams_G_above_1=k, dams=n,
                             sign_test_p=(float(binomtest(k, n, 0.5, alternative='greater').pvalue) if n else None))
        pool['C1_holds_at'] = '%d of %d' % (sum(per[d]['C1_holds'] for d in dams), len(dams))
        pool['note'] = 'pooled combined-draw and permutation tests across dams are taken from the per-dam draws (same draw index across dams)'
        comb = np.array([per[d]['POP']['_comb'] for d in dams]); pool['POP']['combined_damequal_geomean'] = pct(np.exp(np.nanmean(np.log(comb), 0)))
        bt = np.array([per[d]['POP']['_bt'] for d in dams]); pool['POP']['block_bootstrap_damequal_geomean'] = pct(np.exp(np.nanmean(np.log(bt), 0)))
        jdump(od / ('change_pooled_%s.json' % scen), pool); print('POOLED %s:' % scen, {k: v for k, v in pool.items() if k != 'note'}, flush=True)
    print('wrote', od)


if __name__ == '__main__':
    main()
