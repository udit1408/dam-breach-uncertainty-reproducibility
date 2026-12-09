"""E, E-test and W of the paper (docs/EXPERIMENT_DESIGN.md sections 11-14; docs/ENSEMBLE_DESIGN.md sections 4-5): per dam and scenario,
from the v2 ensemble runs.
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs in ~/DamAstra_analysis_venv with PYTHONPATH=../src.

Definitions (section 12), all per scenario, never mixed:
- P(H3+) per model cell = share of the ensemble members (status ok, run id >= 0) in which the cell is CWC class H3 or above.
- core zone: P >= 0.5; plausible zone: P >= 0.1; official H3+: our run of the accepted plan (reference run -1).
- E (estimate): missed people = people in the plausible zone outside the official H3+, for GHSL 2025 and WorldPop 2025. Spread: per replicate
  (the plausible zone of each replicate alone; between-replicate standard error), per run (people in that run's H3+ outside the official H3+),
  and a 5 km spatial block bootstrap of the plausible-zone estimate (section 14.1).
- E-test (secondary test, holds if ratio > 1): per run, people per km2 in the missed area (the run's H3+ outside the official H3+) against
  people per km2 in an equal-area plain widening of the official zone by HAND: the cells outside the official H3+ with the lowest height above
  the nearest drainage, added in order until their area equals the missed area. HAND from the plan terrain (insight_common.hand: priority-flood
  conditioning, D8 to the lowest neighbour, drainage at >= 5 km2 contributing area) at the mesh's median cell size. Reported per run and for the
  plausible zone.
- W (estimate): share of people in H3+ reached within 30 and 60 min of breach start (arrival = first depth > 0.05 m; 'arr' hours from run start
  minus 't_breach_h'), excluding cells wet at breach start and, in F, cells wet in the base-flow run -100. The denominator is all people in H3+;
  the share wet before the breach is reported beside it. Distribution over runs, per population source.
- Pooled table: 10,000 draws, one run per dam (uniform among its members) per draw; totals of E (plausible zone, with the 5 km block bootstrap summed over dams) and of the per-run missed people (one breach per dam), and W and the E-test ratio both
  population-weighted (ratio of sums) and with each dam weighted equally (mean of per-dam values). Median and 10th-90th percentile.
Outputs: <ensemble>/_insight/zones_<dam>_<F|D>.json and zones_pooled_<F|D>.json / .csv.
Usage: insight_zones.py [DAM ...] [--scen F D] [--root DIR] [--draws 10000] [--boot 1000] [--seed 0]"""
import argparse, csv
from pathlib import Path
import numpy as np
from insight_common import (Runs, cell_weights, cell_blocks, block_draws, mesh_hand, mesh_water, pct, out_dir, available, jdump, CORE, PLAUS, ENS)

SOURCES = ('ghsl2025', 'worldpop2025')


def breach_origin_xy(dam, root):
    """Fixed fair-weather breach-axis origin in model CRS (matches fig3_missed_exposure.py)."""
    if dam == 'chimanabai':
        from case import Case
        c = Case('chimanabai', scenario='S_EG_03__S05-DF-PIP')
        return float(c.c0[0]), float(c.c0[1])
    fd = Path(root) / ('%s_F' % dam)
    m = np.load(fd / 'mesh.npz'); r1 = np.load(fd / 'run_-1.npz')
    arr = r1['arr'].astype(float) - float(r1['t_breach_h'])
    ok = np.isfinite(arr) & (arr >= 0) & (m['area'] >= 1.0)
    k0 = np.flatnonzero(ok)[np.argmin(arr[ok])] if ok.any() else 0
    return float(m['xc'][k0]), float(m['yc'][k0])


def analyse(dam, scen, root, B, rng):
    R = Runs(dam, scen, root); info = R.summary()
    if R.R == 0 or R.official is None:
        return dict(dam=dam, scenario=scen, runs=info, skipped='no ensemble members with status ok' if R.R == 0 else 'official run -1 missing or not ok'), None
    W = cell_weights(R); area = np.where(R.real, R.mesh['area'], 0.0) / 1e4          # ha
    from scipy.spatial import cKDTree
    P = R.freq('h3'); P30 = R.freq('r30'); P60 = R.freq('r60')
    core = (P >= CORE) & R.real; plaus = (P >= PLAUS) & R.real; off = R.official['h3'] & R.real
    p05 = (P >= 0.05) & R.real; p25 = (P >= 0.25) & R.real
    bx0, by0 = breach_origin_xy(dam, root)
    dist_dam_km = np.hypot(R.mesh['xc'] - bx0, R.mesh['yc'] - by0) / 1000.0
    res = dict(dam=dam, scenario=scen, runs=info, definitions=dict(core=CORE, plausible=PLAUS, official='run -1', wet='0.05 m (class)', arrival='arr - t_breach_h, hours'),
               area_ha=dict(official_h3=float(area[off].sum()), core=float(area[core].sum()), plausible=float(area[plaus].sum()),
                            plausible_outside_official=float(area[plaus & ~off].sum()), official_outside_plausible=float(area[off & ~plaus].sum()),
                            core_over_official=float(area[core].sum() / max(area[off].sum(), 1e-9)),
                            per_run_h3=pct([area[R.mask('h3', j)].sum() for j in range(R.R)])))
    hnd = mesh_hand(R); water = mesh_water(R)
    dist_off = cKDTree(np.column_stack([R.mesh['xc'][off], R.mesh['yc'][off]])).query(np.column_stack([R.mesh['xc'], R.mesh['yc']]))[0]
    mA_plaus = float((area * 1e4)[plaus & ~off].sum())
    adj_cand = R.real & ~off & ~water & np.isfinite(hnd) & (dist_off <= 5000.0)
    if float((area * 1e4)[adj_cand].sum()) < mA_plaus:
        adj_cand = R.real & ~off & ~water & np.isfinite(hnd)
    cand = np.flatnonzero(adj_cand); order = cand[np.argsort(hnd[cand], kind='stable')]
    cumA = np.cumsum(area[order] * 1e4); blk = cell_blocks(R); nb = blk.max() + 1; mult = block_draws(nb, B, rng)
    per_run = {s: {} for s in SOURCES}; E = {}; Wt = {}; Et = {}
    reps = sorted(set(R.reps.tolist()))
    for s in SOURCES:
        w = W[s]; cumW = np.cumsum(w[order])

        def widen(A):
            if A <= 0 or not len(cumA): return np.nan, np.nan
            k = min(int(np.searchsorted(cumA, A)), len(cumA) - 1); return cumW[k], cumA[k]
        e_pl = float(w[plaus & ~off].sum()); e_core = float(w[core & ~off].sum())
        e_p05 = float(w[p05 & ~off].sum()); e_p25 = float(w[p25 & ~off].sum())
        e_pl_le25 = float(w[plaus & ~off & (dist_dam_km <= 25.0)].sum())
        e_pl_le12 = float(w[plaus & ~off & (dist_dam_km <= 12.0)].sum())
        e_pl_r60 = float(w[plaus & ~off & (P60 >= PLAUS)].sum())
        e_pl_r30 = float(w[plaus & ~off & (P30 >= PLAUS)].sum())
        e_rep = {int(r): float(w[(R.freq('h3', [r]) >= PLAUS) & R.real & ~off].sum()) for r in reps}
        boot = mult @ np.bincount(blk, weights=w * (plaus & ~off), minlength=nb)
        rr = np.array(list(e_rep.values()))
        E[s] = dict(missed_people_plausible=e_pl, missed_people_core=e_core, missed_people_p05=e_p05, missed_people_p25=e_p25,
                    missed_plaus_le25km=e_pl_le25, missed_plaus_le12km=e_pl_le12,
                    missed_plaus_le25km_share=(e_pl_le25 / e_pl if e_pl > 0 else np.nan),
                    missed_plaus_le12km_share=(e_pl_le12 / e_pl if e_pl > 0 else np.nan),
                    missed_plaus_r60=e_pl_r60, missed_plaus_r30=e_pl_r30,
                    missed_plaus_r60_share=(e_pl_r60 / e_pl if e_pl > 0 else np.nan),
                    missed_plaus_r30_share=(e_pl_r30 / e_pl if e_pl > 0 else np.nan),
                    people_official_h3=float(w[off].sum()), people_plausible=float(w[plaus].sum()),
                    people_core=float(w[core].sum()), per_replicate=e_rep, se_between_replicates=(float(np.std(rr, ddof=1) / np.sqrt(len(rr))) if len(rr) > 1 else None),
                    block_bootstrap=pct(boot))
        # E-test, plausible zone and per run
        mA = area[plaus & ~off].sum() * 1e4; pw, aw = widen(mA); d_m = w[plaus & ~off].sum() / max(mA / 1e6, 1e-12)
        d_w = pw / (aw / 1e6) if aw == aw and aw > 0 else np.nan
        Et[s] = dict(plausible=dict(missed_km2=mA / 1e6, missed_people=e_pl, widened_km2=(aw / 1e6 if aw == aw else np.nan),
                                    widened_people=(float(pw) if pw == pw else np.nan), density_missed=d_m, density_widened=d_w,
                                    density_diff_per_km2=(d_m - d_w if d_w == d_w else np.nan),
                                    ratio=(d_m / d_w if d_w and d_w > 0 else np.nan)))
        cols = dict(missed_people=[], missed_m2=[], widened_people=[], widened_m2=[], pop_h3=[], pop_h3_unwet=[],
                    pop_r30=[], pop_r60=[], pop_pre_h3=[], missed_r30=[], missed_r60=[], missed_le25=[], missed_le25_share=[],
                    ratio=[], share30=[], share60=[], share30_unwet=[], share60_unwet=[])
        for j in range(R.R):
            h3 = R.mask('h3', j) & R.real; pre = R.mask('pre', j) & R.real; r30_m = R.mask('r30', j) & R.real; r60_m = R.mask('r60', j) & R.real
            M = h3 & ~off; A = float((area * 1e4)[M].sum()); wp_, wa_ = widen(A)
            mp = float(w[M].sum()); ph = float(w[h3].sum()); ph_u = float(w[h3 & ~pre].sum())
            r30 = float(w[r30_m].sum()); r60 = float(w[r60_m].sum())
            mr30 = float(w[M & r30_m].sum()); mr60 = float(w[M & r60_m].sum())
            mle25 = float(w[M & (dist_dam_km <= 25.0)].sum())
            cols['missed_people'].append(mp); cols['missed_m2'].append(A); cols['widened_people'].append(wp_); cols['widened_m2'].append(wa_)
            cols['pop_h3'].append(ph); cols['pop_h3_unwet'].append(ph_u); cols['pop_r30'].append(r30); cols['pop_r60'].append(r60); cols['pop_pre_h3'].append(float(w[h3 & pre].sum()))
            cols['missed_r30'].append(mr30); cols['missed_r60'].append(mr60); cols['missed_le25'].append(mle25); cols['missed_le25_share'].append(mle25 / mp if mp > 0 else np.nan)
            dm = mp / (A / 1e6) if A > 0 else np.nan; dw = wp_ / (wa_ / 1e6) if (wa_ == wa_ and wa_ > 0) else np.nan
            cols['ratio'].append(dm / dw if (dw == dw and dw > 0) else np.nan)
            cols['share30'].append(r30 / ph if ph > 0 else np.nan); cols['share60'].append(r60 / ph if ph > 0 else np.nan)
            cols['share30_unwet'].append(r30 / ph_u if ph_u > 0 else np.nan); cols['share60_unwet'].append(r60 / ph_u if ph_u > 0 else np.nan)
        per_run[s] = {k: np.asarray(v, float) for k, v in cols.items()}
        per_run[s]['plaus_missed'] = e_pl; per_run[s]['plaus_boot'] = np.asarray(boot, float)     # section 12 E, for the pooled total
        per_run[s]['plaus_p05'] = e_p05; per_run[s]['plaus_p25'] = e_p25
        per_run[s]['plaus_le25'] = e_pl_le25; per_run[s]['plaus_le12'] = e_pl_le12
        per_run[s]['plaus_r60'] = e_pl_r60; per_run[s]['plaus_r30'] = e_pl_r30
        per_run[s]['plaus_m2'] = float(mA); per_run[s]['plaus_wid_ppl'] = float(pw) if pw == pw else 0.0; per_run[s]['plaus_wid_m2'] = float(aw) if aw == aw else 0.0
        c = per_run[s]
        E[s]['per_run_missed_people'] = pct(c['missed_people'])
        E[s]['per_run_missed_le25_share'] = pct(c['missed_le25_share'])
        E[s]['per_run_missed_r60'] = pct(c['missed_r60']); E[s]['per_run_missed_r30'] = pct(c['missed_r30'])
        Et[s]['per_run'] = dict(ratio=pct(c['ratio']), share_runs_ratio_above_1=float(np.nanmean(c['ratio'] > 1)) if np.isfinite(c['ratio']).any() else None,
                               runs_without_missed_area=int((c['missed_m2'] <= 0).sum()))
        Wt[s] = dict(share_30=pct(c['share30']), share_60=pct(c['share60']),
                     share_30_unwet=pct(c['share30_unwet']), share_60_unwet=pct(c['share60_unwet']),
                     people_h3=pct(c['pop_h3']), people_h3_unwet=pct(c['pop_h3_unwet']),
                     people_reached_30=pct(c['pop_r30']), people_reached_60=pct(c['pop_r60']),
                     share_wet_before_breach=pct(c['pop_pre_h3'] / np.where(c['pop_h3'] > 0, c['pop_h3'], np.nan)))
    sm = {}                                                                              # lock A22: the same statistics on the official map (run -1) alone
    for s in SOURCES:
        w = W[s]; ph = float(w[off].sum()); v = per_run[s]['pop_h3']
        sm[s] = dict(people_h3=ph, share_30=(float(w[R.official['r30'] & R.real].sum()) / ph if ph > 0 else None), share_60=(float(w[R.official['r60'] & R.real].sum()) / ph if ph > 0 else None),
                     people_h3_percentile_in_ensemble=float(100 * (np.mean(v < ph) + 0.5 * np.mean(v == ph))))
    res.update(single_map=sm, E=E, E_test=Et, W=Wt, hand=dict(source='plan terrain, insight_common.mesh_hand', cells_with_hand=int(np.isfinite(hnd[R.real]).sum())),
               run_ids=R.ids, replicates_of_runs=R.reps.tolist())
    return res, per_run


def pooled(per, draws, rng):
    """per: {dam: per_run dict per source}. One run per dam per draw."""
    dams = sorted(per); out = {}
    if not dams: return out
    nrun = {d: len(per[d][SOURCES[0]]['missed_people']) for d in dams}; pick = {d: rng.integers(0, nrun[d], draws) for d in dams}
    for s in SOURCES:
        g = lambda k: np.stack([per[d][s][k][pick[d]] for d in dams])             # (dams, draws)
        mp, mA, wp, wA, ph, phu, pre_p, r30, r60, mr30, mr60, ml25, ml25s, rat, s30, s60, s30u, s60u = (
            g(k) for k in ('missed_people', 'missed_m2', 'widened_people', 'widened_m2', 'pop_h3', 'pop_h3_unwet', 'pop_pre_h3',
                           'pop_r30', 'pop_r60', 'missed_r30', 'missed_r60', 'missed_le25', 'missed_le25_share',
                           'ratio', 'share30', 'share60', 'share30_unwet', 'share60_unwet')
        )
        with np.errstate(invalid='ignore', divide='ignore'):
            mA = np.where(np.isfinite(wA), mA, 0.0); mp = np.where(np.isfinite(wA), mp, 0.0)     # runs without a missed area add nothing to either side
            dens_m = np.nansum(mp, 0) / (np.nansum(mA, 0) / 1e6); dens_w = np.nansum(np.where(np.isfinite(wp), wp, 0), 0) / (np.nansum(np.where(np.isfinite(wA), wA, 0), 0) / 1e6)
            pm_ppl = sum(per[d][s]['plaus_missed'] for d in dams); pm_m2 = sum(per[d][s]['plaus_m2'] for d in dams)
            pw_ppl = sum(per[d][s]['plaus_wid_ppl'] for d in dams); pw_m2 = sum(per[d][s]['plaus_wid_m2'] for d in dams)
            dm_pl = pm_ppl / (pm_m2 / 1e6) if pm_m2 > 0 else np.nan; dw_pl = pw_ppl / (pw_m2 / 1e6) if pw_m2 > 0 else np.nan
            pl_le25 = float(sum(per[d][s]['plaus_le25'] for d in dams)); pl_le12 = float(sum(per[d][s]['plaus_le12'] for d in dams))
            pl_r60 = float(sum(per[d][s]['plaus_r60'] for d in dams)); pl_r30 = float(sum(per[d][s]['plaus_r30'] for d in dams))
            out[s] = dict(E_plausible_total=float(pm_ppl), E_plausible_boot=pct(sum(per[d][s]['plaus_boot'] for d in dams)),
                          E_plausible_p05_total=float(sum(per[d][s]['plaus_p05'] for d in dams)),
                          E_plausible_p25_total=float(sum(per[d][s]['plaus_p25'] for d in dams)),
                          E_plausible_le25km_total=pl_le25, E_plausible_le25km_share=(pl_le25 / pm_ppl if pm_ppl > 0 else np.nan),
                          E_plausible_le12km_total=pl_le12, E_plausible_le12km_share=(pl_le12 / pm_ppl if pm_ppl > 0 else np.nan),
                          E_plausible_r60_total=pl_r60, E_plausible_r60_share=(pl_r60 / pm_ppl if pm_ppl > 0 else np.nan),
                          E_plausible_r30_total=pl_r30, E_plausible_r30_share=(pl_r30 / pm_ppl if pm_ppl > 0 else np.nan),
                          E_total_missed_people=pct(mp.sum(0)), people_h3_total=pct(ph.sum(0)), people_h3_unwet_total=pct(phu.sum(0)),
                          E_missed_r60_popweighted=pct(mr60.sum(0) / np.where(mp.sum(0) > 0, mp.sum(0), np.nan)),
                          E_missed_r30_popweighted=pct(mr30.sum(0) / np.where(mp.sum(0) > 0, mp.sum(0), np.nan)),
                          E_missed_r60_people_total=pct(mr60.sum(0)), E_missed_r30_people_total=pct(mr30.sum(0)),
                          E_missed_le25_popweighted=pct(ml25.sum(0) / np.where(mp.sum(0) > 0, mp.sum(0), np.nan)),
                          E_missed_le25_damequal=pct(np.nanmedian(ml25s, 0)),
                          W_pre_wet_share_popweighted=pct(pre_p.sum(0) / ph.sum(0)),
                          W_share30_popweighted=pct(r30.sum(0) / ph.sum(0)), W_share60_popweighted=pct(r60.sum(0) / ph.sum(0)),
                          W_share30_unwet_popweighted=pct(r30.sum(0) / phu.sum(0)), W_share60_unwet_popweighted=pct(r60.sum(0) / phu.sum(0)),
                          W_share30_damequal=pct(np.nanmean(s30, 0)), W_share60_damequal=pct(np.nanmean(s60, 0)),
                          W_share60_unwet_damequal=pct(np.nanmean(s60u, 0)),
                          Etest_ratio_plausible_pooled=(float(dm_pl / dw_pl) if (dw_pl == dw_pl and dw_pl > 0) else np.nan),
                          Etest_diff_plausible_pooled=(float(dm_pl - dw_pl) if (dw_pl == dw_pl) else np.nan),
                          Etest_ratio_popweighted=pct(dens_m / dens_w), Etest_diff_popweighted=pct(dens_m - dens_w),
                          Etest_ratio_damequal=pct(np.nanmean(rat, 0)),
                          Etest_share_draws_above_1_popweighted=float(np.nanmean((dens_m / dens_w) > 1)))
    out['dams'] = dams; out['draws'] = draws; return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('dams', nargs='*'); ap.add_argument('--scen', nargs='+', default=['F', 'D'])
    ap.add_argument('--root', default=str(ENS)); ap.add_argument('--draws', type=int, default=10000); ap.add_argument('--boot', type=int, default=1000); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); root = Path(a.root); rng = np.random.default_rng(a.seed)
    pairs = [(d, s) for d, s in available(root) if s in a.scen and (not a.dams or d in [x.lower().replace(' ', '_') for x in a.dams])]
    od = out_dir() if root == ENS else (root / '_insight'); od.mkdir(exist_ok=True)
    for scen in a.scen:
        per = {}; rows = []
        for dam, s in pairs:
            if s != scen: continue
            res, pr = analyse(dam, scen, root, a.boot, rng); jdump(od / ('zones_%s_%s.json' % (dam, scen)), res)
            if pr is None: print('%s %s: skipped (%s)' % (dam, scen, res['skipped'])); continue
            per[dam] = pr; g = res['E']['ghsl2025']; wq = res['W']['ghsl2025']; et = res['E_test']['ghsl2025']; ar = res['area_ha']
            print('%s %s: %d members (reps %s) | area ha: official %.0f, core %.0f (x%.2f), plausible %.0f | E missed people GHSL %.0f [boot %.0f-%.0f; per run %.0f (%.0f-%.0f)], WorldPop %.0f'
                  ' | E-test ratio %.2f (runs >1: %s) | W share 30/60 min %.2f / %.2f' % (
                      dam, scen, res['runs']['members_ok'], res['runs']['replicates'], ar['official_h3'], ar['core'], ar['core_over_official'], ar['plausible'],
                      g['missed_people_plausible'], g['block_bootstrap'].get('p10', np.nan), g['block_bootstrap'].get('p90', np.nan), g['per_run_missed_people'].get('median', np.nan),
                      g['per_run_missed_people'].get('p10', np.nan), g['per_run_missed_people'].get('p90', np.nan), res['E']['worldpop2025']['missed_people_plausible'],
                      et['plausible']['ratio'], et['per_run']['share_runs_ratio_above_1'], wq['share_30'].get('median', np.nan), wq['share_60'].get('median', np.nan)), flush=True)
            for src in ('ghsl2025', 'worldpop2025'):
                e = res['E'][src]; w_ = res['W'][src]; t_ = res['E_test'][src]
                rows.append(dict(dam=dam, scenario=scen, source=src, members=res['runs']['members_ok'], official_h3_ha=ar['official_h3'], core_ha=ar['core'], plausible_ha=ar['plausible'],
                                 E_missed=e['missed_people_plausible'], E_boot_p10=e['block_bootstrap'].get('p10'), E_boot_p90=e['block_bootstrap'].get('p90'),
                                 E_run_median=e['per_run_missed_people'].get('median'), E_run_p10=e['per_run_missed_people'].get('p10'), E_run_p90=e['per_run_missed_people'].get('p90'),
                                 Etest_ratio_plausible=t_['plausible']['ratio'], Etest_ratio_run_median=t_['per_run']['ratio'].get('median'),
                                 W30_median=w_['share_30'].get('median'), W60_median=w_['share_60'].get('median'), W60_p10=w_['share_60'].get('p10'), W60_p90=w_['share_60'].get('p90')))
        if not per: continue
        P = pooled(per, a.draws, rng); jdump(od / ('zones_pooled_%s.json' % scen), P)
        with open(od / ('zones_pooled_%s.csv' % scen), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        for src in SOURCES:
            p = P[src]
            print('POOLED %s %s (%d dams, %d draws): E (plausible zone, section 12) %.0f [boot %.0f-%.0f] | per-breach total %.0f [%.0f-%.0f] | W60 pop-weighted %.2f [%.2f-%.2f], dam-equal %.2f | E-test ratio pop-weighted %.2f [%.2f-%.2f], dam-equal %.2f' % (
                scen, src, len(P['dams']), a.draws, p['E_plausible_total'], p['E_plausible_boot']['p10'], p['E_plausible_boot']['p90'], p['E_total_missed_people']['median'], p['E_total_missed_people']['p10'], p['E_total_missed_people']['p90'],
                p['W_share60_popweighted'].get('median', np.nan), p['W_share60_popweighted'].get('p10', np.nan), p['W_share60_popweighted'].get('p90', np.nan),
                p['W_share60_damequal'].get('median', np.nan), p['Etest_ratio_popweighted'].get('median', np.nan), p['Etest_ratio_popweighted'].get('p10', np.nan),
                p['Etest_ratio_popweighted'].get('p90', np.nan), p['Etest_ratio_damequal'].get('median', np.nan)), flush=True)
    print('wrote', od)


if __name__ == '__main__':
    main()
