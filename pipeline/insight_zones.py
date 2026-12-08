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
- Pooled table: 10,000 draws, one run per dam (uniform among its members) per draw; totals of E, and W and the E-test ratio both
  population-weighted (ratio of sums) and with each dam weighted equally (mean of per-dam values). Median and 10th-90th percentile.
Outputs: <ensemble>/_insight/zones_<dam>_<F|D>.json and zones_pooled_<F|D>.json / .csv.
Usage: insight_zones.py [DAM ...] [--scen F D] [--root DIR] [--draws 10000] [--boot 1000] [--seed 0]"""
import argparse, csv
from pathlib import Path
import numpy as np
from insight_common import (Runs, cell_weights, cell_blocks, block_draws, mesh_hand, pct, out_dir, available, jdump, CORE, PLAUS, ENS)

SOURCES = ('ghsl2025', 'worldpop2025')


def analyse(dam, scen, root, B, rng):
    R = Runs(dam, scen, root); info = R.summary()
    if R.R == 0 or R.official is None:
        return dict(dam=dam, scenario=scen, runs=info, skipped='no ensemble members with status ok' if R.R == 0 else 'official run -1 missing or not ok'), None
    W = cell_weights(R); area = np.where(R.real, R.mesh['area'], 0.0) / 1e4          # ha
    P = R.freq('h3'); core = (P >= CORE) & R.real; plaus = (P >= PLAUS) & R.real; off = R.official['h3'] & R.real
    res = dict(dam=dam, scenario=scen, runs=info, definitions=dict(core=CORE, plausible=PLAUS, official='run -1', wet='0.05 m (class)', arrival='arr - t_breach_h, hours'),
               area_ha=dict(official_h3=float(area[off].sum()), core=float(area[core].sum()), plausible=float(area[plaus].sum()),
                            plausible_outside_official=float(area[plaus & ~off].sum()), official_outside_plausible=float(area[off & ~plaus].sum()),
                            core_over_official=float(area[core].sum() / max(area[off].sum(), 1e-9)),
                            per_run_h3=pct([area[R.mask('h3', j)].sum() for j in range(R.R)])))
    hnd = mesh_hand(R); cand = np.flatnonzero(R.real & ~off & np.isfinite(hnd)); order = cand[np.argsort(hnd[cand], kind='stable')]
    cumA = np.cumsum(area[order] * 1e4); blk = cell_blocks(R); nb = blk.max() + 1; mult = block_draws(nb, B, rng)
    per_run = {s: {} for s in SOURCES}; E = {}; Wt = {}; Et = {}
    reps = sorted(set(R.reps.tolist()))
    for s in SOURCES:
        w = W[s]; cumW = np.cumsum(w[order])

        def widen(A):
            if A <= 0 or not len(cumA): return np.nan, np.nan
            k = min(int(np.searchsorted(cumA, A)), len(cumA) - 1); return cumW[k], cumA[k]
        e_pl = float(w[plaus & ~off].sum()); e_core = float(w[core & ~off].sum())
        e_rep = {int(r): float(w[(R.freq('h3', [r]) >= PLAUS) & R.real & ~off].sum()) for r in reps}
        boot = mult @ np.bincount(blk, weights=w * (plaus & ~off), minlength=nb)
        rr = np.array(list(e_rep.values()))
        E[s] = dict(missed_people_plausible=e_pl, missed_people_core=e_core, people_official_h3=float(w[off].sum()), people_plausible=float(w[plaus].sum()),
                    people_core=float(w[core].sum()), per_replicate=e_rep, se_between_replicates=(float(np.std(rr, ddof=1) / np.sqrt(len(rr))) if len(rr) > 1 else None),
                    block_bootstrap=pct(boot))
        # E-test, plausible zone and per run
        mA = area[plaus & ~off].sum() * 1e4; pw, aw = widen(mA); d_m = w[plaus & ~off].sum() / max(mA / 1e6, 1e-12)
        d_w = pw / (aw / 1e6) if aw == aw and aw > 0 else np.nan
        Et[s] = dict(plausible=dict(missed_km2=mA / 1e6, density_missed=d_m, density_widened=d_w, ratio=(d_m / d_w if d_w and d_w > 0 else np.nan)))
        cols = dict(missed_people=[], missed_m2=[], widened_people=[], widened_m2=[], pop_h3=[], pop_r30=[], pop_r60=[], pop_pre_h3=[], ratio=[], share30=[], share60=[])
        for j in range(R.R):
            h3 = R.mask('h3', j) & R.real; M = h3 & ~off; A = float((area * 1e4)[M].sum()); wp_, wa_ = widen(A)
            mp = float(w[M].sum()); ph = float(w[h3].sum()); r30 = float(w[R.mask('r30', j)].sum()); r60 = float(w[R.mask('r60', j)].sum())
            cols['missed_people'].append(mp); cols['missed_m2'].append(A); cols['widened_people'].append(wp_); cols['widened_m2'].append(wa_)
            cols['pop_h3'].append(ph); cols['pop_r30'].append(r30); cols['pop_r60'].append(r60); cols['pop_pre_h3'].append(float(w[h3 & R.mask('pre', j)].sum()))
            dm = mp / (A / 1e6) if A > 0 else np.nan; dw = wp_ / (wa_ / 1e6) if (wa_ == wa_ and wa_ > 0) else np.nan
            cols['ratio'].append(dm / dw if (dw == dw and dw > 0) else np.nan)
            cols['share30'].append(r30 / ph if ph > 0 else np.nan); cols['share60'].append(r60 / ph if ph > 0 else np.nan)
        per_run[s] = {k: np.asarray(v, float) for k, v in cols.items()}
        c = per_run[s]
        E[s]['per_run_missed_people'] = pct(c['missed_people'])
        Et[s]['per_run'] = dict(ratio=pct(c['ratio']), share_runs_ratio_above_1=float(np.nanmean(c['ratio'] > 1)) if np.isfinite(c['ratio']).any() else None,
                               runs_without_missed_area=int((c['missed_m2'] <= 0).sum()))
        Wt[s] = dict(share_30=pct(c['share30']), share_60=pct(c['share60']), people_h3=pct(c['pop_h3']), people_reached_30=pct(c['pop_r30']),
                     people_reached_60=pct(c['pop_r60']), share_wet_before_breach=pct(c['pop_pre_h3'] / np.where(c['pop_h3'] > 0, c['pop_h3'], np.nan)))
    res.update(E=E, E_test=Et, W=Wt, hand=dict(source='plan terrain, insight_common.mesh_hand', cells_with_hand=int(np.isfinite(hnd[R.real]).sum())),
               run_ids=R.ids, replicates_of_runs=R.reps.tolist())
    return res, per_run


def pooled(per, draws, rng):
    """per: {dam: per_run dict per source}. One run per dam per draw."""
    dams = sorted(per); out = {}
    if not dams: return out
    nrun = {d: len(per[d][SOURCES[0]]['missed_people']) for d in dams}; pick = {d: rng.integers(0, nrun[d], draws) for d in dams}
    for s in SOURCES:
        g = lambda k: np.stack([per[d][s][k][pick[d]] for d in dams])             # (dams, draws)
        mp, mA, wp, wA, ph, r30, r60, rat, s30, s60 = (g(k) for k in ('missed_people', 'missed_m2', 'widened_people', 'widened_m2', 'pop_h3', 'pop_r30', 'pop_r60', 'ratio', 'share30', 'share60'))
        with np.errstate(invalid='ignore', divide='ignore'):
            mA = np.where(np.isfinite(wA), mA, 0.0); mp = np.where(np.isfinite(wA), mp, 0.0)     # runs without a missed area add nothing to either side
            dens_m = np.nansum(mp, 0) / (np.nansum(mA, 0) / 1e6); dens_w = np.nansum(np.where(np.isfinite(wp), wp, 0), 0) / (np.nansum(np.where(np.isfinite(wA), wA, 0), 0) / 1e6)
            out[s] = dict(E_total_missed_people=pct(mp.sum(0)), people_h3_total=pct(ph.sum(0)),
                          W_share30_popweighted=pct(r30.sum(0) / ph.sum(0)), W_share60_popweighted=pct(r60.sum(0) / ph.sum(0)),
                          W_share30_damequal=pct(np.nanmean(s30, 0)), W_share60_damequal=pct(np.nanmean(s60, 0)),
                          Etest_ratio_popweighted=pct(dens_m / dens_w), Etest_ratio_damequal=pct(np.nanmean(rat, 0)),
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
            print('POOLED %s %s (%d dams, %d draws): E total %.0f [%.0f-%.0f] | W60 pop-weighted %.2f [%.2f-%.2f], dam-equal %.2f | E-test ratio pop-weighted %.2f [%.2f-%.2f], dam-equal %.2f' % (
                scen, src, len(P['dams']), a.draws, p['E_total_missed_people']['median'], p['E_total_missed_people']['p10'], p['E_total_missed_people']['p90'],
                p['W_share60_popweighted'].get('median', np.nan), p['W_share60_popweighted'].get('p10', np.nan), p['W_share60_popweighted'].get('p90', np.nan),
                p['W_share60_damequal'].get('median', np.nan), p['Etest_ratio_popweighted'].get('median', np.nan), p['Etest_ratio_popweighted'].get('p10', np.nan),
                p['Etest_ratio_popweighted'].get('p90', np.nan), p['Etest_ratio_damequal'].get('median', np.nan)), flush=True)
    print('wrote', od)


if __name__ == '__main__':
    main()
