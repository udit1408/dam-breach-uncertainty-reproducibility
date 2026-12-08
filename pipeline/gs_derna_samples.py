"""Derna reconstruction samples (docs/EXPERIMENT_DESIGN.md sections 5, 7 and 7a; lock L5, amendment A5): per-sample cascade case files, written, not run.
SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar. Runs in ~/DamAstra_analysis_venv with PYTHONPATH=<repo>/src.

Strata: the three inflow estimates of gs_derna_pack.INFLOWS (0 armon, 1 midway, 2 nemnem). Per stratum:
- the reservoir level at 02:40 (8.17 h after 18:30): before the breach it depends on neither the downstream roughness nor the breach, so it is routed once,
  reservoir alone (storage curve, crest profile with the spillway and the dam crest, as the run's CrestWeir) from the imported Abu Mansour case. If it
  is below the top of dam the stratum is flagged as inconsistent with the observed overtopping; it is still written, at the eyewitness time (design audit);
- CWC (2018) overtopping sizes at that level (Vw above the invert; damastra.breach.relations) for Abu Mansour; Al-Bilad at its failure level, the top
  (level trigger, 45 m), Vw above its invert;
- 16 scrambled Sobol points (seed 1000 + stratum), dimensions: Abu Mansour width and formation-time multipliers, Al-Bilad width and time multipliers,
  roughness multiplier. Width x lognormal (sigma_ln 0.45, Wahl 2004) on the average width, time x lognormal (0.74), roughness x lognormal with a 90 %
  range 0.75-1.33 (sigma_ln ln(4/3)/1.645 = 0.175), all with median 1. A point outside the observed-failure envelope (average width / breach height
  0.43-9.03; formation time 0.1-12 h; Wahl 1998) has only the failing coordinate redrawn from a separate stream (seed 5000 + stratum), never clipped.
- Abu Mansour starts at 02:40 (time trigger, overtopping observed); Al-Bilad fails in turn when its pool reaches the top; one roughness multiplier per
  sample on both areas (the fleet table, manning.csv, times the multiplier). Bottom width = average width - hb (side 1.0), floored at 0 (the notch then
  stops above the invert, HEC-RAS's convention; recorded).
Output (replaced in place): ~/DamAstra_data/global_south/derna/cases_samples/{strata.json, samples.csv, <stratum>/<stratum>_sNN_{up,bilad}/case.json}.
Run (not here): run_case.py NAME --spec .../<stratum>_sNN_up/case.json (the Al-Bilad case is linked through "cascade")."""
import sys, json, csv, copy, shutil
from pathlib import Path
import numpy as np
from scipy.stats import qmc, norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gs_derna_pack import INFLOWS, inflow, route, T_FAIL_H
from damastra.breach.relations import CWCEarthenBreach, storage_volume

G = Path.home() / 'DamAstra_data' / 'global_south' / 'derna'
UP, BIL = G / 'cases_pack_up' / 'abu_mansour_derna_o' / 'case.json', G / 'cases_pack_bilad' / 'al_bilad_derna_o' / 'case.json'
OUT = G / 'cases_samples'
STRATA = ['armon', 'midway', 'nemnem']
N = 16
SIG = dict(width=0.45, form=0.74, n=float(np.log(4.0 / 3.0) / norm.ppf(0.95)))
ENV_B_HB, ENV_TF_H = (0.43, 9.03), (0.10, 12.0)
DIMS = ['am_width', 'am_form', 'bil_width', 'bil_form', 'n']


def cwc(case, level):
    b, r = case['breach'], case['reservoir']; z, V = np.asarray(r['z'], float), np.asarray(r['V'], float)
    vw = storage_volume(level, z, V) - storage_volume(b['invert'], z, V)
    return CWCEarthenBreach('overtopping').geometry(b['top'], b['invert'], vw)


def ok(g, mw, mt):
    return ENV_B_HB[0] <= g.b_avg_m * mw / g.h_b_m <= ENV_B_HB[1], ENV_TF_H[0] <= g.formation_time_h * mt <= ENV_TF_H[1]


def main():
    up0, bil0 = json.load(open(UP)), json.load(open(BIL))
    b = up0['breach']; r = up0['reservoir']
    if OUT.exists(): shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    strata, rows = {}, []
    g_bil = cwc(bil0, bil0['breach']['top'])
    for si, nm in enumerate(STRATA):
        t, q = inflow(nm)
        th, zh = route(r['z'], r['V'], b['crest']['station'], b['crest']['elevation'], t, q, r['z0'], coef=b['crest']['coef'])
        lvl = float(np.interp(T_FAIL_H, th, zh)); hit = th[np.argmax(zh >= b['top'])] if (zh >= b['top']).any() else None
        g_am = cwc(up0, lvl)
        strata[nm] = dict(stratum=si, inflow=INFLOWS[nm]['label'], peak_m3s=round(float(q.max()), 1), peak_h=round(float(t[np.argmax(q)]), 2),
                          volume_16h_Mm3=round(float(np.trapezoid(q, t * 3600)) / 1e6, 1), level_0240_m=round(lvl, 2), top_m=b['top'],
                          reaches_top_by_0240=bool(lvl >= b['top']), first_at_top_h=None if hit is None else round(float(hit), 2),
                          peak_level_no_breach_m=round(float(zh.max()), 2),
                          consistency='consistent with the observed overtopping' if lvl >= b['top'] else 'INCONSISTENT: level %.2f m at 02:40 is below the top %.2f m (run at the eyewitness time all the same; reported)' % (lvl, b['top']),
                          abu_mansour_cwc=dict(vw_Mm3=round(g_am.vw_m3 / 1e6, 2), hb_m=round(g_am.h_b_m, 2), b_avg_m=round(g_am.b_avg_m, 1), bottom_m=round(g_am.bottom_width_m, 1), tf_h=round(g_am.formation_time_h, 3)),
                          al_bilad_cwc=dict(level_m=bil0['breach']['top'], vw_Mm3=round(g_bil.vw_m3 / 1e6, 3), hb_m=round(g_bil.h_b_m, 2), b_avg_m=round(g_bil.b_avg_m, 1), bottom_m=round(g_bil.bottom_width_m, 1), tf_h=round(g_bil.formation_time_h, 3)))
        u = qmc.Sobol(d=len(DIMS), scramble=True, seed=1000 + si).random(N); alt = np.random.default_rng(5000 + si)
        d = OUT / nm; d.mkdir()
        for k, row in enumerate(u):
            redraw = 0
            while True:
                m = {nm_: float(np.exp(SIG[nm_.split('_')[-1]] * norm.ppf(np.clip(x, 1e-6, 1 - 1e-6)))) for x, nm_ in zip(row, DIMS)}
                fits = lambda g, mw, line: (g.b_avg_m * mw - g.side_slope * g.h_b_m >= 0.0) and (g.b_avg_m * mw + g.side_slope * g.h_b_m <= line)   # physical limits, as in Gujarat:
                # bottom width >= 0 and top width within the dam line (lead review 2026-12-05: 2 of 48 tops were wider than the 265 m line)
                checks = {'am_width': ok(g_am, m['am_width'], 1.0)[0] and fits(g_am, m['am_width'], up0['breach']['crest']['station'][-1]), 'am_form': ok(g_am, 1.0, m['am_form'])[1],
                          'bil_width': ok(g_bil, m['bil_width'], 1.0)[0] and fits(g_bil, m['bil_width'], bil0['breach']['crest']['station'][-1]), 'bil_form': ok(g_bil, 1.0, m['bil_form'])[1]}
                if all(checks.values()): break
                redraw += 1; row = row.copy()
                for key, good in checks.items():
                    if not good: row[DIMS.index(key)] = alt.random()
                if redraw > 1000: raise SystemExit('no valid draw')
            tag = '%s_s%02d' % (nm, k); cu, cb = d / (tag + '_up'), d / (tag + '_bilad'); cu.mkdir(); cb.mkdir()
            am_B, bl_B = g_am.b_avg_m * m['am_width'], g_bil.b_avg_m * m['bil_width']
            am_w, bl_w = max(am_B - g_am.side_slope * g_am.h_b_m, 0.0), max(bl_B - g_bil.side_slope * g_bil.h_b_m, 0.0)
            am_tf, bl_tf = g_am.formation_time_h * m['am_form'], g_bil.formation_time_h * m['bil_form']
            def rough(c):
                mn = copy.deepcopy(c['manning']); mn['table'] = {kk: round(v * m['n'], 5) for kk, v in mn['table'].items()}; mn['default'] = round(mn.get('default', 0.06) * m['n'], 5); return mn
            sb = copy.deepcopy(bil0); sb['name'] = tag + '_bilad'; sb['fed_by'] = tag + '_up'; sb['manning'] = rough(bil0)
            sb['breach'].update(width=round(bl_w, 3), formation_h=round(bl_tf, 4))
            sb['title'] = 'Al-Bilad (Derna) in cascade, %s inflow stratum, sample %02d: fails in turn at its top (45 m); CWC 2018 x%.3f width, x%.3f time; n x%.3f' % (nm, k, m['bil_width'], m['bil_form'], m['n'])
            sb['start_time_local'] = '2023-09-10 18:30'
            su = copy.deepcopy(up0); su['name'] = tag + '_up'; su['manning'] = rough(up0)
            su['reservoir'].update(t=(t * 3600).tolist(), q=[round(float(v), 2) for v in q])
            su['breach'].update(width=round(am_w, 3), formation_h=round(am_tf, 4), trigger_time_h=round(T_FAIL_H, 4))
            su['cascade'] = [str(cb / 'case.json')]; su['duration_h'] = sb['duration_h'] = float(t[-1]); su['start_time_local'] = '2023-09-10 18:30'
            su['title'] = 'Abu Mansour (Derna) in cascade, %s; breach at 02:40 (eyewitnesses), level %.2f m then; CWC 2018 x%.3f width, x%.3f time; n x%.3f' % (INFLOWS[nm]['label'], lvl, m['am_width'], m['am_form'], m['n'])
            rec = dict(stratum=nm, sample=k, sobol_seed=1000 + si, redraws=redraw, **{'m_' + kk: round(v, 4) for kk, v in m.items()},
                       am_level_0240=round(lvl, 2), am_b_avg=round(am_B, 2), am_b_hb=round(am_B / g_am.h_b_m, 3), am_bottom=round(am_w, 2), am_tf_h=round(am_tf, 3),
                       am_top_width_over_line=round((am_w + 2 * g_am.side_slope * g_am.h_b_m) / up0['breach']['crest']['station'][-1], 2),
                       bil_b_avg=round(bl_B, 2), bil_b_hb=round(bl_B / g_bil.h_b_m, 3), bil_bottom=round(bl_w, 2), bil_tf_h=round(bl_tf, 3),
                       bil_top_width_over_line=round((bl_w + 2 * g_bil.side_slope * g_bil.h_b_m) / bil0['breach']['crest']['station'][-1], 2),
                       up_case=str(cu / 'case.json'), bilad_case=str(cb / 'case.json'))
            for c in (su, sb): c['sample'] = {kk: v for kk, v in rec.items() if not kk.endswith('_case')}
            (cu / 'case.json').write_text(json.dumps(su, indent=1)); (cb / 'case.json').write_text(json.dumps(sb, indent=1)); rows.append(rec)
    (OUT / 'strata.json').write_text(json.dumps(dict(failure_time='02:40 on 11 Sept 2023 = %.4f h after 18:30' % T_FAIL_H, sigma_ln=SIG, envelope=dict(b_avg_over_hb=ENV_B_HB, tf_h=ENV_TF_H),
                                                     base_cases=[str(UP), str(BIL)], strata=strata), indent=1))
    with open(OUT / 'samples.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for nm, s in strata.items():
        rr = [x for x in rows if x['stratum'] == nm]
        print('%-7s level at 02:40 %.2f m (top %.1f): %s | peak %.0f m3/s at %.2f h, %.0f Mm3 | AM CWC Vw %.1f Mm3, B %.0f m, bottom %.0f m, tf %.2f h | samples: AM B %.0f-%.0f m, tf %.2f-%.2f h; n x %.2f-%.2f; redraws %d' % (
            nm, s['level_0240_m'], s['top_m'], s['consistency'], s['peak_m3s'], s['peak_h'], s['volume_16h_Mm3'], s['abu_mansour_cwc']['vw_Mm3'], s['abu_mansour_cwc']['b_avg_m'],
            s['abu_mansour_cwc']['bottom_m'], s['abu_mansour_cwc']['tf_h'], min(x['am_b_avg'] for x in rr), max(x['am_b_avg'] for x in rr), min(x['am_tf_h'] for x in rr), max(x['am_tf_h'] for x in rr),
            min(x['m_n'] for x in rr), max(x['m_n'] for x in rr), sum(x['redraws'] for x in rr)))
    print('Al-Bilad CWC at 45 m: Vw %.2f Mm3, B %.0f m, bottom %.1f m, tf %.2f h | %d case pairs in %s' % (g_bil.vw_m3 / 1e6, g_bil.b_avg_m, g_bil.bottom_width_m, g_bil.formation_time_h, len(rows), OUT))


if __name__ == '__main__':
    main()
