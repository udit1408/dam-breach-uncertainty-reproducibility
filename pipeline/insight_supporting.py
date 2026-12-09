"""Tables for the two supporting analyses fixed before any result was read: lock A22 (the official map alone beside the ensemble) and
lock A23 (does the inequality reading depend on the index: Wagstaff W, Erreygers E, plain C). Reads the JSON of insight_zones/change/inequality.
Writes _insight/supporting.json. Neither is a test.   usage: insight_supporting.py"""
import json
import numpy as np
from scipy.stats import spearmanr
from insight_common import out_dir

DAMS = 'bela chimanabai dholi dijio goma ingorala kantala munjiyasar panelia ravana rupavati thorali und_iii wanakbori wodisang'.split()


def sign(v): return 0 if v is None or not np.isfinite(v) else int(np.sign(v))


def main():
    od = out_dir(); load = lambda n: json.load(open(od / n)); out = {}
    for scen in 'FD':
        o = out[scen] = {}
        Z = {d: load('zones_%s_%s.json' % (d, scen)) for d in DAMS}; C = {d: load('change_%s_%s.json' % (d, scen))['C'] for d in DAMS}
        I = {d: load('inequality_%s_%s.json' % (d, scen))['inequality'] for d in DAMS}
        for src in ('ghsl2025', 'worldpop2025'):
            pc = [Z[d]['single_map'][src]['people_h3_percentile_in_ensemble'] for d in DAMS]
            w = {k: [Z[d]['single_map'][src]['share_%d' % k] for d in DAMS] for k in (30, 60)}
            ph = np.array([Z[d]['single_map'][src]['people_h3'] for d in DAMS])
            o['people_' + src] = dict(percentile_by_dam=dict(zip(DAMS, pc)), median_percentile=float(np.median(pc)), dams_above_90=int(sum(p > 90 for p in pc)), dams_below_10=int(sum(p < 10 for p in pc)),
                                      official_share60_popweighted=float(np.nansum(ph * np.array(w[60], float)) / ph.sum()), official_share30_popweighted=float(np.nansum(ph * np.array(w[30], float)) / ph.sum()))
        for key in ('POP', 'BUILT_S', 'census'):
            g = [(C[d][key]['G'], C[d][key].get('G_official')) for d in DAMS]
            o['G_' + key] = dict(by_dam={d: dict(ensemble=a, official=b) for d, (a, b) in zip(DAMS, g)}, dams_above_1_ensemble=int(sum(a is not None and a > 1 for a, _ in g)),
                                 dams_above_1_official=int(sum(b is not None and b > 1 for _, b in g)),
                                 dams_on_other_side_of_1=[d for d, (a, b) in zip(DAMS, g) if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and (a > 1) != (b > 1)])
        for zn, lab in (('core', 'I1'), ('core_reached60', 'I2')):
            for src in ('ghsl', 'worldpop'):
                S = {d: I[d]['model'][zn][src] for d in DAMS}
                T = np.array([[np.nan if S[d][k] is None else S[d][k] for k in ('W', 'E', 'C')] for d in DAMS], float); ok = np.isfinite(T).all(1)
                off = {d: (S[d].get('official') or {}).get('W') for d in DAMS}
                o['%s_%s' % (lab, src)] = dict(
                    by_dam={d: dict(W=S[d]['W'], E=S[d]['E'], C=S[d]['C'], per_run_W=S[d]['per_run'], per_run_E=S[d]['per_run_E'], per_run_C=S[d]['per_run_C'], official_W=off[d]) for d in DAMS},
                    dams_compared=int(ok.sum()), spearman_W_E=float(spearmanr(T[ok, 0], T[ok, 1])[0]), spearman_W_C=float(spearmanr(T[ok, 0], T[ok, 2])[0]),
                    dams_sign_median_W_differs_E=int(sum(sign(S[d]['per_run'].get('median')) != sign(S[d]['per_run_E'].get('median')) for d in DAMS)),
                    dams_official_W_other_sign=[d for d in DAMS if off[d] is not None and S[d]['W'] is not None and sign(off[d]) * sign(S[d]['W']) < 0])
    json.dump(out, open(od / 'supporting.json', 'w'), indent=1)
    for scen, o in out.items():
        for k, v in o.items(): print(scen, k, {a: b for a, b in v.items() if a not in ('by_dam', 'percentile_by_dam')})


if __name__ == '__main__':
    main()
