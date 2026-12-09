"""Ensemble of dam-break runs for the consequence-curve study (docs/PAPER_PLAN.md). Usage: ensemble.py DAM N [--start K]   (per-run fields: cell class at the cell's lowest point, and the cell water level for terrain-pixel maps)
Draws N scrambled-Sobol points (seeded, extendable: points K.. continue the same sequence), runs each through run_case.run_own with the multipliers theta, and keeps ONE row of
metrics per run in ~/DamAstra_runs/ensemble/<dam>.csv, and per-run fields (CWC class, maximum depth and velocity, arrival per cell) in ~/DamAstra_runs/ensemble/<dam>/run_<i>.npz.
Priors (frozen 2026-12-03, docs/PAPER_PLAN.md section 5): breach width and failure time are lognormal about the Froehlich (1995a) predictions for the dam, with the
mean prediction error and scatter of Wahl (2004, J. Hydraul. Eng. 130(5), Table 1): width e = +0.01, 2Se = 0.39 log10 cycles (75 cases); failure time e = -0.22,
2Se = 0.64 (33 cases); the true value is predicted x 10^(-e +- 2Se). Theta keeps the meaning 'multiplier on the plan's value', computed per dam."""
import sys, argparse, csv, time, numpy as np, pathlib
from scipy.stats import qmc, norm
from case import Case, RUNS
from run_case import run_own
from hazard import cwc_class

# name: (kind, a, b): 'lognormal' (median 1 times a per-dam centre, sigma of ln = a), 'uniform' (a..b)
LN10 = np.log(10.0)
WAHL = {'width': (+0.01, 0.39 / 2), 'form': (-0.22, 0.64 / 2)}       # Wahl (2004) Table 1, Froehlich (1995a): mean prediction error e and Se, log10 cycles
RHO_WF = 0.0          # correlation of ln width and ln failure time: not reported by Wahl (2004); 0 is the default, 0.5 is run as a sensitivity (--rho)
PRIORS = {'width': ('lognormal', WAHL['width'][1] * LN10, None), 'form': ('lognormal', WAHL['form'][1] * LN10, None),
          'drop': ('uniform', 0.0, 3.0),       # failure level 0-3 m below the plan's (assumption, stated)
          'inflow': ('uniform', 0.0, 1.0),     # fraction of the plan's inflow (fair weather to the plan's flood)
          'n': ('lognormal', 0.2, None)}       # roughness multiplier, about +-20 % (1 sigma): assumption, stated; land-cover tables give single values
NAMES = list(PRIORS)


def draw(N, start=0, seed=7, centre=None, rho=None):
    """centre: per-dam medians of the multipliers (froehlich_centre); rho: width-time correlation."""
    centre = centre or {}; rho = RHO_WF if rho is None else rho
    u = qmc.Sobol(d=len(NAMES), scramble=True, seed=seed).random(start + N)[start:]
    th = []
    for row in u:
        t = {}; z = {nm: norm.ppf(np.clip(u_, 1e-6, 1 - 1e-6)) for u_, nm in zip(row, NAMES)}; z['form'] = rho * z['width'] + np.sqrt(1 - rho ** 2) * z['form']
        for u_, nm in zip(row, NAMES):
            k, a, b = PRIORS[nm]; t[nm] = float(centre.get(nm, 1.0) * np.exp(a * z[nm])) if k == 'lognormal' else float(a + (b - a) * u_)
        th.append(t)
    return th


def metrics(c, E):
    n = min(c.ncell, len(E['vcell'])); ok = c.ok[:n]; do = np.where(ok, E['wmax'][:n] - E['zmin'][:n], 0.0)
    cls = np.where(ok & (do >= 0.05), cwc_class(do, E['vcell'][:n]), 0); area = c.geom['Cells Surface Area'][:n].astype(float) / 1e4
    row = {'flooded_ha': area[cls > 0].sum(), 'h3plus_ha': area[cls >= 3].sum(), 'h5plus_ha': area[cls >= 5].sum(), 'Qp': float(np.nanmax(E['res_q'])), 'V_Mm3': float(E['vol_in']) / 1e6,
           'breach_start_h': float(E['t_breach']) / 3600.0}
    for k in (1, 2, 3, 4, 5, 6): row['H%d_ha' % k] = area[cls == k].sum()
    a = E['arr'][:n]; s_ = (cls >= 3) & np.isfinite(a)
    row['arr_h3_median_h'] = float(np.median(a[s_])) if s_.any() else np.nan; row['arr_h3_first_h'] = float(a[s_].min()) if s_.any() else np.nan
    row['reach_km'] = float(c.dist[:n][cls > 0].max()) if (cls > 0).any() else 0.0
    return row


def sanity(E):
    """Per-run checks for unattended batches (docs/SANITY_CHECKS.md B): mass closure, finite levels, released volume. Returns (fields, problems)."""
    vin, vout, vend = (float(E[k]) for k in ('vol_in', 'vol_out', 'vol_end')); vend -= float(E['vol_start']) if 'vol_start' in E.files else 0.0    # water present at the start (cells under the sea) is not flood water; 0 at every Gujarat dam
    err = 100.0 * (vin - vout - vend) / max(vin, 1.0)
    f_extra = {k: float(E[k]) for k in ('cfl_max', 'cfl_exceed', 't_floor_s', 'om_min') if k in E.files}
    # never-reached cells (NaN or inf arrival) and a breach that never started are not faults (preflight 2026-12-05)
    bad = int(sum((np.zeros(np.shape(E[k]), bool) if k in ('arr', 'arr_fine', 't_breach', 'breach_start_level', 'breach_width', 'breach_tf_h', 'breach_piping_level', 'breach_bottom', 'res_level_max') else ~np.isfinite(E[k])).sum() for k in E.files if np.asarray(E[k]).dtype.kind == 'f')); f = {'mass_err_pct': err, 'nonfinite_values': bad, 'vol_out_Mm3': vout / 1e6, **f_extra}
    p = (['mass %.2f %%' % err] if abs(err) > 0.5 else []) + (['Courant > 1 at %d checks' % f_extra['cfl_exceed']] if f_extra.get('cfl_exceed', 0) > 0 else []) + (['negative volume %.3g m3' % f_extra['om_min']] if f_extra.get('om_min', 0) < -1.0 else []) + (['%d non-finite values' % bad] if bad else []) + (['nothing released'] if vin <= 0 else [])
    return f, p


FIELDS = ['run', 'status', 'code_commit', 'mesh_sha', 'priors_sha', 'rho', 'centre'] + ['th_' + k for k in NAMES] + ['flooded_ha', 'h3plus_ha', 'h5plus_ha', 'Qp', 'V_Mm3', 'breach_start_h'] + ['H%d_ha' % k for k in range(1, 7)] + ['arr_h3_median_h', 'arr_h3_first_h', 'reach_km', 'wall_s', 'mass_err_pct', 'nonfinite_values', 'vol_out_Mm3', 'cfl_max', 'cfl_exceed', 't_floor_s', 'om_min']

def froehlich_theta(c):
    """Multipliers that turn the plan's breach into Froehlich (2008): average width B = 0.27 Ko Vw^0.32 hb^0.04 (Ko 1.4 overtopping, 1.0 piping), formation time
    tf = 63.2 sqrt(Vw / (g hb^2)) s. Vw = reservoir volume above the breach invert at the plan level, hb = dam top - invert. The plan's 'width' is the bottom width, so the
    ratio is taken on the AVERAGE width (bottom + side slope x depth)."""
    from case import breach_inputs
    br, res, _ = breach_inputs(c); hb = br.top - br.invert; Vw = res.volume(res.level0) - res.volume(br.invert); Ko = 1.4 if br.from_top else 1.0
    B = 0.27 * Ko * Vw ** 0.32 * hb ** 0.04; tf = 63.2 * np.sqrt(Vw / (9.80665 * hb ** 2)) / 3600.0
    bottom = max(B - br.side * hb, 0.0)                                  # target average width -> bottom width with the plan's side slope (Codex 2026-12-03: scaling the bottom width by an average-width ratio missed the target)
    return {'width': bottom / br.width, 'form': tf / br.formation_h}


def froehlich_centre(c):
    """Median multipliers on the plan's breach width and formation time: Froehlich (1995a) predictions corrected by Wahl's (2004) mean prediction error.
    B_avg = 0.1803 Ko Vw^0.32 hb^0.19 (m; Ko 1.4 overtopping, 1.0 piping), tf = 0.00254 Vw^0.53 hb^-0.9 (h); true ~ predicted x 10^(-e). The average width is turned into a
    bottom width with the plan's side slope (bottom = B_avg - side x hb, at least 10 % of B_avg)."""
    from case import breach_inputs
    br, res, _ = breach_inputs(c); hb = br.top - br.invert; Vw = res.volume(res.level0) - res.volume(br.invert); Ko = 1.4 if br.from_top else 1.0
    B = 0.1803 * Ko * Vw ** 0.32 * hb ** 0.19 * 10 ** (-WAHL['width'][0]); tf = 0.00254 * Vw ** 0.53 * hb ** -0.9 * 10 ** (-WAHL['form'][0])
    bottom = max(B - br.side * hb, 0.1 * B)
    return {'width': bottom / br.width, 'form': tf / br.formation_h}, dict(B_avg=B, bottom=bottom, tf_h=tf, hb=hb, Vw_Mm3=Vw / 1e6, plan_width=br.width, plan_tf_h=br.formation_h)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dam'); ap.add_argument('N', type=int); ap.add_argument('--start', type=int, default=0); ap.add_argument('--dt', type=float, default=3.0); ap.add_argument('--tag', default='', help='separate result file (e.g. gate2), so test batches never mix with the paper ensemble'); ap.add_argument('--rho', type=float, default=None, help='width-time correlation (default RHO_WF = 0; 0.5 as sensitivity)'); ap.add_argument('--plan-centre', action='store_true', help='centre on the plan values instead of Froehlich (test batches only)'); ap.add_argument('--hard', action='store_true', help='add four deliberately hard admissible points (widest/fastest breach, full reservoir, full inflow, low/high roughness)')
    a = ap.parse_args(); out = RUNS / 'ensemble'; out.mkdir(exist_ok=True); csv_ = out / (a.dam.lower().replace(' ', '_') + (('_' + a.tag) if a.tag else '') + '.csv'); tmp = out / ('_tmp_' + csv_.stem + '.npz')
    done = {int(r['run']) for r in csv.DictReader(open(csv_)) if r['status'] == 'ok'} if csv_.exists() else set()      # FAILED / SANITY rows stay in the file and are re-attempted; analysis uses the last row per run and reports unresolved ones
    refs = [(-1, {}), (-2, None)]                         # reference points drawn as stars: the plan as accepted (CWC/CDSO breach), and Froehlich (2008)
    if a.hard: refs += [(-10, {'width': 3.0, 'form': 0.3, 'drop': 0.0, 'inflow': 1.0, 'n': 0.6}), (-11, {'width': 3.0, 'form': 0.3, 'drop': 0.0, 'inflow': 1.0, 'n': 1.6}),
                        (-12, {'width': 0.35, 'form': 3.0, 'drop': 3.0, 'inflow': 0.0, 'n': 1.6}), (-13, {'width': 3.0, 'form': 3.0, 'drop': 0.0, 'inflow': 1.0, 'n': 0.6})]
    centre, info = ({}, {}) if a.plan_centre else froehlich_centre(Case(a.dam))
    if info: print('Froehlich (1995a) centre: B_avg %.1f m, bottom %.1f m (plan %.1f m) -> width x %.2f; tf %.2f h (plan %.2f h) -> time x %.2f; Vw %.2f Mm3, hb %.1f m' % (
        info['B_avg'], info['bottom'], info['plan_width'], centre['width'], info['tf_h'], info['plan_tf_h'], centre['form'], info['Vw_Mm3'], info['hb']), flush=True)
    todo = [(i, th) for i, th in refs if i not in done and a.start == 0] + [(i, th) for i, th in enumerate(draw(a.N, a.start, centre=centre, rho=a.rho), start=a.start)]
    import subprocess, hashlib, json as _j
    IDENT = dict(rho=(RHO_WF if a.rho is None else a.rho), centre='plan' if a.plan_centre else 'froehlich1995a_wahl2004', code_commit=subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=pathlib.Path(__file__).parent, capture_output=True, text=True).stdout.strip() + ('+dirty' if subprocess.run(['git', 'status', '--porcelain'], cwd=pathlib.Path(__file__).parent, capture_output=True, text=True).stdout.strip() else ''),
                 priors_sha=hashlib.sha256(_j.dumps([PRIORS, RHO_WF], sort_keys=True).encode()).hexdigest()[:12])
    c0 = Case(a.dam); c0.use_own_mesh(); mk = RUNS / (c0.key + '_mesh.pkl'); IDENT['mesh_sha'] = hashlib.sha256(mk.read_bytes()).hexdigest()[:12] if mk.exists() else ''
    for i, th in todo:
        if i in done: continue
        if th is None: th = froehlich_theta(Case(a.dam))
        c = Case(a.dam); c.use_own_mesh(); t0 = time.time()
        try:
            run_own(c, a.dt, tmp, theta=th); E = np.load(tmp); sf, prob = sanity(E)
            fdir = out / csv_.stem; fdir.mkdir(exist_ok=True); n_ = min(c.ncell, len(E['vcell'])); ok_ = c.ok[:n_]; do_ = np.where(ok_, E['wmax'][:n_] - E['zmin'][:n_], 0.0)
            np.savez_compressed(fdir / ('run_%d.npz' % i), cls=np.where(ok_ & (do_ >= 0.05), cwc_class(do_, E['vcell'][:n_]), 0).astype(np.int8), wse=np.asarray(E['wmax'][:n_], np.float32),   # water level per cell: hazard maps are made on terrain pixels later (gate 3)
                                vel=np.asarray(E['vcell'][:n_], np.float16), arr=np.asarray(E['arr'][:n_], np.float16), theta=np.array([th.get(k, np.nan) for k in NAMES]))
            row = dict(run=i, status='ok' if not prob else 'SANITY: ' + '; '.join(prob), **IDENT, **{'th_' + k: v for k, v in th.items()}, **metrics(c, E), wall_s=time.time() - t0, **sf)
        except (SystemExit, Exception) as e:                    # an unstable or failed point is recorded, not allowed to stop the batch
            row = dict(run=i, status='FAILED: %s' % str(e)[:60], **IDENT, **{'th_' + k: v for k, v in th.items()}); print('run %d FAILED: %s' % (i, e), flush=True)
        new = not csv_.exists()
        with open(csv_, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, restval=''); new and w.writeheader(); w.writerow(row)
        tmp.unlink(missing_ok=True); row['status'] == 'ok' and print('run %d: Qp %.0f, H3+ %.0f ha, H5+ %.0f ha' % (i, row['Qp'], row['h3plus_ha'], row['h5plus_ha']), flush=True)
