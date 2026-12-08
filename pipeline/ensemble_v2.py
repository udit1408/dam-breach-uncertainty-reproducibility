"""Ensemble harness for the paper's uncertainty runs, design of docs/ENSEMBLE_DESIGN.md (draft 3, 2026-12-05). The old harness (ensemble.py) is kept unchanged
for the supplementary uses of the old-design ensemble (experiment lock A1).

Usage: ensemble_v2.py DAM {F,D} [--reps R] [--per 16] [--refs] [--noflood-refs] [--tag T] [sensitivity flags]
  F = fair-weather piping at FRL (plan S02-FW-PIP); D = piping at the routed peak of the design flood x f, overtopping when the level reaches the top of dam + thr first (thr 0: programme rule)
  (plan S05-DF-PIP).
Inputs (lognormal, median 1, on the CWC 2018 relation of damastra.breach.relations, which the plans reproduce): breach average-width multiplier (sigma_ln 0.45,
Wahl 2004), formation-time multiplier (0.74), roughness multiplier on every face (0.175), and in D the flood factor f (0.25).
Sampling: R independent scrambled Sobol replicates of --per points each (seeds 1000 + r), so each reported number gets a between-replicate standard error.
A sample outside the physical limits (bottom width < 0 at the lowest failure level; average width above the dam length at the highest) is redrawn from a
separate stream and counted. Results: ~/DamAstra_runs/ensemble_v2/<dam>_<F|D>[_tag].csv and per-run fields in the folder of the same name.
Reference runs (--refs): -1 the plan as accepted (our run of it); -3 (D only) the relation's centre at f = 1 with the peak trigger (bounds the trigger change).
No-flood-breach references (--noflood-refs, D only): runs -100..-107, the breach never starts, flood factor at the 8 stratum midpoints of f."""
import sys, os, argparse, csv, time, json, hashlib, subprocess, pathlib
import numpy as np
from scipy.stats import qmc, norm
from case import Case, RUNS, breach_inputs
from run_case import run_own
from hazard import cwc_class
from ensemble import metrics, sanity
from damastra.breach.relations import CWCEarthenBreach

SCEN = {'F': 'S_EG_00__S02-FW-PIP', 'D': 'S_EG_03__S05-DF-PIP'}
SIG = {'width': 0.45, 'form': 0.74, 'n': 0.175, 'f': 0.25}        # sigma of ln; sources in docs/ENSEMBLE_DESIGN.md section 3
ENV_B_HB = (0.43, 9.03)   # envelope of observed failures: average breach width / breach height, the 45 cases with hb >= 9.5 m in Wahl (1998) DSO-98-004 Table A1 (min Mammoth, max Kaddam)
ENV_TF_H = (0.10, 12.0)   # envelope of observed formation / failure times (h), Wahl (1998) Table A1, 51 cases (tf1, tf2)
NAMES = {'F': ['width', 'form', 'n'], 'D': ['width', 'form', 'n', 'f']}


SPEC_DAMS = {'machchhu': 'machchhu/cases/machchhu_ii_%s/case.json', 'kaptai': 'global_south/kaptai/cases/kaptai_%s/case.json'}     # open-data sites with no HEC-RAS plan: a case built by the input-pack importer (lock A25); root settable per machine
SPEC_ROOT = pathlib.Path(os.environ.get('DAMASTRA_SPEC_ROOT', str(pathlib.Path.home() / 'DamAstra_data')))


def spec_dam(dam):
    return dam.lower().replace(' ', '_') in SPEC_DAMS


def load_case(dam, scen):
    """The case of one dam and scenario: from its HEC-RAS plan (the Gujarat dams, unchanged) or, for an open-data site, from its spec file (mesh area added for the metrics)."""
    if not spec_dam(dam): return Case(dam, scenario=SCEN[scen])
    from spec_case import SpecCase
    return SpecCase(SPEC_ROOT / (SPEC_DAMS[dam.lower().replace(' ', '_')] % scen.lower()))


def use_own_mesh(c):
    c.use_own_mesh()
    if not hasattr(c, 'geom'): c.geom = {'Cells Surface Area': np.asarray(c.mesh.area, float)}      # spec cases: the metrics read cell areas (m2) from here, as from a HEC-RAS file


class Dam:
    """Per-dam constants from the accepted plan of one scenario."""
    def __init__(self, dam, scen, ot_thr=0.0):
        self.dam, self.scen = dam, scen; c = load_case(dam, scen); br, res, crest = breach_inputs(c)
        self.top, self.invert, self.frl = float(br.top), float(br.invert), float(res.level0); self.hb = self.top - self.invert
        self.trigger_plan = float(br.trigger); self.ot_level = self.top + ot_thr
        self.curve = (np.asarray(res.level_curve, float), np.asarray(res.vol_curve, float)); self._res = res
        z = np.asarray(crest.z, float); self.length = float(np.sum(z > self.invert) * crest.dx)      # dam (connection) length above the breach invert
        q = np.asarray(res.q_in, float); self.t_qpeak = float(np.asarray(res.t_in, float)[int(np.argmax(q))]); self.q_base = float(q.min())                 # base flow = the hydrograph's minimum (audit 2026-12-05: Munjiyasar starts at 38 m3/s and recedes to 7)
        self.plan = dict(width=float(br.width), tf_h=float(br.formation_h), side=float(br.side), piping_level=float(br.piping_level), trigger=float(br.trigger))

    def vw(self, level):
        return self._res.volume(level) - self._res.volume(self.invert)

    def geom(self, level, mode, mw=1.0, mt=1.0):
        """(bottom width, formation time h, side slope, average width) at a failure level for multipliers mw (average width) and mt (time)."""
        g = CWCEarthenBreach('overtopping' if mode == 'top' else 'piping').geometry(self.top, self.invert, self.vw(level))
        B = g.b_avg_m * mw; return B - g.side_slope * self.hb, g.formation_time_h * mt, g.side_slope, B

    def valid(self, mw):
        """Physical limits only (design section 2.5): bottom width >= 0 at the typical failure level (FRL in F; the plan's routed peak in D: audit 2026-12-05, FRL
        cut the narrow tail too often) and for an overtopping breach at its trigger; top width (B + z hb) <= dam length at the highest level."""
        lvl = self.frl if self.scen == 'F' else max(self.trigger_plan, self.frl)
        lo = self.geom(lvl, 'pipe', mw)[0]
        lo_top = self.geom(self.ot_level, 'top', mw)[0] if self.scen == 'D' else 0.0
        g = self.geom(self.top + 0.6, 'top', mw) if self.scen == 'D' else self.geom(self.frl, 'pipe', mw); top_w = g[3] + g[2] * self.hb
        r_pipe = self.geom(lvl, 'pipe', mw)[3] / self.hb
        in_env = ENV_B_HB[0] <= r_pipe <= ENV_B_HB[1]          # never a breach unlike any observed failure (design 2026-12-05). Checked for the piping breach at the typical
        # failure level; an overtopping breach's mode is known only during the run, so its width / hb is recorded per run and the share outside the envelope reported
        return lo >= 0.0 and lo_top >= 0.0 and top_w <= self.length and in_env

    def valid_time(self, mt):
        lvl = self.frl if self.scen == 'F' else max(self.trigger_plan, self.frl)
        return ENV_TF_H[0] <= self.geom(lvl, 'pipe', 1.0, mt)[1] <= ENV_TF_H[1]


def draws(scen, n, rep, sig, dam, med_f=1.0):
    """n points of replicate rep: dicts of multipliers; redraws from a separate stream when outside the physical limits."""
    names = NAMES[scen]; u = qmc.Sobol(d=len(names), scramble=True, seed=1000 + rep).random(n); alt = np.random.default_rng(5000 + rep); out = []
    for row in u:
        k = 0
        while True:
            z = {nm: norm.ppf(np.clip(x, 1e-6, 1 - 1e-6)) for x, nm in zip(row, names)}
            th = {nm: float(np.exp(sig[nm] * z[nm])) for nm in names}
            if 'f' in th: th['f'] *= med_f
            okw, okt = dam.valid(th['width']), dam.valid_time(th['form'])
            if okw and okt: break
            k += 1; row = row.copy()                                                     # redraw only the failing input (keeps the other inputs' Sobol balance)
            if not okw: row[names.index('width')] = alt.random()
            if not okt: row[names.index('form')] = alt.random()
            if k > 1000: raise SystemExit('no valid draw for %s' % dam.dam)
        th['redraws'] = k; out.append(th)
    return out


def setup_for(dam, th, scen, time_bias=1.0, never=False, plan_trigger=False):
    """The breach and reservoir changes of one run, applied by run_own after theta (roughness and inflow go through theta)."""
    def s(br, res):
        if 'f' in th: res.q_in = np.maximum(dam.q_base + th['f'] * (np.asarray(res.q_in, float) - dam.q_base), 0.0)   # the flood above base flow is scaled; base flow kept; never negative
        if never: br.peak_trigger = False; br.trigger = 1e9; return                 # no-flood-breach reference: the breach never starts
        mw, mt = th['width'], th['form'] * time_bias
        def sizer(level, mode):
            b, tf, z = dam.geom(level, mode, mw, mt)[:3]
            if mode == 'pipe' and br.piping_level > level - 0.5: br.piping_level = 0.5 * (br.invert + level)   # only a pipe at or above the water (Wanakbori F; design decision 7); every other plan pipe is kept (audit 2026-12-05)
            return max(b, 0.0), tf, z
        br.sizer = sizer
        if scen == 'F' or plan_trigger:
            br.trigger = dam.trigger_plan                                              # the plan's level trigger (FRL)
        else:
            br.peak_trigger = True; br.arm = dam.frl + 0.05; br.ot_level = dam.ot_level; br.arm_time = dam.t_qpeak   # not before the inflow peak (review 2026-12-05: Dholi's early hump)
    return s


def ident(args):
    here = pathlib.Path(__file__).parent; git = lambda *a: subprocess.run(['git', *a], cwd=here, capture_output=True, text=True).stdout.strip()
    design = (here.parent / 'docs' / 'ENSEMBLE_DESIGN.md').read_bytes()
    return dict(code_commit=git('rev-parse', '--short', 'HEAD') + ('+dirty' if git('status', '--porcelain', '--', '../src', '.') else ''),
                design_sha=hashlib.sha256(design).hexdigest()[:12], sig=json.dumps(SIG, sort_keys=True), args=' '.join(sys.argv[2:]))


FIELDS = ['run', 'rep', 'status', 'code_commit', 'design_sha', 'sig', 'args', 'th_width', 'th_form', 'th_n', 'th_f', 'redraws', 'mode', 'start_level', 'res_level_max',
          'breach_width', 'breach_tf_h', 'Vw_at_start_Mm3', 'flooded_ha', 'h3plus_ha', 'h5plus_ha', 'Qp', 'V_Mm3', 'breach_start_h'] + ['H%d_ha' % k for k in range(1, 7)] + [
          'arr_h3_median_h', 'arr_h3_first_h', 'reach_km', 'wall_s', 'mass_err_pct', 'nonfinite_values', 'vol_out_Mm3', 'cfl_max', 'cfl_exceed', 't_floor_s', 'om_min']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dam'); ap.add_argument('scen', choices=['F', 'D']); ap.add_argument('--reps', type=int, default=2); ap.add_argument('--rep0', type=int, default=0)
    ap.add_argument('--per', type=int, default=16); ap.add_argument('--refs', action='store_true'); ap.add_argument('--noflood-refs', action='store_true'); ap.add_argument('--only-refs', action='store_true')
    ap.add_argument('--tag', default=''); ap.add_argument('--dt', type=float, default=3.0)
    ap.add_argument('--runs', default=None, help='split one replicate over machines: only the sampled runs LO-HI (inclusive, e.g. 8-15); the references are not run with it')
    ap.add_argument('--ids', default=None, help='split the references over machines: only these run ids, comma separated (use --ids=-104,-105)')
    ap.add_argument('--time-bias', type=float, default=1.0, help='sensitivity 1: formation-time centre x 1.66'); ap.add_argument('--ot-thr', type=float, default=0.0, help='overtopping threshold above the top of dam (programme rule 0; sensitivity 2: 0.3, 0.6)')
    ap.add_argument('--flood-median', type=float, default=1.0, help='sensitivity 4 fallback: median f = 2'); ap.add_argument('--n-sigma', type=float, default=None, help='sensitivity 5: 0.111 (+-20 %% as 90 %% range)')
    a = ap.parse_args(); sig = dict(SIG); sig.update({'n': a.n_sigma} if a.n_sigma else {})
    from plan_freeze import check as freeze_check
    if spec_dam(a.dam): print('spec case %s sha256 %s' % (load_case(a.dam, a.scen).spec_path, hashlib.sha256(load_case(a.dam, a.scen).spec_path.read_bytes()).hexdigest()[:16]))   # no plan to freeze: the case file's hash is logged
    else:
        c_ = Case(a.dam, scenario=SCEN[a.scen]); freeze_check(c_.dir); freeze_check(c_.dir.parent / '_shared')   # preflight gate: plan files unchanged since the freeze
        if a.noflood_refs or a.refs: freeze_check(c_.dir.parent / ('S_EG_00_REF__S01-FW-REF' if a.scen == 'F' else 'S_EG_01__S03-DF-REF'))
    dam = Dam(a.dam, a.scen, a.ot_thr); out = RUNS / 'ensemble_v2'; out.mkdir(exist_ok=True)
    stem = '%s_%s%s' % (a.dam.lower().replace(' ', '_'), a.scen, ('_' + a.tag) if a.tag else ''); csv_ = out / (stem + '.csv'); fdir = out / stem; fdir.mkdir(exist_ok=True); tmp = out / ('_tmp_' + stem + '.npz')
    done = {int(r['run']) for r in csv.DictReader(open(csv_)) if r['status'] == 'ok'} if csv_.exists() else set()
    I = ident(a); todo = []
    if a.refs or a.only_refs:
        todo.append((-1, -1, None, None))                                                # the plan as accepted (the official map)
        todo.append((-2, -1, dict(width=1.0, form=1.0, n=1.0, **({'f': 1.0} if a.scen == 'D' else {}), redraws=0), 'plantrig'))   # the harness at the centre with the plan's trigger (pilot check 1)
        if a.scen == 'D': todo.append((-3, -1, dict(width=1.0, form=1.0, n=1.0, f=1.0, redraws=0), None))
    if a.noflood_refs and a.scen == 'F': todo.append((-100, -1, dict(width=1.0, form=1.0, n=1.0, redraws=0), 'never'))   # base flow alone: cells it wets are not 'reached by the breach' (audit 2026-12-05)
    if a.noflood_refs and a.scen == 'D':
        for k in range(8): todo.append((-100 - k, -1, dict(width=1.0, form=1.0, n=1.0, f=float(np.exp(SIG['f'] * norm.ppf((k + 0.5) / 8)) * a.flood_median), redraws=0), 'never'))
    if not a.only_refs:
        for r in range(a.rep0, a.rep0 + a.reps):
            for j, th in enumerate(draws(a.scen, a.per, r, sig, dam, a.flood_median)): todo.append((r * a.per + j, r, th, None))
    if a.runs:
        lo_, hi_ = (int(v) for v in a.runs.split('-')); todo = [t for t in todo if lo_ <= t[0] <= hi_]      # only the named sampled runs; reference runs (negative ids) are left to the queue that does them
    if a.ids:
        keep_ = [int(v) for v in a.ids.split(',')]; todo = sorted((t for t in todo if t[0] in keep_), key=lambda t: keep_.index(t[0]))      # in the order given
    print('%s %s: hb %.2f m, FRL %.2f, top %.2f, overtopping at %.2f, dam length above invert %.0f m; %d runs to do' % (a.dam, a.scen, dam.hb, dam.frl, dam.top, dam.ot_level, dam.length, len([t for t in todo if t[0] not in done])), flush=True)
    for i, rep, th, kind in todo:
        if i in done: continue
        c = load_case(a.dam, a.scen); use_own_mesh(c); t0 = time.time()
        theta = {} if th is None else {'n': th['n']}                                     # the flood factor is applied in setup (above base flow)
        setup = None if th is None else setup_for(dam, th, a.scen, a.time_bias, never=(kind == 'never'), plan_trigger=(kind == 'plantrig'))
        try:
            run_own(c, a.dt, tmp, theta=theta, setup=setup); E = np.load(tmp); sf, prob = sanity(E)
            fired = np.isfinite(float(E['t_breach']))
            if kind != 'never' and not fired: prob = prob + ['breach did not start']
            if kind == 'never' and fired: prob = prob + ['breach started in a no-breach reference']
            n_ = min(c.ncell, len(E['vcell'])); ok_ = c.ok[:n_]; do_ = np.where(ok_, E['wmax'][:n_] - E['zmin'][:n_], 0.0)
            np.savez_compressed(fdir / ('run_%d.npz' % i), cls=np.where(ok_ & (do_ >= 0.05), cwc_class(do_, E['vcell'][:n_]), 0).astype(np.int8), wse=np.asarray(E['wmax'][:n_], np.float32),
                                vel=np.asarray(E['vcell'][:n_], np.float16), arr=np.asarray(E['arr_fine'][:n_], np.float32), wet_at_breach=np.asarray(E['wet_at_breach'][:n_], bool),
                                t_breach_h=float(E['t_breach']) / 3600.0)                                    # arrival every 60 s; no snapshots stored (audit 2026-12-05: 287 MB per Goma run)
            mf = fdir / 'mesh.npz'
            if not mf.exists(): m_ = c.mesh; np.savez_compressed(mf, xc=m_.xc[:n_], yc=m_.yc[:n_], area=m_.area[:n_], zmin=m_.cell_z[:n_, 0])
            sl = float(E['breach_start_level']); rec = dict(mode=str(E['breach_mode']), start_level=sl, res_level_max=float(E['res_level_max']), breach_width=float(E['breach_width']),
                                                         breach_tf_h=float(E['breach_tf_h']), Vw_at_start_Mm3=(dam.vw(sl) / 1e6 if np.isfinite(sl) else np.nan))
            row = dict(run=i, rep=rep, status='ok' if not prob else 'SANITY: ' + '; '.join(prob), **I, **{'th_' + k: v for k, v in (th or {}).items() if k != 'redraws'},
                       redraws=(th or {}).get('redraws', 0), **rec, **metrics(c, E), wall_s=time.time() - t0, **sf)
        except (SystemExit, Exception) as e:
            row = dict(run=i, rep=rep, status='FAILED: %s' % str(e)[:80], **I, **{'th_' + k: v for k, v in (th or {}).items() if k != 'redraws'}); print('run %d FAILED: %s' % (i, e), flush=True)
        new = not csv_.exists()
        with open(csv_, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, restval='', extrasaction='ignore'); new and w.writeheader(); w.writerow(row)
        tmp.unlink(missing_ok=True)
        if row['status'] == 'ok' or row['status'].startswith('SANITY'):
            print('run %d [%s]: %s at %.2f m, t %.2f h; width %.1f m tf %.2f h; Qp %.0f, H3+ %.0f ha' % (i, row['status'][:30], row.get('mode'), row.get('start_level', np.nan), row.get('breach_start_h', np.nan),
                  row.get('breach_width', np.nan), row.get('breach_tf_h', np.nan), row.get('Qp', np.nan), row.get('h3plus_ha', np.nan)), flush=True)


if __name__ == '__main__':
    main()
