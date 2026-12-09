"""Sanity checks on a finished run; read-only. Usage: sanity.py SPEC.json [RESULT_NAME]. Exit 0 only if every check passes.
Each check is something that was once wrong or could silently be (see docs/SANITY_CHECKS.md)."""
import sys, numpy as np
from spec_case import SpecCase
from case import RUNS
c = SpecCase(sys.argv[1]); c.use_own_mesh(); E = np.load(RUNS / ((sys.argv[2] if len(sys.argv) > 2 else c.key) + '.npz')); m = c.mesh
S = c.S; res = []
def chk(name, ok, detail): res.append(ok); print('%-4s %-34s %s' % ('ok' if ok else 'FAIL', name, detail))
o = np.asarray(S['outline'], float); outlets = c.outlets() if c.multi_outlet else [np.asarray(S['outlet'], float)]
from damastra.meshbuild import _closed
import pickle
P_ = pickle.loads((RUNS / (c.key + '_mesh.pkl')).read_bytes()); nd = np.asarray(P_['nd']); nd_line = np.asarray(P_.get('nd_line', np.zeros(len(nd), int)), int)
if len(nd):
    for li, outlet in enumerate(outlets):                               # each outlet line separately (a project can have several)
        sel = nd[nd_line == li]; tag = '' if len(outlets) == 1 else ' %d' % (li + 1); drawn = np.hypot(*np.diff(outlet, axis=0).T).sum()
        if not len(sel): chk('outlet%s exists' % tag, False, 'no outlet faces on line%s' % tag); continue
        from damastra.meshbuild import distance_to_line
        xy = np.column_stack([m.xc[m.fl[sel]], m.yc[m.fl[sel]]]); dist = distance_to_line(xy, outlet)[0]; L = float(m.flen[sel].sum())     # distance to the drawn polyline
        chk('outlet%s lies on the drawn line' % tag, dist.max() < 3 * float(S['cell']), 'max distance %.0f m' % dist.max())
        chk('outlet%s length ~ drawn line' % tag, 0.7 * drawn < L < 1.3 * drawn, 'flagged %.1f km, drawn %.1f km' % (L / 1e3, drawn / 1e3))
else: chk('outlet exists', False, 'no outlet faces')
vin, vout, vend = (float(E[k]) for k in ('vol_in', 'vol_out', 'vol_end'))
vinf = float(E['vol_inf']) if 'vol_inf' in E.files else 0.0                 # water lost to the ground (infiltration option)
vend -= float(E['vol_start']) if 'vol_start' in E.files else 0.0           # water present at the start (cells under the sea) is not flood water
chk('mass closes (domain)', abs(vin - vout - vend - vinf) < 0.005 * vin, 'in - out - end%s = %.2f Mm3 of %.0f' % (' - infiltrated (%.1f)' % (vinf / 1e6) if vinf else '', (vin - vout - vend - vinf) / 1e6, vin / 1e6))
R = S['reservoir']; zc, Vc = np.asarray(R['z'], float), np.asarray(R['V'], float); inv = float(S['breach']['invert'])
avail = np.interp(float(R['z0']), zc, Vc) - np.interp(inv, zc, Vc) + float(np.trapezoid(np.asarray(R['q'], float), np.asarray(R['t'], float)) if len(R.get('q', [])) > 1 else 0.0)
if S.get('fed_by'):                                                      # a dam in cascade: the area above fed its reservoir (that area's outflow, its vol_out)
    fed_ = float(np.load(RUNS / (S['fed_by'] + '.npz'))['vol_out']); avail += fed_; print('     (reservoir fed %.2f Mm3 by %s, the area above)' % (fed_ / 1e6, S['fed_by']))
chk('released volume within what the reservoir holds', 0 < vin <= 1.02 * avail, 'released %.1f of %.1f Mm3 above the breach invert (+ inflow) = %.0f %%' % (vin / 1e6, avail / 1e6, 100 * vin / max(avail, 1)))
real = m.area >= 1.0; dep = E['wmax'] - E['zmin']; wet = real & (dep > 0.05)
chk('plan area equals outline area', abs(m.area[real].sum() - 0.5 * abs(np.dot(_closed(o)[:-1, 0], _closed(o)[1:, 1]) - np.dot(_closed(o)[1:, 0], _closed(o)[:-1, 1]))) < 0.02 * m.area[real].sum(), 'mesh %.0f km2' % (m.area[real].sum() / 1e6))
NEVER = ('arr', 't_breach')                                              # NaN means 'never reached' / 'no breach' there by design; infinities still fail
FREE = ('arr_fine', 'breach_start_level', 'breach_width', 'breach_tf_h', 'res_level_max', 'breach_piping_level', 'breach_bottom')   # inf = never reached (60-s arrival); NaN = no breach (as ensemble.sanity, lock A9)
fin = {k: bool(np.isfinite(E[k]).all() if k not in NEVER else not np.isinf(E[k]).any()) for k in E.files if np.asarray(E[k]).dtype.kind == 'f' and k not in FREE}
chk('all saved arrays finite', all(fin.values()), 'non-finite: %s' % [k for k, v in fin.items() if not v] if not all(fin.values()) else '%d arrays' % len(fin))
chk('no negative depth', (dep[real] > -0.01).all(), 'max depth %.1f m' % dep[real].max())
if len(nd):
    owet = wet[m.fl[nd]].any()
    chk('water leaves only where the outlet is reached', (vout <= 0.01 * vin) or owet, 'out of domain %.1f Mm3, outlet cells wet: %s' % (vout / 1e6, owet))
chk('canyon flow of the order of the release', E['q_sec'][:, 0].max() > 0.3 * E['res_q'].max(), 'section peak %.0f vs release %.0f m3/s' % (E['q_sec'][:, 0].max(), E['res_q'].max()))
from edge_check import held_by_edge                                       # a closed edge holding the flood up (Jaspara-Mandava, 2026-12-04)
n_ = len(m.xc); lines_ = [np.asarray(S['breach']['line'], float)] + [np.asarray(v['line'], float) for v in S.get('bars', {}).values()] + c.sea_lines()
ed = held_by_edge(S['outline'], outlets, m.xc, m.yc, real[:n_], np.asarray(E['wmax'])[:n_], m.cell_z[:n_, 0], c.terrain_paths, float(S['cell']), lines=lines_, reservoir=S.get('reservoir_outline'))
lim = max(3 * float(S['cell']), 0.02 * ed['perimeter_m'])
chk('flood not held by the model edge', ed['length_m'] <= lim, '%.1f km of closed edge holds water above the ground outside (deepest %.1f m; allowed %.1f km): extend the model area or make that edge an outlet' % (ed['length_m'] / 1e3, ed['max_depth'], lim / 1e3)
    if ed['length_m'] > lim else '%.2f km of %.1f km of edge' % (ed['length_m'] / 1e3, ed['perimeter_m'] / 1e3))
print('ALL PASS' if all(res) else 'FAILED'); sys.exit(0 if all(res) else 1)
