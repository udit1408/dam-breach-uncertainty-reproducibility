"""Score a DamAstra run against the accepted HEC-RAS result and draw the figures. Usage: score_case.py DAM
Figures in ~/DamAstra_runs/figures/DAM_{1_floodplain,2_stage,3_discharge,4_over_under}.png."""
import sys, numpy as np, h5py
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from damastra.em import row_interp
from case import Case, RUNS, OUT

c = Case(sys.argv[1]); match = '--physics' in sys.argv[2:]; key = c.key + ('_physics' if match else ''); E = np.load(RUNS / (key + '.npz')); m = c.mesh; n = c.ncell
if match: print('PHYSICS RULE run (not the HEC-RAS reading the programme uses)')
FIG = RUNS / 'figures'; FIG.mkdir(exist_ok=True)
zmin, hmax, ok, xy = c.zmin, c.hmax, c.ok, c.xy
zo = E['zmin'][:n] if 'own_mesh' in E and bool(E['own_mesh']) else zmin[:len(E['wmax'][:n])]
n = c.ncell = min(n, len(E['wmax'])); zmin, hmax, ok, xy, zo = zmin[:n], hmax[:n], ok[:n], xy[:n], zo[:n]; c.dist = c.dist[:n]
w = E['wmax'][:n]; dh = np.where(ok, hmax - zmin, 0.0); do = np.where(ok, w - zo, 0.0); e = w - hmax
H = dh >= 0.05; O = do >= 0.05; both = H & O; x = e[both]
hec_wall = c.f['Results/Unsteady/Summary'].attrs['Computation Time Total'].decode(); h_, mi, se = (int(v) for v in hec_wall.split(':')); hec_s = 3600 * h_ + 60 * mi + se
csi = both.sum() / (H | O).sum()
print('== %s: %d cells; HEC-RAS %d s, ours %.0f s (last pass), dt %.0f s' % (c.name, n, hec_s, E['wall'], E['dt']))
print('maximum level: wet HEC %d ours %d  CSI %.3f | mean %+.3f MAE %.3f RMSE %.3f m | within 0.1/0.25/0.5 m %.0f/%.0f/%.0f %%' % (
    H.sum(), O.sum(), csi, x.mean(), np.abs(x).mean(), np.sqrt((x ** 2).mean()), *(100 * (np.abs(x) <= v).mean() for v in (.1, .25, .5))))
over, under, honly, oonly = both & (e > .25), both & (e < -.25), H & ~O, O & ~H
print('cells: over >0.25 m %d, under >0.25 m %d, HEC only %d, ours only %d' % (over.sum(), under.sum(), honly.sum(), oonly.sum()))
bal = E['vol_in'] - E['vol_out'] - E['vol_end']
print('our water balance: in %.2f, out %.2f, held %.3f Mm3, unaccounted %.3f Mm3' % (E['vol_in'] / 1e6, E['vol_out'] / 1e6, E['vol_end'] / 1e6, bal / 1e6))
ws = c.u['2D Flow Areas/%s/Water Surface' % c.area_name][:][:, :n]; th = c.th; hs = ws[:, c.pts]
def at_hec_times(v):
    """Our 5-min series at HEC's 30-min output instants (HEC's series are instantaneous samples, so peaks are compared sample for sample)."""
    i = np.round(th[1:] * 12).astype(int) - 1; return np.concatenate([v[:1], v[i]])
ow = np.stack([at_hec_times(E['wse_pts'][:, k]) for k in range(4)], axis=1); ow[0] = hs[0]
print('stage cells (distance km, HEC max depth m): maximum level diff over all time steps | at the 30-min instants: peak diff, peak-time diff (h)')
for k in range(4):
    print('  P%d %.1f km depth %.2f: %+.2f m | %+.2f m  %+.2f h' % (k + 1, c.pt_km[k], dh[c.pts[k]], e[c.pts[k]], ow[:, k].max() - hs[:, k].max(), th[ow[:, k].argmax()] - th[hs[:, k].argmax()]))
# HEC section flows by mass balance, 30-min means
tb, vbal = c.reservoir_balance(); dt = np.diff(tb); tm = 0.5 * (tb[1:] + tb[:-1]) / 3600.0
vbar = np.zeros(len(dt))
if c.bars: vbar = np.diff(np.interp(tb, np.concatenate([[0.0], E['t_h'] * 3600.0]), np.concatenate([[0.0], E['bar_cum']])))
hq = np.full((len(dt), 3), np.nan); br = c.cells[c.breach]; share = np.abs(c.flow[c.breach]).sum(axis=0); nt = len(tb)
for k, d in enumerate(c.sec_km):
    inside = (c.dist < d) & ok
    if share[~inside[br]].sum() / share.sum() > 0.005: continue
    nbar_in = sum(int(inside[c.cells[b]].sum()) for b in c.bars); nbar = sum(c.cells[b].size for b in c.bars)
    if nbar_in not in (0, nbar): continue
    V = np.zeros(nt)
    for i in np.nonzero(inside)[0]: V += row_interp(np.maximum(ws[:, i], m.cell_z[i, 0]), np.repeat(m.cell_z[i:i + 1], nt, 0), np.repeat(m.cell_vol[i:i + 1], nt, 0))
    hq[:, k] = (vbal - (vbar if (c.bars and not nbar_in) else 0.0) - np.diff(V)) / dt
ed = np.arange(0.0, tb[-1] / 3600.0 + 1e-6, 0.5)                    # compare on 30-min windows whatever HEC's output interval
hq30 = np.full((len(ed) - 1, 3), np.nan)
for k in range(3):
    if np.isfinite(hq[:, k]).all():
        cum = np.concatenate([[0.0], np.cumsum(hq[:, k] * dt)]); hq30[:, k] = np.diff(np.interp(ed * 3600.0, tb, cum)) / 1800.0
hq = hq30; tm = 0.5 * (ed[1:] + ed[:-1])
# ours on the same footing: interval means from the time integral of the saved 5-min section flows (trapezoid from zero at t = 0), not the mean of the
# samples that fall in the window (that shifted a sharp peak into the earlier window and overstated it; found by the Codex review, 2026-12-01)
_t = np.concatenate([[0.0], E['t_h']]) * 3600.0; _q = np.vstack([np.zeros((1, E['q_sec'].shape[1])), E['q_sec']])
_cum = np.vstack([np.zeros((1, _q.shape[1])), np.cumsum(0.5 * (_q[1:] + _q[:-1]) * np.diff(_t)[:, None], axis=0)])
oq = np.column_stack([np.diff(np.interp(ed * 3600.0, _t, _cum[:, k])) / 1800.0 for k in range(_q.shape[1])])
print('section flows (30-min means): peak difference, peak-time difference')
for k in range(3):
    if np.isfinite(hq[:, k]).all():
        print('  %g km: HEC %.0f ours %.0f m3/s (%+.1f %%)  %+.2f h' % (c.sec_km[k], hq[:, k].max(), oq[:, k].max(), 100 * (oq[:, k].max() / hq[:, k].max() - 1), tm[oq[:, k].argmax()] - tm[hq[:, k].argmax()]))
hb = c.u['Boundary Conditions/BC Line 1'][:, 1].astype(float)
oqb = at_hec_times(E['q_bc']); oqb[0] = hb[0]
# HEC-RAS's volume out of the valley from its water balance (reservoir release - change of water held), not from its 30-min boundary samples
_b = m.cell_z[:n, 0]; _held = lambda j: float(row_interp(np.maximum(np.where(np.isfinite(ws[j, :n]), ws[j, :n], _b), _b)[ok], m.cell_z[:n][ok], m.cell_vol[:n][ok]).sum())
hvol = (vbal.sum() - (_held(-1) - _held(0))) / 1e6
print('boundary outflow: peak at the 30-min instants HEC %.0f ours %.0f m3/s (%+.1f %%); volume HEC %.2f (water balance; %.2f from its 30-min samples) ours %.2f Mm3' % (hb.max(), oqb.max(), 100 * (oqb.max() / hb.max() - 1), hvol, np.trapezoid(hb, c.ts) / 1e6, E['vol_out'] / 1e6))

title = '%s, design flood with piping breach (S_EG_03), 72 h' % c.name
wet = H | O; x0, y0 = xy[wet].min(axis=0) - 500; x1, y1 = xy[wet].max(axis=0) + 500
def frame(a):
    a.set_xlim(x0, x1); a.set_ylim(y0, y1); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([]); a.plot(*c.c0, marker='*', color='green', ms=13, zorder=5)
def dots(a, sel, **kw): return a.scatter(xy[sel, 0], xy[sel, 1], s=2.4, marker='s', linewidths=0, **kw)
fig, ax = plt.subplots(1, 3, figsize=(18, 7.6)); nrm = Normalize(0, max(4.0, np.quantile(dh[H], 0.98)))
for a, v, sel, ttl in ((ax[0], dh, H, 'HEC-RAS (accepted run, %d s)' % hec_s), (ax[1], do, O, 'DamAstra, Mac GPU (%.0f s)' % E['wall'])):
    sc = dots(a, sel, c=v[sel], cmap='viridis_r', norm=nrm); a.set_title('%s\nmaximum depth, %d wet cells' % (ttl, sel.sum()), fontsize=10); frame(a)
plt.colorbar(sc, ax=ax[:2], shrink=0.7, label='maximum depth (m)')
sc = dots(ax[2], both, c=e[both], cmap='RdBu_r', norm=Normalize(-1, 1)); dots(ax[2], honly, c='k', label='wet in HEC only (%d)' % honly.sum()); dots(ax[2], oonly, c='orange', label='wet in DamAstra only (%d)' % oonly.sum())
ax[2].set_title('Difference in maximum depth (DamAstra - HEC-RAS)\nCSI %.3f, MAE %.2f m, %.0f %% within 0.25 m' % (csi, np.abs(x).mean(), 100 * (np.abs(x) <= .25).mean()), fontsize=10); ax[2].legend(loc='lower left', fontsize=8, markerscale=3); frame(ax[2])
plt.colorbar(sc, ax=ax[2], shrink=0.7, label='depth difference (m)'); fig.suptitle(title + '  (green star = breach)'); fig.savefig(FIG / (key + '_1_floodplain.png'), dpi=130, bbox_inches='tight'); plt.close(fig)
fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
for k, a in enumerate(ax.ravel()):
    a.plot(th, hs[:, k], 'k-', lw=2, label='HEC-RAS'); a.plot(E['t_h'], E['wse_pts'][:, k], 'C3--', label='DamAstra'); a.set_title('P%d: %.1f km from the breach' % (k + 1, c.pt_km[k]), fontsize=10); a.grid(alpha=.3); a.set_xlim(0, 40); a.set_ylabel('water level (m)')
ax[0, 0].legend(); fig.suptitle(title + ': water levels'); fig.savefig(FIG / (key + '_2_stage.png'), dpi=130, bbox_inches='tight'); plt.close(fig)
fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))
for k in range(3):
    ax[k].plot(tm, hq[:, k], 'k-', lw=2, label='HEC-RAS (mass balance)'); ax[k].plot(E['t_h'], E['q_sec'][:, k], 'C3--', label='DamAstra'); ax[k].set_title('Flow out of cells within %g km' % c.sec_km[k], fontsize=10)
ax[3].plot(th, hb, 'k-', lw=2, label='HEC-RAS'); ax[3].plot(E['t_h'], E['q_bc'], 'C3--', label='DamAstra'); ax[3].set_title('Downstream boundary outflow', fontsize=10)
for a in ax: a.grid(alpha=.3); a.set_xlim(0, 40); a.set_xlabel('hours'); a.set_ylabel('m3/s'); a.legend(fontsize=8)
fig.suptitle(title + ': discharges'); fig.savefig(FIG / (key + '_3_discharge.png'), dpi=130, bbox_inches='tight'); plt.close(fig)
fig, a = plt.subplots(figsize=(8, 11)); dots(a, wet, c='0.85')
for sel, col, lab in ((over, 'red', 'over >0.25 m'), (under, 'blue', 'under >0.25 m'), (honly, 'black', 'HEC only'), (oonly, 'orange', 'ours only')):
    a.scatter(xy[sel, 0], xy[sel, 1], s=7, c=col, marker='s', linewidths=0, label='%s (%d)' % (lab, sel.sum()))
frame(a); a.legend(loc='lower left'); a.set_title(c.name + ': where DamAstra differs (maximum level)'); fig.savefig(FIG / (key + '_4_over_under.png'), dpi=130, bbox_inches='tight'); plt.close(fig)
