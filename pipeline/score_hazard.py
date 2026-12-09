"""Compare velocity, depth x velocity, arrival time and CWC hazard class with the accepted HEC-RAS result (see hazard.py). Usage: score_hazard.py DAM [--physics]
Figures ~/DamAstra_runs/figures/DAM_5_hazard.png and DAM_6_hazard_class.png."""
import sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, ListedColormap, BoundaryNorm
from case import Case, RUNS
from hazard import hec_hazard, cwc_class, hec_face_velocity

c = Case(sys.argv[1]); match = '--physics' in sys.argv[2:]; key = c.key + ('_physics' if match else ''); E = np.load(RUNS / (key + '.npz'))
vface_h = hec_face_velocity(c); H = hec_hazard(c); n = min(c.ncell, len(E['vmax']))
ok, xy = c.ok[:n], c.xy[:n]
dh = np.where(ok, c.hmax[:n] - c.zmin[:n], 0.0); do = np.where(ok, E['wmax'][:n] - E['zmin'][:n], 0.0)
vh, vo = H.vmax[:n], E['vmax'][:n]; qh, qo = H.dvmax[:n], E['dvmax'][:n]; ah, ao = H.arr[:n], E['arr'][:n]
both = ok & (dh >= 0.05) & (do >= 0.05); iv = float(np.median(np.diff(c.th))) * 60.0
print('== %s%s: %d cells flooded in both; compared at HEC-RAS output instants, every %.0f min' % (c.name, ' (physics rule)' if match else '', both.sum(), iv))


def line(name, a, b, tol, unit):
    e = (b - a)[both]; r = np.corrcoef(a[both], b[both])[0, 1]
    print('%-22s HEC mean %.3f ours %.3f | bias %+.3f MAE %.3f %s, r %.3f, within %g: %.0f %%' % (name, a[both].mean(), b[both].mean(), e.mean(), np.abs(e).mean(), unit, r, tol, 100 * (np.abs(e) <= tol).mean()))


line('maximum velocity', vh, vo, 0.2, 'm/s'); line('maximum depth x vel.', qh, qo, 0.2, 'm2/s')
a = both & np.isfinite(ah) & np.isfinite(ao); d = (ao - ah)[a] * 60.0
print('arrival time: median %+.0f min, mean |diff| %.0f min, within one HEC interval %.0f %%, within 30 min %.0f %%' % (
    np.median(d), np.abs(d).mean(), 100 * (np.abs(d) <= iv + 1e-6).mean(), 100 * (np.abs(d) <= 30 + 1e-6).mean()))

x0, y0 = xy[both].min(axis=0) - 500; x1, y1 = xy[both].max(axis=0) + 500
fig, ax = plt.subplots(1, 4, figsize=(23, 7.5))
darr = np.where(a, (ao - ah) * 60.0, 0.0)
for p, (val, cmap, nrm, ttl, lab) in zip(ax, ((vh, 'viridis_r', Normalize(0, np.quantile(vh[both], 0.98)), 'HEC-RAS maximum velocity', 'm/s'),
        (vo - vh, 'RdBu_r', Normalize(-0.5, 0.5), 'velocity: DamAstra - HEC-RAS', 'm/s'), (qo - qh, 'RdBu_r', Normalize(-0.5, 0.5), 'depth x velocity: DamAstra - HEC-RAS', 'm2/s'),
        (darr, 'RdBu_r', Normalize(-60, 60), 'arrival time: DamAstra - HEC-RAS', 'minutes (red = later)'))):
    sc = p.scatter(xy[both, 0], xy[both, 1], c=val[both], cmap=cmap, norm=nrm, s=2.4, marker='s', linewidths=0)
    p.set_xlim(x0, x1); p.set_ylim(y0, y1); p.set_aspect('equal'); p.set_xticks([]); p.set_yticks([]); p.plot(*c.c0, marker='*', color='green', ms=13)
    p.set_title(ttl, fontsize=10); plt.colorbar(sc, ax=p, shrink=0.7, label=lab)
fig.suptitle('%s%s: velocity and arrival (cells flooded in both)' % (c.name, ' (physics rule)' if match else ''))
fig.savefig(RUNS / 'figures' / (key + '_5_hazard.png'), dpi=130, bbox_inches='tight'); plt.close(fig)

# CWC hazard class H1..H6, the classification the reports use: maximum depth with maximum face velocity, same rule for both
hc = np.where(ok, cwc_class(dh, vface_h[:n]), 0); oc = np.where(ok, cwc_class(do, E['vcell'][:n]), 0)
area = c.geom['Cells Surface Area'][:n].astype(float) / 1e4
w = (hc > 0) & (oc > 0); step = np.abs(hc - oc)
print('CWC class, cells flooded in both (%d): same class %.1f %%, within one class %.1f %%; higher in ours %.1f %%, lower %.1f %%; H3+ yes/no agrees %.1f %%' % (
    w.sum(), 100 * (step[w] == 0).mean(), 100 * (step[w] <= 1).mean(), 100 * (oc > hc)[w].mean(), 100 * (oc < hc)[w].mean(), 100 * ((hc >= 3) == (oc >= 3))[w].mean()))
U = (hc > 0) | (oc > 0); aU = area[U].sum(); H3h, H3o = (hc >= 3), (oc >= 3); i3 = area[H3h & H3o].sum()
print('UNION (area-weighted, flooded in either; dry counts as H0): same class %.1f %%, within one %.1f %% | H3+ precision %.1f %%, recall %.1f %%, IoU %.1f %%, area bias %+.1f %% | missed flood %.1f %%, extra flood %.1f %%' % (
    100 * area[U & (hc == oc)].sum() / aU, 100 * area[U & (np.abs(hc - oc) <= 1)].sum() / aU, 100 * i3 / max(area[H3o].sum(), 1e-9), 100 * i3 / max(area[H3h].sum(), 1e-9),
    100 * i3 / max(area[H3h | H3o].sum(), 1e-9), 100 * (area[H3o].sum() / max(area[H3h].sum(), 1e-9) - 1), 100 * area[(hc > 0) & (oc == 0)].sum() / aU, 100 * area[(oc > 0) & (hc == 0)].sum() / aU))
print('area-weighted confusion (ha), rows HEC-RAS H0..H6, columns DamAstra H0..H6 (flooded in either):')
for i in range(7): print('  H%d ' % i + ''.join('%8.1f' % area[U & (hc == i) & (oc == j)].sum() for j in range(7)))
print('area by class (ha)      ' + ''.join('     H%d' % k for k in range(1, 7)))
for lab, k_ in (('HEC-RAS', hc), ('DamAstra', oc)):
    print('  %-20s' % lab + ''.join('%7.0f' % area[k_ == k].sum() for k in range(1, 7)))
cmap = ListedColormap(['#9ec9e8', '#4f9fd0', '#7fbf5b', '#f2d03b', '#ee8a2e', '#c0262c']); nrm = BoundaryNorm(np.arange(0.5, 7), 6)
fig, ax = plt.subplots(1, 3, figsize=(18, 7.5))
for p_, (val, mask, cm, nm, ttl) in zip(ax, ((hc, hc > 0, cmap, nrm, 'HEC-RAS: CWC hazard class'), (oc, oc > 0, cmap, nrm, 'DamAstra: CWC hazard class'),
        (oc - hc, w, 'RdBu_r', Normalize(-2, 2), 'class difference (flooded in both)'))):
    sc = p_.scatter(xy[mask, 0], xy[mask, 1], c=val[mask], cmap=cm, norm=nm, s=2.4, marker='s', linewidths=0)
    p_.set_xlim(x0, x1); p_.set_ylim(y0, y1); p_.set_aspect('equal'); p_.set_xticks([]); p_.set_yticks([]); p_.plot(*c.c0, marker='*', color='black', ms=11)
    p_.set_title(ttl, fontsize=10); plt.colorbar(sc, ax=p_, shrink=0.7)
fig.suptitle('%s%s' % (c.name, ' (physics rule)' if match else ''))
fig.savefig(RUNS / 'figures' / (key + '_6_hazard_class.png'), dpi=130, bbox_inches='tight'); plt.close(fig)
