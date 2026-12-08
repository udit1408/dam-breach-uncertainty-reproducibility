"""Maps and an animation of a finished DamAstra run, for reports and for the Mac app. SPDX-License-Identifier: AGPL-3.0-only. Copyright (C) 2026 MIR Lab, IIT Gandhinagar.
Usage: flood_maps.py CASE.json [--out DIR] [--no-animation] [--fps 6]
Writes, for case key K:
  K_map_depth.png/.pdf      maximum water depth          K_map_velocity.png/.pdf   maximum velocity
  K_map_hazard.png/.pdf     CWC hazard class              K_map_arrival.png/.pdf    when the water arrives (after the breach starts)
  K_flood.mp4               the flood spreading, from the run's snapshots (every 30 min by default; DAMASTRA_SNAP_MIN=5 for a smoother film)
  K_flood.gif               a small preview of the same
Every map: shaded terrain, the model area, the dam, named places, scale bar, north arrow, the coordinate system, and a legend that gives each
class in words with its area. Values are read on the terrain's own pixels: each pixel takes its model cell's water level and velocity and is
flooded where the cell holds water and the level is above the pixel's ground (as in the hazard scoring)."""
import sys, json, argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
INK, INK2 = '#141413', '#52514e'
CWC = ['#fde7a6', '#f9c36a', '#f2924a', '#de5a37', '#b42d3b', '#6f1a3c']        # H1-H6, one warm ramp (same as the app's hazard map)
DEPTH = ([0.05, 0.5, 1, 2, 5, np.inf], ['0.05 to 0.5 m', '0.5 to 1 m', '1 to 2 m', '2 to 5 m', 'over 5 m'], ['#c6dbef', '#9ecae1', '#6baed6', '#3182bd', '#08519c'])
SPEED = ([0, 0.5, 1, 2, 4, np.inf], ['below 0.5 m/s', '0.5 to 1 m/s', '1 to 2 m/s', '2 to 4 m/s', 'over 4 m/s'], ['#dadaeb', '#bcbddc', '#9e9ac8', '#756bb1', '#54278f'])
ARRIVE = ([0, 0.5, 1, 2, 4, 8, np.inf], ['within 30 min', '30 min to 1 h', '1 to 2 h', '2 to 4 h', '4 to 8 h', 'after 8 h'], ['#7f0000', '#b30000', '#d7301f', '#ef6548', '#fc8d59', '#fdd49e'])
ARRIVE_PRE = ([-np.inf] + ARRIVE[0], ['already wet before the breach (spillway or inflow)'] + ARRIVE[1], ['#9fb7c9'] + ARRIVE[2])      # flood scenarios: the spillway wets the valley first
SEA = '#c9dbe6'                                                                  # the sea: under water before the breach, not flood
HAZ = ([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], ['H1 (lowest)', 'H2', 'H3', 'H4', 'H5', 'H6 (highest)'], CWC)


def pixels(path):
    """The run on the terrain's pixels inside the model area: depth, velocity, CWC class, arrival, and the pixel -> cell map (for the animation)."""
    import rasterio
    from scipy.spatial import cKDTree
    from matplotlib.path import Path as MP
    from spec_case import SpecCase
    from case import RUNS as R
    from hazard import cwc_class
    c = SpecCase(str(path)); c.use_own_mesh(); m = c.mesh; E = np.load(R / (c.key + '.npz')); n = len(m.xc); ok = m.area[:n] >= 1.0
    sea0 = np.asarray(E['sea0'][:n], bool) if 'sea0' in E.files else np.zeros(n, bool)     # cells under the sea from the start: sea, not flood
    wet = ok & (E['wmax'][:n] - m.cell_z[:n, 0] > 0.05) & ~sea0
    ds = rasterio.open(c.terrain_paths[0]); outline = np.asarray(c.S['outline'], float); x0, y0 = outline.min(0); x1, y1 = outline.max(0)
    pad = 0.3 * max(x1 - x0, y1 - y0); b = ds.bounds                               # a margin of terrain around the model area, inside the DEM
    win = rasterio.windows.from_bounds(max(x0 - pad, b.left), max(y0 - pad, b.bottom), min(x1 + pad, b.right), min(y1 + pad, b.top), ds.transform).round_offsets().round_lengths()
    z = ds.read(1, window=win).astype(float); T = ds.window_transform(win)
    if ds.nodata is not None: z[z == ds.nodata] = np.nan
    J, I = np.meshgrid(np.arange(z.shape[1]), np.arange(z.shape[0])); X = T.c + (J + 0.5) * T.a; Y = T.f + (I + 0.5) * T.e
    inside = MP(outline).contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(z.shape) & np.isfinite(z)
    r = np.flatnonzero(ok); k = r[cKDTree(np.column_stack([m.xc, m.yc])[r]).query(np.column_stack([X.ravel(), Y.ravel()]))[1]].reshape(z.shape)
    d = np.where(inside & wet[k], E['wmax'][k] - z, 0.0); d = np.where(d >= 0.05, d, 0.0)
    v = np.where(d > 0, E['vcell'][k], np.nan)
    cls = np.where(d > 0, cwc_class(d, E['vcell'][k]), 0).astype(np.uint8)
    arr = np.where(d > 0, E['arr'][k], np.nan)
    return dict(c=c, E=E, z=z, T=T, crs=ds.crs, depth=d, vel=v, cls=cls, arr=arr, res=abs(T.a), k=k, inside=inside, zmin=m.cell_z[:n, 0], sea=inside & sea0[k], sea0=sea0)


def basemap(P):
    """Tinted hillshade of the terrain and the extents: the whole window, and a frame around the flood and the dam."""
    from matplotlib.colors import LightSource, LinearSegmentedColormap
    z = P['z']; lo, hi = np.nanpercentile(z, 1), np.nanpercentile(z, 99.5); zz = np.where(np.isfinite(z), z, lo)
    tint = LinearSegmentedColormap.from_list('t', ['#eef0ea', '#e2e0d2', '#d3c9b2', '#bfb197'])(np.clip((zz - lo) / max(hi - lo, 1e-6), 0, 1))[..., :3]
    base = np.clip(tint * (0.55 + 0.5 * LightSource(azdeg=315, altdeg=40).hillshade(zz, vert_exag=3, dx=P['res'], dy=P['res'])[..., None]), 0, 1)
    base[~np.isfinite(z)] = 1.0
    T = P['T']; full = (T.c, T.c + z.shape[1] * T.a, T.f + z.shape[0] * T.e, T.f); c = P['c']
    I, J = np.nonzero(P['depth'] > 0); xs = np.r_[T.c + (J + 0.5) * T.a, c.c0[0]]; ys = np.r_[T.f + (I + 0.5) * T.e, c.c0[1]]
    if len(I):
        mx, my = 0.08 * (xs.max() - xs.min()) + 800, 0.08 * (ys.max() - ys.min()) + 800
        ext = (max(full[0], xs.min() - mx), min(full[1], xs.max() + mx), max(full[2], ys.min() - my), min(full[3], ys.max() + my))
    else: ext = full
    W, H = ext[1] - ext[0], ext[3] - ext[2]
    if W < 0.6 * H:                                                     # narrow valley: widen the frame (terrain around it is read for this)
        cx = 0.5 * (ext[0] + ext[1]); w2 = 0.3 * H; ext = (max(full[0], cx - w2), min(full[1], cx + w2), ext[2], ext[3])
    if ext[3] - c.c0[1] < 0.06 * H: ext = (ext[0], ext[1], ext[2], min(full[3], c.c0[1] + 0.08 * H))     # room above the dam
    return base, full, ext


def decorate(ax, P, ext, crs_note=True):
    """Model area, dam, named places, scale bar, north arrow, coordinate system: the furniture every map shares."""
    import matplotlib.patheffects as pe
    from matplotlib.patches import Rectangle
    c = P['c']; W, H = ext[1] - ext[0], ext[3] - ext[2]; halo = [pe.withStroke(linewidth=2.4, foreground='white')]
    o = np.asarray(c.S['outline'], float); ax.plot(np.r_[o[:, 0], o[0, 0]], np.r_[o[:, 1], o[0, 1]], color=INK2, lw=0.7, ls=(0, (4, 3)))
    ax.plot(*c.c0, marker='^', ms=8, mfc=INK, mec='white', mew=0.9, zorder=6)
    I, J = np.nonzero(P['depth'] > 0); T = P['T']                       # 'Dam' goes on the side away from the flood (the reservoir side)
    u = (np.array([c.c0[0] - (T.c + (J.mean() + 0.5) * T.a), c.c0[1] - (T.f + (I.mean() + 0.5) * T.e)]) if len(I) else np.array([0.0, 1.0])); u = u / max(np.hypot(*u), 1e-9)
    lx, ly = c.c0[0] + 0.03 * W * u[0], c.c0[1] + 0.03 * H * u[1]
    t = ax.text(lx, ly, 'Dam', ha='left' if u[0] > 0.35 else 'right' if u[0] < -0.35 else 'center', va='bottom' if u[1] > 0.35 else 'top' if u[1] < -0.35 else 'center',
                fontsize=9, weight='bold', path_effects=halo, zorder=6); t._labels_line = 'any'
    for nm, i in zip(getattr(c, 'gauge_names', []) or [], getattr(c, 'pts', [])):
        x, y = c.xy[int(i)]
        if not (ext[0] < x < ext[1] and ext[2] < y < ext[3]): continue
        ax.plot(x, y, 's', ms=4.5, mfc='white', mec=INK, mew=0.8, zorder=6)
        lt = x > ext[0] + 0.5 * W
        t = ax.text(x + (-0.015 if lt else 0.015) * W, y, nm.split(' (')[0], fontsize=8.5, va='center', ha='right' if lt else 'left', path_effects=halo, zorder=6); t._labels_line = 'any'
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color(INK2); s_.set_linewidth(0.6)
    sb = next((v for v in (50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1) if v * 1000 <= W / 3), 0.1) * 1000; sx, sy, bh = ext[0] + 0.04 * W, ext[2] + 0.045 * H, 0.009 * H
    ax.add_patch(Rectangle((sx, sy), sb / 2, bh, fc=INK, ec=INK, lw=0.5, zorder=7)); ax.add_patch(Rectangle((sx + sb / 2, sy), sb / 2, bh, fc='white', ec=INK, lw=0.5, zorder=7))
    for xv, tx in ((sx, '0'), (sx + sb, '%g km' % (sb / 1000))):
        t = ax.text(xv, sy + bh + 0.012 * H, tx, ha='center', va='bottom', fontsize=8, path_effects=halo, zorder=7); t._labels_line = 'any'
    nx_, ny0 = ext[1] - 0.05 * W, ext[2] + 0.07 * H                    # north arrow bottom right, above the coordinate note
    ax.annotate('', xy=(nx_, ny0 + 0.07 * H), xytext=(nx_, ny0), arrowprops=dict(arrowstyle='-|>,head_width=0.35,head_length=0.6', lw=1.2, color=INK), zorder=7)
    t = ax.text(nx_, ny0 + 0.075 * H, 'N', ha='center', va='bottom', fontsize=9.5, weight='bold', path_effects=halo, zorder=7); t._labels_line = 'any'
    if crs_note and P.get('crs') is not None:
        t = ax.text(ext[1] - 0.015 * W, ext[2] + 0.015 * H, 'coordinates: %s' % P['crs'].to_string(), ha='right', va='bottom', fontsize=7, color=INK2, path_effects=halo, zorder=7); t._labels_line = 'any'


def breach_start_h(E):
    """Hours from the start of the run to the start of the breach (the run stores seconds), or None when it never started."""
    v = float(E['t_breach']); return v / 3600.0 if np.isfinite(v) else None


def labels_inside(fig, ax, name):
    """Every text drawn on the map lies inside the map frame (figcheck checks overlaps, not this)."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); bb = ax.get_window_extent(r); bad = []
    for t in ax.texts:
        if t.get_visible() and t.get_text().strip():
            e = t.get_window_extent(r)
            if e.x0 < bb.x0 - 1 or e.x1 > bb.x1 + 1 or e.y0 < bb.y0 - 1 or e.y1 > bb.y1 + 1: bad.append(t.get_text())
    for b in bad: print('FIGCHECK %s: label outside the map frame: %r' % (name, b))
    return len(bad)


def classes(a, spec):
    edges = np.asarray(spec[0], float); idx = np.digitize(a, edges) - 1; ok = np.isfinite(a) & (idx >= 0) & (idx < len(spec[1]))
    return np.where(ok, idx, -1)


def overlay(idx, colors):
    from matplotlib.colors import to_rgba
    rgba = np.zeros(idx.shape + (4,)); C = np.array([to_rgba(c_) for c_ in colors])
    m = idx >= 0; rgba[m] = C[idx[m]]; rgba[m, 3] = 0.9; return rgba


def map_figure(P, base, full, ext, idx, spec, title, legend_title, subtitle):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 9})
    W, H = ext[1] - ext[0], ext[3] - ext[2]; fw = 7.2; mh = fw * 0.98 * H / W
    if mh > 8.5: mh = 8.5; fw = max(5.8, mh * W / (0.98 * H))          # tall valleys: narrower page, map letterboxed if still too narrow
    import textwrap
    held = P.get('held') or {}
    if held.get('length_m', 0) > 0: subtitle += '. Red edge: %.1f km where the flood is held up by the edge of the model, not by the terrain; depths and hazard there are not real' % (held['length_m'] / 1e3)
    subtitle = textwrap.fill(subtitle, int(fw * 15)); nsub = subtitle.count('\n') + 1
    top = 0.42 + 0.155 * nsub; leg = 0.85 + 0.2 * ((len(spec[1]) + 2) // 3); fh = mh + top + leg     # header sized to the subtitle; legend: title + rows of three
    fig = plt.figure(figsize=(fw, fh), dpi=200)
    ax = fig.add_axes([0.01, leg / fh, 0.98, mh / fh]); ax.imshow(base, extent=full, interpolation='bilinear')
    if P['sea'].any(): ax.imshow(overlay(np.where(P['sea'], 0, -1), [SEA]), extent=full, interpolation='nearest')
    ax.imshow(overlay(idx, spec[2]), extent=full, interpolation='nearest')
    decorate(ax, P, ext)
    for pl, _ in held.get('stretches', []): ax.plot(pl[:, 0], pl[:, 1], color='#e41a1c', lw=3.2, solid_capstyle='butt', zorder=5)
    fig.text(0.01, 1 - 0.10 / fh, title, fontsize=11, weight='bold', va='top'); fig.text(0.01, 1 - 0.32 / fh, subtitle, fontsize=8, color=INK2, va='top', linespacing=1.1)
    A = P['res'] ** 2 / 1e4; area = [float((idx == i).sum() * A) for i in range(len(spec[1]))]
    hs = [Patch(fc=spec[2][i], ec='none', label='%s: %s ha' % (spec[1][i], '{:,.0f}'.format(area[i]))) for i in range(len(spec[1]))] + ([Patch(fc=SEA, ec='none', label='sea (below sea level at the start)')] if P['sea'].any() else [])
    fig.legend(handles=hs, loc='lower center',
               ncol=3, fontsize=8, frameon=False, title=legend_title, title_fontsize=8.5, bbox_to_anchor=(0.5, 0.12 / fh), handlelength=1.3, handletextpad=0.5, columnspacing=1.4)
    return fig


def maps(path, out):
    """The four maps of a run, as PNG and PDF. Returns the PNG paths."""
    import matplotlib.pyplot as plt
    from figcheck import check as figcheck
    P = pixels(path); base, full, ext = basemap(P); c = P['c']; E = P['E']; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    from edge_check import held_by_edge
    m = c.mesh; n_ = len(m.xc); outl = c.outlets() if c.multi_outlet else [np.asarray(c.S['outlet'], float)]
    lines_ = [np.asarray(c.S['breach']['line'], float)] + [np.asarray(v['line'], float) for v in c.S.get('bars', {}).values()] + c.sea_lines()
    P['held'] = held_by_edge(c.S['outline'], outl, m.xc, m.yc, m.area[:n_] >= 1.0, np.asarray(E['wmax'])[:n_], m.cell_z[:n_, 0], c.terrain_paths, float(c.S['cell']), lines=lines_, reservoir=c.S.get('reservoir_outline'))
    name = c.S.get('title') or c.name.replace('_', ' '); tb = breach_start_h(E)
    arr = P['arr'] - tb if tb is not None else P['arr']; files = []
    jobs = [('depth', classes(np.where(P['depth'] > 0, P['depth'], np.nan), DEPTH), DEPTH, 'Maximum water depth', 'Deepest water reached in each place (area in hectares)'),
            ('velocity', classes(P['vel'], SPEED), SPEED, 'Maximum flow velocity', 'Fastest flow reached in each place'),
            ('hazard', np.where(P['cls'] > 0, P['cls'].astype(int) - 1, -1), HAZ, 'Flood hazard class (CWC)', 'Hazard class from maximum depth and velocity, CWC bands H1 (lowest) to H6 (highest)'),
            ('arrival', classes(arr, ARRIVE_PRE if tb is not None and np.nanmin(arr) < 0 else ARRIVE), ARRIVE_PRE if tb is not None and np.nanmin(arr) < 0 else ARRIVE, 'When the water arrives', 'Time from %s until water first reaches each place (5 cm deep)' % ('the start of the breach' if tb is not None else 'the start of the run'))]
    for key, idx, spec, title, leg in jobs:
        fig = map_figure(P, base, full, ext, idx, spec, title, leg, '%s. Released %.1f million m³; peak breach outflow %s m³/s' % (
            name, float(E['vol_in']) / 1e6, '{:,.0f}'.format(float(np.nanmax(E['res_q'])))))
        figcheck(fig, '%s_map_%s' % (c.key, key)); labels_inside(fig, fig.axes[0], '%s_map_%s' % (c.key, key))
        f = out / ('%s_map_%s.png' % (c.key, key)); fig.savefig(f); fig.savefig(f.with_suffix('.pdf')); plt.close(fig); files.append(f)
    return files, P, (base, full, ext)


def animation(path, out, fps=6, P=None, bm=None, gif=True):
    """The flood spreading: water depth on the terrain at each snapshot, a clock, and the breach outflow with a moving marker."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.patches import Patch
    from matplotlib.animation import FFMpegWriter, PillowWriter
    P = P or pixels(path); base, full, ext = bm or basemap(P); c = P['c']; E = P['E']; out = Path(out)
    zs = E['z_snap']; ts = E['t_snap'] if 't_snap' in E.files and len(E['t_snap']) == len(zs) else 0.5 * (np.arange(len(zs)) + 1)
    if not len(zs): raise ValueError('the run saved no snapshots')
    tb = breach_start_h(E); k = P['k']; z = P['z']; ins = P['inside']; zmin = P['zmin']
    keep = np.arange(len(zs)) if tb is None else np.nonzero(ts >= tb - 1.0)[0]           # from an hour before the breach
    if len(keep) > 240: keep = keep[np.linspace(0, len(keep) - 1, 240).astype(int)]
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 9})
    import textwrap
    W, H = ext[1] - ext[0], ext[3] - ext[2]; fw = 7.2; mh = fw * 0.98 * H / W
    if mh > 7.0: mh = 7.0; fw = max(6.4, mh * W / (0.98 * H))           # tall valleys: narrower frame (map letterboxed if needed)
    name = c.S.get('title') or c.name.replace('_', ' '); title = textwrap.fill('The flood spreading: %s' % name, int(fw * 10.5)); nl = title.count('\n') + 1
    head = 0.12 + 0.21 * nl + 0.62; bot = 1.95; fh = mh + head + bot                # all in inches: title lines, subtitle, map, chart strip
    fig = plt.figure(figsize=(fw, fh), dpi=150)
    ax = fig.add_axes([0.01, bot / fh, 0.98, mh / fh]); ax.imshow(base, extent=full, interpolation='bilinear')
    if P['sea'].any(): ax.imshow(overlay(np.where(P['sea'], 0, -1), [SEA]), extent=full, interpolation='nearest')
    im = ax.imshow(np.zeros(z.shape + (4,)), extent=full, interpolation='nearest'); decorate(ax, P, ext)
    fig.text(0.12 / fw, 1 - 0.10 / fh, title, fontsize=11, weight='bold', va='top', linespacing=1.15)
    step_min = round(60 * float(np.median(np.diff(ts)))) if len(ts) > 1 else 30
    fig.text(0.12 / fw, 1 - (0.14 + 0.21 * nl) / fh, 'Water depth at each moment; the run saved the water every %d min' % step_min, fontsize=8.5, color=INK2, va='top')
    halo = [pe.withStroke(linewidth=3, foreground='white')]
    clock = fig.text(0.12 / fw, 1 - (head - 0.30) / fh, '', fontsize=11, weight='bold', color='#08519c', va='top')
    cw = 0.58 * fw - 1.0                                                       # chart: 1.0 in left margin for its labels, 0.6 in below for the time axis
    hx = fig.add_axes([1.0 / fw, 0.62 / fh, cw / fw, (bot - 0.95) / fh]); t = E['t_h']; q = E['res_q']; t0 = tb or 0.0
    hx.plot(t - t0, q, color='#2a78d6', lw=1.4); mk, = hx.plot([], [], 'o', color='#b42d3b', ms=6); vl = hx.axvline(0, color='#b42d3b', lw=0.8)
    hx.set_xlim((ts[keep[0]] - t0), (ts[keep[-1]] - t0)); hx.set_ylabel('breach outflow\n(m\u00b3/s)', fontsize=8)
    hx.set_xlabel('hours after the breach starts' if tb is not None else 'hours from the start of the run', fontsize=8)
    hx.tick_params(labelsize=7.5); hx.spines['top'].set_visible(False); hx.spines['right'].set_visible(False)
    fig.legend(handles=[Patch(fc=DEPTH[2][i], ec='none', label=DEPTH[1][i]) for i in range(len(DEPTH[1]))], loc='lower left', bbox_to_anchor=((1.25 + cw) / fw, 0.50 / fh), ncol=1, fontsize=7.5,
               frameon=False, title='water depth', title_fontsize=8, handlelength=1.2)
    def draw(j):
        i = keep[j]; zc = zs[i]; wetc = (zc - zmin > 0.05) & ~P['sea0']; d = np.where(ins & wetc[k], zc[k] - z, np.nan); d = np.where(d >= 0.05, d, np.nan)
        im.set_data(overlay(classes(d, DEPTH), DEPTH[2])); h = ts[i] - t0
        hh, mm = int(abs(h)), int(round(60 * (abs(h) - int(abs(h))))); hh, mm = (hh + 1, 0) if mm == 60 else (hh, mm)
        clock.set_text(('%d h %02d min after the breach starts' % (hh, mm) if h >= 0 else '%d h %02d min before the breach starts' % (hh, mm)) if tb is not None else '%d h %02d min into the run' % (hh, mm))
        qi = float(np.interp(ts[i], t, q)); mk.set_data([h], [qi]); vl.set_xdata([h, h])
    big = int(np.argmax([((zs[i][k] - z >= 0.05) & ins & ((zs[i] - zmin > 0.05) & ~P['sea0'])[k]).sum() for i in keep]))     # the moment the flood covers most ground
    draw(big)
    from figcheck import check as figcheck
    figcheck(fig, '%s_flood (largest extent)' % c.key); labels_inside(fig, ax, '%s_flood' % c.key)
    files = []; pf = out / ('%s_flood_peak.png' % c.key); fig.savefig(pf, dpi=200); files.append(pf)
    f = out / ('%s_flood.mp4' % c.key)
    try:
        wr = FFMpegWriter(fps=fps, bitrate=2400, codec='h264', extra_args=['-pix_fmt', 'yuv420p'])
        with wr.saving(fig, str(f), dpi=150):
            for j in range(len(keep)): draw(j); wr.grab_frame()
        files.append(f)
    except Exception as e: print('MP4 not written (%s); GIF only' % e)
    if gif:
        g = out / ('%s_flood.gif' % c.key); step = max(1, len(keep) // 60); wr = PillowWriter(fps=max(2, fps // 2))
        with wr.saving(fig, str(g), dpi=60):
            for j in range(0, len(keep), step): draw(j); wr.grab_frame()
            draw(len(keep) - 1); wr.grab_frame()
        files.append(g)
    plt.close(fig); return files


def make_all(path, out, anim=True, fps=6):
    files, P, bm = maps(path, out)
    if anim: files += animation(path, out, fps=fps, P=P, bm=bm)
    return files


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0]); a.add_argument('case'); a.add_argument('--out'); a.add_argument('--no-animation', action='store_true'); a.add_argument('--fps', type=int, default=6)
    A = a.parse_args()
    from case import RUNS
    for f in make_all(A.case, A.out or RUNS, anim=not A.no_animation, fps=A.fps): print('wrote', f)
