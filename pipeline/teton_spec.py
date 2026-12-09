"""Teton Dam (1976) as a DamAstra spec (cases/spec_case.py). Every input carries its source in the 'provenance' list of the spec; nothing is tuned to the observations.
Usage: teton_spec.py [--cell 90] [--volume dem|reclamation2000] [--side 1.0]  -> ~/DamAstra_runs/teton/teton_<cell>m_<volume>.json
Observations used only to compare afterwards (docs/TETON_PLAN.md): arrival times and depths of Spero et al. (2022) Table 2 (Reclamation 1976; USGS 1976)."""
import json, argparse, pathlib, numpy as np
D = pathlib.Path.home() / 'DamAstra_runs/teton'
ap = argparse.ArgumentParser(); ap.add_argument('--cell', type=float, default=90.0); ap.add_argument('--volume', default='dem', choices=['dem', 'reclamation2000'])
ap.add_argument('--side', type=float, default=1.0); ap.add_argument('--hours', type=float, default=8.0); ap.add_argument('--manning', type=float, default=0.06); ap.add_argument('--smooth', action='store_true'); ap.add_argument('--canyon-n', type=float, default=0.0); ap.add_argument('--east', type=float, default=462000.0); ap.add_argument('--west', type=float, default=430000.0); ap.add_argument('--south', type=float, default=4846000.0); ap.add_argument('--north', type=float, default=4868000.0); a = ap.parse_args()
A = json.load(open(D / 'axis.json')); x0, y0 = A['x0'], A['y0']; ax = np.array(A['trend']); pp = np.array(A['perp'])        # ax: downstream direction, pp: along the dam axis
site = np.array([x0, y0]); crest_len = 914.4; stn_breach = 284.0                                                          # paper: crest length 914.4 m, breach centre station 284 m
left = site - 434.0 * pp; right = left + crest_len * pp                                                                    # left end placed so the DEM notch (min 1549 m) is at station 284
line = np.array([left, right])
# 2D area: the downstream side of the dam axis, inside a box that holds the canyon, canyon mouth, Wilford, Sugar City, Rexburg and some plain beyond
box = np.array([[a.west, a.south], [a.east, a.south], [a.east, a.north], [a.west, a.north]], float); n = ax
# the reservoir side is cut out only near the dam (|t| < 2500 m along the axis, upstream of it): cutting by the whole extended axis line truncated the flood, which curves back
# across that line near Teton Canyon. Outline: BL, BR, where the SE wing leaves the box, SE wing end, NW wing end, where the NW wing leaves the box, TL.
ca = 0.5 * (left + right); up_dir = -ax
def exit_pt(p0):                                                                                                            # ray from p0 along up_dir to the box boundary
    lo_, hi_ = box.min(axis=0), box.max(axis=0); tt = np.inf
    for k in (0, 1):
        t_ = ((hi_[k] if up_dir[k] > 0 else lo_[k]) - p0[k]) / up_dir[k]; tt = min(tt, t_)
    return p0 + tt * up_dir
A2, B2 = ca - 2500.0 * pp, ca + 2500.0 * pp; E_A, E_B = exit_pt(A2), exit_pt(B2)
verts = [box[0], box[1]] + ([box[2]] if abs(E_B[1] - box[2][1]) < 1e-6 else []) + [E_B, B2, A2, E_A] + ([box[2]] if False else []) + [box[3]]
outline = np.array(verts + [verts[0]])      # closed: an open outline lost its closing edge and put the outlet on the wrong boundary (2026-12-03)
# outlet line: the western box edge (x = 430000) inside the outline
yy = outline[(np.abs(outline[:, 0] - a.west) < 1)][:, 1]; outlet = np.array([[a.west, yy.min()], [a.west, yy.max()]])
# reservoir stage-volume curve from the terrain upstream of the axis (computed in the exploration step; see reservoir_curve_dem.json), 1550-1626 m
cv = json.load(open(D / 'reservoir_curve_dem.json')); z = [c[0] for c in cv if c[0] <= 1626]; V = [c[1] for c in cv if c[0] <= 1626]
z = [1549.0] + z; V = [0.0] + V
scale = 1.0 if a.volume == 'dem' else 2.89e8 / float(np.interp(1617.0, z, V)); V = [v * scale for v in V]
GAUGES = {'Teton Canyon (4 km)': [43.9341, -111.5939], 'Teton Canyon Mouth (8 km)': [43.9338, -111.6664], 'Wilford (13.5 km)': [43.9144, -111.6721], 'Sugar City (19.8 km)': [43.8633, -111.7601], 'Rexburg (24.6 km)': [43.8231, -111.7923]}   # Spero et al. Table 3 (lat, lon columns swapped in the table)
S = dict(gauges=GAUGES, name='teton_%dm_%s' % (a.cell, a.volume) + ('' if a.manning == 0.06 else '_n%g' % a.manning) + ('_smooth' if a.smooth else '') + ('_cn%g' % a.canyon_n if a.canyon_n else '') + ('_big' if (a.west, a.south, a.north, a.east) != (430000.0, 4846000.0, 4868000.0, 462000.0) else ''), terrain=[str(D / 'teton_30m_utm12.tif')], cell=a.cell, outline=outline.tolist(), outlet=outlet.tolist(), slope=0.0017,
         manning=(a.manning if not a.canyon_n else dict(raster=str(D / 'teton_canyon_zone.tif'), table={'0': a.manning, '1': a.canyon_n}, default=a.manning)), duration_h=a.hours, out_min=5.0,
         reservoir=dict(z=z, V=V, t=[0.0, a.hours * 3600.0], q=[0.0, 0.0], z0=1617.0),
         breach=dict(line=line.tolist(), station=stn_breach, width=55.0, invert=1549.0, side=a.side, piping_coef=0.5, piping_level=1597.0, formation_h=1.0, weir_coef=1.44, smooth_bottom=a.smooth, trigger=1617.0,
                     top=1626.0, from_top=False, crest=dict(station=[0.0, crest_len], elevation=[1626.0, 1626.0], coef=1.44, design_head=None)),
         bars={}, provenance=[
    'terrain: Spero et al. 2022 repository, TetonDamLatLong.topo (USGS), metres, north-up (checked: Rexburg 1486 m, canyon floor at dam 1534-1549 m, abutments ~1630 m), reprojected to UTM 12N (EPSG:32612) 30 m',
    'dam site 43.90964 N 111.53912 W (NAD83), TopoQuest / Wikipedia; axis across the canyon perpendicular to the canyon trend (PCA of ground < 1580 m within 1.5 km)',
    'crest length 914.4 m, crest elevation 1626 m, breach centre station 284 m, final bottom 1549 m, bottom width 55 m, piping coefficient 0.5, piping elevation 1597 m, reservoir 1617 m, Manning 0.06: Spero et al. 2022',
    'breach formation 1 h (11:00-11:57 on 5 June 1976, Reclamation 1976 via Spero); t = 0 is 11:00; breach weir coefficient 1.44 = HEC-RAS default (not stated in the paper)',
    'breach side slope: not stated; default 1H:1V, to be varied (--side)',
    'reservoir curve: terrain upstream of the axis (connected, < level); volume at 1617 m %.3e m3 (documents: 2.89e8 Reclamation 2000, 3.05-3.08e8); scale %.3f applied' % (float(np.interp(1617.0, z, V)), scale),
    'inflow 0 (not stated); outlet normal-depth slope 0.0017 (mean ground fall over 3 km to 6 km on the plain west of Sugar City, from the terrain), 2D area = box minus the reservoir side within 2.5 km of the axis'])
out = D / (S['name'] + '.json'); out.write_text(json.dumps(S)); print('wrote', out, 'outline area %.0f km2' % (0.5 * abs(np.dot(outline[:, 0], np.roll(outline[:, 1], -1)) - np.dot(outline[:, 1], np.roll(outline[:, 0], -1))) / 1e6),
                                                       'cells ~ %d' % (0.5 * abs(np.dot(outline[:, 0], np.roll(outline[:, 1], -1)) - np.dot(outline[:, 1], np.roll(outline[:, 0], -1))) / a.cell ** 2))
