"""Run a dam-break case on the Metal (MLX) explicit stepper with the same settings for every dam. Default: DamAstra's own reservoir and breach (run_own).
With --hec-breach: dry start from HEC-RAS's initial state, HEC's breach flows scaled per output interval to the reservoir's own water balance, and any connection without breach computed as a
two-way weir (that needs a first pass to know its volume). Usage: run_case.py DAM [--dt 3] [--hec-mesh] [--hec-breach]; by default both the mesh and the breach are our own. Writes ~/DamAstra_runs/DAM.npz (and DAM_bars.npz)."""
import argparse, os, time, numpy as np, mlx.core as mx
from damastra.em import row_interp
from damastra.em.solver_mlx import EMStepperMLX
from damastra.em.weir import weir_exchange
from case import Case, RUNS, breach_inputs
from hazard import Hazard, cell_face_max
TW_EVERY = int(os.environ.get('DAMASTRA_TW_EVERY', '5'))                 # steps between readings of the tail water behind the breach
SNAP_S = 60.0 * float(os.environ.get('DAMASTRA_SNAP_MIN', '30'))              # s between whole-field snapshots (maps, animation); a multiple of the 5-min output interval
TW_TAU = float(os.environ.get('DAMASTRA_TW_TAU', '60'))                  # s; > 0: the breach sees the tail water relaxed toward the reading over this time (0: as read). 60 s adopted 2026-12-04 (Udit): the 5-step lag on the steep submergence curve switched the breach flow on and off


def run(c, dt_s, bars_from=None, balance=True, out=None, shape='through', h_dry=0.001):
    """One pass. bars_from: npz of the weir-only pass (gives the volume through the connections without breach)."""
    m, u, ths = c.mesh, c.u, c.ts
    st = EMStepperMLX(m, normal_depth_faces=c.nd, normal_depth_slope=c.slope, h_dry=h_dry)
    wse = u['2D Flow Areas/%s/Water Surface' % c.area_name]; fvel = u['2D Flow Areas/%s/Face Velocity' % c.area_name]
    z0 = np.maximum(wse[0][:m.nc].astype(float), m.cell_z[:, 0]); u0 = fvel[0].astype(float)[m.face_id] * m.face_sign; u0[m.fr < 0] = 0
    br_cells, br_flow = c.cells[c.breach], c.flow[c.breach]; nbr = br_cells.size
    bar_cells = np.concatenate([c.cells[b] for b in c.bars]) if c.bars else np.zeros(0, int); nbar = bar_cells.size
    tb, vbal = c.reservoir_balance()
    qbr = br_flow.sum(axis=1); vbr = 0.5 * (qbr[1:] + qbr[:-1]) * np.diff(tb); live = vbr > 1e4
    vbar = np.zeros(len(vbr))
    if bars_from is not None:
        G = np.load(bars_from); vbar = np.diff(np.interp(tb, np.concatenate([[0.0], G['t_h'] * 3600.0]), np.concatenate([[0.0], G['bar_cum']])))
    bfac = np.ones(len(vbr)); use_balance = balance and (bars_from is not None or not c.bars)
    if use_balance:
        bfac[live] = np.clip((vbal[live] - vbar[live]) / vbr[live], 0.0, 2.0)
        print('breach volume Mm3: samples %.2f, used %.2f (factor %.2f-%.2f over %d intervals); balance in intervals without breach samples %.2f' % (
            vbr.sum() / 1e6, (vbr * bfac).sum() / 1e6, bfac[live].min(), bfac[live].max(), live.sum(), vbal[~live].sum() / 1e6))
    t_onset = tb[np.argmax(live)]
    # Shape inside an interval: HEC's sampled flows are its true values AT the output times, so keep them and bend only the middle,
    # q(s) = linear(s) + bend * 4 s (1 - s), with the bend giving the interval volume. Where that would go negative, scale the whole interval instead.
    mean_lin = 0.5 * (qbr[1:] + qbr[:-1]); bend = np.where(live, 1.5 * (bfac - 1.0) * mean_lin, 0.0)
    sg = np.linspace(0.0, 1.0, 41)
    through = np.array([((1 - sg) * qbr[k] + sg * qbr[k + 1] + bend[k] * 4 * sg * (1 - sg)).min() >= -1e-6 for k in range(len(vbr))]) if shape == 'through' else np.zeros(len(vbr), bool)
    if use_balance: print('interval shape: %d of %d live intervals pass through the sampled values; peak flow used %.0f m3/s (largest sample %.0f)' % (
        (through & live).sum(), live.sum(), max(((1 - sg) * qbr[k] + sg * qbr[k + 1] + bend[k] * 4 * sg * (1 - sg)).max() if through[k] else (bfac[k] * ((1 - sg) * qbr[k] + sg * qbr[k + 1])).max() for k in range(len(vbr))), qbr.max()))
    # connections without breach: two-way weirs at HEC's reservoir level
    bar_info, off = [], 0
    for b in c.bars:
        crest, C, seg = c.bar_weir(b); n = c.cells[b].size; assert seg.size == n
        bar_info.append((slice(off, off + n), crest, C, mx.array(seg.astype(np.float32)), mx.array((seg / seg.sum()).astype(np.float32)))); off += n
    assert len(c.bars) <= 1 or not use_balance, 'the filling-phase split between several such connections is not defined yet'
    zres_h = u['Storage Areas/Water Surface'][:, 0].astype(float)
    all_cells = mx.array(br_cells.astype(np.int32)); bar_mx = mx.array(bar_cells.astype(np.int32)) if nbar else None
    bar_area = mx.array(m.area[bar_cells].astype(np.float32)) if nbar else None
    zero = mx.zeros((m.nc,), dtype=mx.float32); f32 = lambda v: mx.array(v, dtype=mx.float32)

    def advance(Om, v, wmax, qb_cum, barv, q, dt, zres, qfill, fixed):
        Q = zero.at[all_cells].add(q)
        if nbar:
            z = st.level_at(Om, bar_mx)
            qw = mx.concatenate([weir_exchange(zres, z[sl], crest, C, seg, bar_area[sl], dt) for sl, crest, C, seg, _ in bar_info])
            qw = mx.where(fixed > 0, qfill, qw)                              # filling phase: the recorded volume
            qw = mx.maximum(qw, -Om[bar_mx] / dt)                            # cannot take more than the cell holds
            Q = Q.at[bar_mx].add(qw); barv = barv + mx.sum(qw) * dt
        Om, v, qb, z = st._step(Om, v, dt, Q)
        return Om, v, mx.maximum(wmax, z), qb_cum + qb * dt, barv
    advance = mx.compile(advance)

    sec = []
    for d in c.sec_km:
        inside = (c.dist < d) & c.ok; ki = st.ki
        il = np.zeros(m.nc, bool); il[:c.ncell] = inside
        cross = np.nonzero(il[m.fl[ki]] != il[m.fr[ki]])[0]
        sec.append((mx.array(cross.astype(np.int32)), mx.array(np.where(il[m.fl[ki][cross]], 1.0, -1.0).astype(np.float32))))
    pts = mx.array(c.pts.astype(np.int32))
    Om = mx.array(row_interp(z0, m.cell_z, m.cell_vol).astype(np.float32)); v = mx.array(u0[st.ki].astype(np.float32))
    wmax = mx.array(z0.astype(np.float32)); qb_cum = mx.array(0.0); barv = mx.array(0.0)
    qfill0 = mx.zeros((nbar,), dtype=mx.float32)
    t, t_end, step, next_out = 0.0, ths[-1], 0, 300.0
    out_t, out_wse, out_q, out_bc, out_bar, z_snap = [], [], [], [], [], []; t_snap = []
    w0 = time.time()
    while t < t_end - 1e-3:
        dt = min(dt_s, t_end - t); tm = t + 0.5 * dt
        k = int(np.clip(np.searchsorted(ths, tm) - 1, 0, len(ths) - 2)); fr = (tm - ths[k]) / (ths[k + 1] - ths[k])
        q = (1 - fr) * br_flow[k] + fr * br_flow[k + 1]
        if use_balance and through[k] and live[k]:
            tot = q.sum()
            if tot > 1.0: q = q * max(tot + bend[k] * 4 * fr * (1 - fr), 0.0) / tot       # same split between the breach cells
        else:
            q = q * bfac[k]
        qfill, fixed = qfill0, 0.0
        if nbar and use_balance and tm < t_onset:
            qfill = bar_info[0][4] * float(vbal[k] / (tb[k + 1] - tb[k])); fixed = 1.0
        zres = float(np.interp(tm, ths, zres_h)) if nbar else 0.0
        Om, v, wmax, qb_cum, barv = advance(Om, v, wmax, qb_cum, barv, f32(q.astype(np.float32)), f32(dt), f32(zres), qfill, f32(fixed))
        t += dt; step += 1
        if dt <= steps_[-1] + 1e-9: t_floor += dt
        if step % 100 == 0: mx.eval(Om, v, wmax, qb_cum, barv)
        if t >= next_out - 1e-3:
            fl = st.flux(Om, v); zz = st.level(Om)
            qs = mx.stack([mx.sum(sg * fl[ix]) for ix, sg in sec]); mx.eval(qs, zz, qb_cum, barv, v)
            out_t.append(t / 3600.0); out_wse.append(np.array(zz[pts], dtype=np.float64)); out_q.append(np.array(qs, dtype=np.float64))
            out_bc.append(float(qb_cum)); out_bar.append(float(barv)); next_out += 300.0
            if abs(t / SNAP_S - round(t / SNAP_S)) < 1e-6: z_snap.append(np.array(zz, dtype=np.float32)); t_snap.append(t / 3600.0)     # whole field every SNAP_S (default 30 min, HEC's output times)
            if not np.isfinite(np.array(v)).all() or float(mx.max(mx.abs(v))) > 50.0:
                raise SystemExit('UNSTABLE at %.2f h with dt %.1f s' % (t / 3600.0, dt_s))
    mx.eval(Om, v, wmax); wall = time.time() - w0
    bc = np.array(out_bc)
    np.savez(out, t_h=np.array(out_t), wse_pts=np.array(out_wse), q_sec=np.array(out_q), q_bc=np.diff(np.concatenate([[0.0], bc])) / 300.0,
             wmax=np.array(wmax, dtype=np.float64), wall=wall, dt=dt_s, bar_cum=np.array(out_bar), z_snap=np.array(z_snap), t_snap=np.array(t_snap),
             vol_in=float((vbr * bfac).sum()) + (float(out_bar[-1]) if nbar else 0.0), vol_end=float(mx.sum(Om)), vol_out=bc[-1])
    print('DONE %s wall %.1f s, %d steps (%.2f ms/step); max |u| at end %.2f m/s; bar volume %.2f Mm3' % (
        out.name, wall, step, 1e3 * wall / step, float(mx.max(mx.abs(v))), out_bar[-1] / 1e6))


class Domain:
    """One 2D flow area of a run: its mesh, stepper and state, its connections, and what it records. A project with several areas (Harnav-2: main dam and saddle
    dam, each draining into its own area) is several Domains sharing one reservoir and one clock."""

    def __init__(self, c, physics, own_inputs):
        self.c = c; m = self.m = c.mesh; u = c.u
        self.st = st = EMStepperMLX(m, normal_depth_faces=c.nd, normal_depth_slope=c.slope, h_dry=float(__import__('os').environ.get('H_DRY','0.001')), face_rule='control' if physics else 'depth',
                                    sea_faces=getattr(c, 'sea_faces', None), sea_level=getattr(c, 'sea_level', None) if getattr(c, 'sea_faces', None) is not None else 0.0)
        wse = u['2D Flow Areas/%s/Water Surface' % c.area_name]
        own = self.own = getattr(c, 'seg', None)
        z0 = m.cell_z[:, 0].astype(float) if own is not None else np.maximum(wse[0][:m.nc].astype(float), m.cell_z[:, 0])     # own mesh: dry start on our own ground
        self.sea0 = np.zeros(m.nc, bool)
        self._zdummy = mx.zeros((1,)); self._sea_pos = np.searchsorted(st.kb, np.asarray(c.sea_faces, int)) if getattr(c, 'sea_faces', None) is not None else None
        if getattr(c, 'sea_faces', None) is not None:                       # cells below the sea level and joined to the sea start under it, at the sea level
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            sf = np.asarray(c.sea_faces, int); lev = np.full(m.nc, -1e9); np.maximum.at(lev, m.fl[sf], np.asarray(c.sea_level, float)); L = float(np.max(c.sea_level))
            low = m.cell_z[:, 0] < L - 1e-3; ki_ = np.nonzero(m.fr >= 0)[0]; a, b = m.fl[ki_], m.fr[ki_]; e = low[a] & low[b]
            ncomp, lab = connected_components(coo_matrix((np.ones(e.sum()), (a[e], b[e])), shape=(m.nc, m.nc)), directed=False)
            seed = np.unique(lab[m.fl[sf][low[m.fl[sf]]]]); self.sea0 = low & np.isin(lab, seed)
            z0 = np.where(self.sea0, L, z0); print('sea boundary: %d faces at %s m; %d cells start under the sea' % (len(sf), ', '.join('%g' % v for v in sorted(set(np.round(c.sea_level, 3)))), self.sea0.sum()))
        self.has_br = c.breach is not None
        if self.has_br:
            self.br, self.res, self.crest = breach_inputs(c)
            if own is not None: lo, hi, self.br_cells = own[c.breach]
            else:
                self.br_cells = c.cells[c.breach]; sta = u['SA 2D Area Conn/%s/HW TW Segments/HW TW Station' % c.breach][:].astype(float); n = self.br_cells.size
                assert sta.size >= n + 1; lo, hi = sta[:n], sta[1:n + 1]
            self.lo, self.hi = lo, hi
            self.seg_x = [(self.crest.x >= a) & (self.crest.x < b) for a, b in zip(lo, hi)]
            self.seg_of = np.full(self.crest.x.size, -1)
            for j_, s_ in enumerate(self.seg_x): self.seg_of[s_] = j_
            self.br_mx = mx.array(self.br_cells.astype(np.int32))
        cells_of = (lambda b: own[b][2]) if own is not None else (lambda b: c.cells[b])
        bar_cells = np.concatenate([cells_of(b) for b in c.bars]) if c.bars else np.zeros(0, int); self.nbar = nbar = bar_cells.size
        bar_info, off = [], 0
        for b in c.bars:
            cr, C, seg = c.bar_weir(b); k = cells_of(b).size
            if own is not None: seg = own[b][1] - own[b][0]
            bar_info.append((slice(off, off + k), cr, C, mx.array(seg.astype(np.float32)), getattr(c, 'bar_ogee', {}).get(b))); off += k
        bar_mx = mx.array(bar_cells.astype(np.int32)) if nbar else None
        bar_area = mx.array(m.area[bar_cells].astype(np.float32)) if nbar else None
        zero = mx.zeros((m.nc,), dtype=mx.float32); has_br = self.has_br; br_mx = getattr(self, 'br_mx', None)

        sdir = self.src_dir = self._source_direction() if (has_br and getattr(c, 'S', {}).get('source_momentum')) else None
        sdx, sdy = (0.0, 0.0) if sdir is None else (float(sdir[0]), float(sdir[1]))

        sea_t = getattr(c, 'sea_faces', None) is not None and c.sea_varies
        def advance(Om, v, wmax, vfm, vbm, qb_cum, barv, q, dt, zres, vsrc, zsea):
            Q = zero.at[br_mx].add(q) if has_br else zero
            src = (mx.maximum(Q, 0.0), mx.maximum(Q, 0.0) * 0.0 + sdx * vsrc, mx.maximum(Q, 0.0) * 0.0 + sdy * vsrc) if sdir is not None else None
            if nbar:
                z = st.level_at(Om, bar_mx)
                qw = mx.concatenate([weir_exchange(zres, z[sl], cr, C, seg, bar_area[sl], dt, design_head=hd) for sl, cr, C, seg, hd in bar_info])
                qw = mx.maximum(qw, -Om[bar_mx] / dt)
                Q = Q.at[bar_mx].add(qw); barv = barv + mx.sum(qw) * dt
            Om, v, qb, z = st._step(Om, v, dt, Q, src, zsea if sea_t else None)
            return Om, v, mx.maximum(wmax, z), mx.maximum(vfm, mx.abs(v)), mx.maximum(vbm, st.boundary_speed(z)), qb_cum + qb * dt, barv
        self.advance = mx.compile(advance)
        sec = []
        for d in c.sec_km:
            inside = (c.dist < d) & c.ok; il = np.zeros(m.nc, bool); il[:c.ncell] = inside
            cross = np.nonzero(il[m.fl[st.ki]] != il[m.fr[st.ki]])[0]
            sec.append((mx.array(cross.astype(np.int32)), mx.array(np.where(il[m.fl[st.ki][cross]], 1.0, -1.0).astype(np.float32))))
        self.sec = sec; self.pts = mx.array(c.pts.astype(np.int32))
        self.Om = mx.array(row_interp(z0, m.cell_z, m.cell_vol).astype(np.float32)); self.v = mx.zeros((st.ki.size,))
        self.vol0 = float(mx.sum(self.Om))                                   # water in the model at the start (0 unless cells start under the sea)
        self.wmax = mx.array(z0.astype(np.float32)); self.qb_cum = mx.array(0.0); self.barv = mx.array(0.0)
        self.vfm = mx.zeros((st.ki.size,)); self.vbm = mx.zeros((st.kb.size,))
        inf = getattr(c, 'S', {}).get('infiltration'); self.inf = inf or None         # optional loss to the ground (HEC-RAS 'deficit and constant' with no initial deficit):
        if self.inf:                                                     # a constant rate (mm/h) per wet cell until the cell's soil storage (mm) is full
            assert float(inf.get('rate_mm_h', -1)) >= 0 and float(inf.get('max_mm', -1)) >= 0, 'infiltration needs rate_mm_h >= 0 and max_mm >= 0'   # cells a tide floods later still lose water (stated limitation)
            on = (m.area >= 1.0) & ~self.sea0                            # not under the sea, not dummy cells
            rate = np.full(m.nc, float(inf['rate_mm_h'])); cap = np.full(m.nc, float(inf['max_mm']))
            for key_, arr_ in (('rate_raster', rate), ('max_raster', cap)):   # optional measured fields (lock A5: SoilGrids/ERA5 for Sardoba), sampled at cell centres;
                if inf.get(key_):                                             # cells outside the raster or on its no-data keep the scalar value (stated)
                    import rasterio
                    with rasterio.open(inf[key_]) as r_:
                        v_ = np.array([q[0] for q in r_.sample(zip(m.xc[:m.nc], m.yc[:m.nc]))], float); nd_ = r_.nodata
                    ok_ = np.isfinite(v_) & (v_ >= 0) & ((v_ != nd_) if nd_ is not None else True); arr_[ok_] = v_[ok_]
            self.inf_rate = mx.array(np.where(on, m.area * rate / 3.6e6, 0.0).astype(np.float32))      # m3/s per cell
            self.inf_cap = mx.array(np.where(on, m.area * cap / 1e3, 0.0).astype(np.float32))           # m3 per cell
            self.inf_cum = mx.zeros((m.nc,), dtype=mx.float32)
            print('infiltration: %.1f mm/h up to %.0f mm per cell (domain means of the wet-able cells; %s)' % (float(rate[on].mean()), float(cap[on].mean()), inf.get('source', '')))
        self.out_t, self.out_wse, self.out_q, self.out_bc, self.out_bar, self.z_snap, self.res_q, self.res_z = [], [], [], [], [], [], [], []; self.t_snap = []
        self.hz = Hazard(m); self.uf = np.zeros(m.nf); self.j_h = 1; self.bar_seen = 0.0
        self.arr_fine = np.full(m.nc, np.inf); self.wet0 = None; self.next_arr = 60.0   # arrival every 60 s (ensemble v2 audit 2026-12-05); wet cells at breach start
        self.vsrc = 0.0; self.qres = 0.0; self.tw = None; self.tw_w = None; self.tw_pts = None; self.tw_s = None; self.vol_br = 0.0
        self.dx = float(np.quantile(m.dxn[m.fr >= 0], 0.01)) if getattr(m, 'variable', False) else float(np.median(m.dxn[m.fr >= 0]))        # nested mesh: the finest cells set the time step

    def _source_direction(self):
        """Unit vector the breach jet points along: normal to the connection line, on the side of the 2D area (towards the centre of the cells within 3 km)."""
        c = self.c; line = np.asarray(c.S['breach']['line'], float); d = line[-1] - line[0]; n = np.array([-d[1], d[0]]) / np.hypot(*d)
        xy = np.column_stack([self.m.xc, self.m.yc]); near = (np.hypot(*(xy - c.c0).T) < 3000) & (self.m.area >= 1)
        if np.dot(n, xy[near].mean(axis=0) - c.c0) < 0: n = -n
        return n

    def args(self): return (self.Om, self.v, self.wmax, self.vfm, self.vbm, self.qb_cum, self.barv)
    def zsea_at(self, t):
        """The sea level on every boundary face at time t (s), for a tide; a dummy when the sea is fixed or absent."""
        c = self.c
        if getattr(c, 'sea_faces', None) is None or not c.sea_varies: return self._zdummy
        z = np.zeros(len(self.st.kb), np.float32); z[self._sea_pos] = c.sea_level_at(t / 3600.0); return mx.array(z)

    def forcing(self, step, t, dt, hw):
        """Breach and crest flow into the cells behind the connection (breach domain only); returns (q per cell, flow out of the reservoir)."""
        if not self.has_br: return np.zeros(0), 0.0
        br, crest, m, st = self.br, self.crest, self.m, self.st
        if step % TW_EVERY == 0 and (br.t0 is not None or crest.q_points(self.res.level).sum() > 0):      # tail water: levels in the cells behind the connection
            zb_ = np.array(st.level_at(self.Om, self.br_mx)); wet_ = zb_ - m.cell_z[self.br_cells, 0] > 0.01                # a dry cell is no tail water, however high its ground
            self.tw_pts = np.where((self.seg_of >= 0) & wet_[np.maximum(self.seg_of, 0)], zb_[np.maximum(self.seg_of, 0)], -1e9)
            if br.t0 is not None and self.tw_w is not None: self.tw_read = float((np.where(wet_, zb_, br.invert) * self.tw_w).sum())
        tr = getattr(self, 'tw_read', None)                              # tail water the breach sees: as read, or relaxed toward it over TW_TAU seconds (diagnosis 2026-12-03:
        if tr is not None:                                               # a 5-step lag on the steep submergence curve made the breach flow switch on and off)
            self.tw = tr if (TW_TAU <= 0 or self.tw is None) else self.tw + (1.0 - np.exp(-dt / TW_TAU)) * (tr - self.tw)
        qbreach = br.flow(t + 0.5 * dt, hw, self.tw)
        if self.tw_pts is not None:          # the crest sees the tail water relaxed like the breach (lock A34): read raw, the ogee flow switched and stuck submerged (Wanakbori D)
            r_ = np.maximum(self.tw_pts, crest.z)
            self.tw_s = r_ if (TW_TAU <= 0 or self.tw_s is None) else self.tw_s + (1.0 - np.exp(-dt / TW_TAU)) * (r_ - self.tw_s)
        over = np.where((br.opening > 0) & (np.abs(crest.x - br.station) < 0.5 * br.opening), 0.0, crest.q_points(hw, None if self.tw_pts is None else self.tw_s))
        q = np.array([over[s_].sum() for s_ in self.seg_x]); qcrest = float(q.sum())
        if qbreach > 0:
            half = 0.5 * max(br.opening, br.width * 0.05)
            share = np.clip(np.minimum(self.hi, br.station + half) - np.maximum(self.lo, br.station - half), 0.0, None)
            q = q + qbreach * share / share.sum(); self.tw_w = share / share.sum()
        cap = self.res.max_outflow(t, dt)                                   # never more than the reservoir holds (+ this step's inflow): the floor at zero volume used to make water
        if qbreach + qcrest > cap > 0: f_ = cap / (qbreach + qcrest); q = q * f_; qbreach, qcrest = qbreach * f_, qcrest * f_
        elif cap <= 0: q = q * 0.0; qbreach = qcrest = 0.0
        self.qres = qbreach + qcrest
        if self.src_dir is not None:        # jet speed from continuity through the present opening: Q / (opening x head over the notch bottom), at most 25 m/s
            head = max(hw - (br.bottom if br.bottom > 0 else br.invert), 0.5); self.vsrc = min(qbreach / max(max(br.opening, br.width * 0.05) * head, 1.0), 25.0) if qbreach > 0 else 0.0
        return q, self.qres


def breach_records(b, has_br, res_z):
    """What the breach did (ensemble v2 records; NaN / '' when the area has no breach or the breach never started)."""
    if not has_br: return dict(breach_start_level=np.nan, breach_mode='', breach_width=np.nan, breach_tf_h=np.nan, res_level_max=np.nan, breach_piping_level=np.nan, breach_bottom=np.nan)
    return dict(breach_start_level=(b.start_level if b.start_level is not None else np.nan), breach_mode=str(b.mode or ''), breach_width=float(b.width), breach_tf_h=float(b.formation_h),
                res_level_max=max(float(np.max(res_z)) if len(res_z) else -np.inf, float(b._hmax)), breach_piping_level=float(b.piping_level), breach_bottom=float(b.bottom))


def run_own(c, dt_s, out, sync_every=20, physics=False, others=(), theta=None, setup=None):
    """One pass with DamAstra's own reservoir and breach (no HEC-RAS flows). The breach flow enters the cells behind the present opening, crest flow the
    cells behind the overtopped crest; a connection without breach is a two-way weir on the live reservoir level (reservoir updated every sync_every steps).
    theta (ensemble runs, cases/ensemble.py): dict of multipliers on the case's own inputs: width, form (breach width, formation time), drop (m below the plan's
    reservoir level at which failure starts), inflow, n (Manning on every face). None = the plan as written.
    others: Cases of further 2D areas of the same project (their connections are two-way weirs on the same reservoir); each writes its own file.
    setup: callable(breach, reservoir) applied after theta (the new ensemble harness, cases/ensemble_v2.py); None = no change."""
    theta = theta or {}
    for x in (c,) + tuple(others):
        if 'n' in theta: x.mesh.face_n = x.mesh.face_n * theta['n']
    doms = [Domain(x, physics, None) for x in (c,) + tuple(others)]; D0 = doms[0]; assert D0.has_br
    cascade = bool(getattr(c, 'S', {}).get('cascade'))                  # cascade: area i+1 has its own reservoir and breach, filled by the outflow of area i (its outlet must be
    assert cascade or not any(d.has_br for d in doms[1:]), 'a further area with a breach needs a cascade spec'   # only the line into that reservoir)
    for d in doms: d.fed = 0.0; d.vol_br = 0.0
    if cascade:                                                          # review 2026-12-04 (independent agent): the chain is well defined only under these conditions
        assert all(d.has_br for d in doms), 'every area of a cascade has its own reservoir and breach'
        assert not any(d.nbar for d in doms), 'connections without breach (bars) are not defined in a cascade yet'
        assert not theta, 'ensemble multipliers would reach only the first dam of a cascade: not defined yet'
        assert setup is None, 'an ensemble setup would reach only the first dam of a cascade: not defined yet'
        for up_ in doms[:-1]:
            assert getattr(up_.c, 'sea_faces', None) is None, 'an area feeding a reservoir below must not have a sea boundary (net flux would mix sea water in)'
            assert not getattr(up_.c, 'multi_outlet', False), 'an area feeding a reservoir below must have one outlet: the edge into that reservoir'
        for dn_ in doms[1:]:
            assert float(dn_.c.ts[-1]) <= float(c.ts[-1]) + 1e-6, 'a cascade area cannot run longer than the first area (its clock)'
            # its own inflow hydrograph is LOCAL inflow only (the release from above arrives through the chain); stated in docs/CASCADE.md
    if theta:
        b_, r_ = D0.br, D0.res; b_.width *= theta.get('width', 1.0); b_.formation_h *= theta.get('form', 1.0); r_.q_in = r_.q_in * theta.get('inflow', 1.0)
        if 'drop' in theta:
            L = max(r_.level0 - theta['drop'], b_.invert + 1.0); r_.level0 = L; r_.V = r_.volume(L); b_.trigger = min(b_.trigger, L)
            if not b_.from_top: b_.piping_level = max(min(b_.piping_level, L - 0.5), b_.invert + 0.1)   # the pipe must start below the sampled failure level (gate 2, 2026-12-03: a pipe above the water never flowed and the 'failure' released nothing)
    if setup is not None: setup(D0.br, D0.res)
    if physics: print('PHYSICS RULE: real water depth at the face and a critical-flow cap (not the HEC-RAS reading the programme uses)')
    br, res = D0.br, D0.res; f32 = lambda v: mx.array(v, dtype=mx.float32); anybar = any(d.nbar for d in doms)
    t, t_end, step, next_out = 0.0, c.ts[-1], 0, 300.0
    w0 = time.time(); steps_ = [x for x in (3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.25) if x <= dt_s] or [dt_s]
    dt_now = dt_s; dt_min = dt_s; vol_br = 0.0; next_cfl = 0.0
    cfl_max, cfl_exceed, t_floor, om_min = 0.0, 0, 0.0, 0.0                   # integrity records (gate 2): Courant number seen at the checks, checks above 1, time at the smallest step, most negative cell volume
    qlog = [] if os.environ.get('DAMASTRA_QLOG') else None             # diagnosis only: breach flow, tail water and reservoir level at every step (<out>.qlog.npy)
    while t < t_end - 1e-3:
        dt = min(dt_now, t_end - t); hw = res.level
        for d in doms:
            hw_d = d.res.level if (cascade and d.has_br) else hw              # a cascade dam sees its own reservoir; otherwise every area sees the first one (unchanged)
            q, qres = d.forcing(step, t, dt, hw_d)
            if qlog is not None and d is D0: qlog.append((t, dt, qres, np.nan if d.tw is None else d.tw, hw))
            d.Om, d.v, d.wmax, d.vfm, d.vbm, d.qb_cum, d.barv = d.advance(*d.args(), f32(q.astype(np.float32)) if d.has_br else mx.zeros((1,)), f32(dt), f32(hw_d), f32(d.vsrc), d.zsea_at(t + 0.5 * dt))
            if d.inf:                                                    # loss to the ground: never more than the cell holds, nor than its storage left
                loss = mx.minimum(mx.maximum(d.Om, 0.0), mx.minimum(d.inf_rate * dt, mx.maximum(d.inf_cap - d.inf_cum, 0.0)))
                new_ = d.Om - loss; d.inf_cum = d.inf_cum + (d.Om - new_); d.Om = new_      # book what was actually removed (float32 rounding in deep cells; review 2026-12-05)
                if step % 50 == 0: mx.eval(d.Om, d.inf_cum)
            if d.has_br:
                (d.res if cascade else res).advance(t, dt, qres); d.vol_br += qres * dt
                if d is D0: vol_br += qres * dt
        if cascade and step % sync_every == 0:                            # outflow of area i -> reservoir of area i+1 (lag at most sync_every steps)
            for up, dn in zip(doms[:-1], doms[1:]):
                mx.eval(up.qb_cum); now_ = float(up.qb_cum)
                if now_ > up.fed: dn.res.V += now_ - up.fed; up.fed = now_      # outward flow only, each m3 once (running maximum of the cumulative outflow)
        t += dt; step += 1
        if t >= next_cfl - 1e-3 and any(getattr(d.m, 'variable', False) for d in doms):      # nested mesh: fine cells need the time step re-checked every minute, not only on the 5-min output marks (a breach opening at 0.75 h blew up 30 m cells)
            next_cfl = t + 60.0; sp_dt = []
            for d in doms:
                zz_ = d.st.level(d.Om); sp = float(np.sqrt(9.80665 * max(float(np.max(np.array(zz_) - d.m.cell_z[:, 0], where=d.m.area >= 1, initial=0.0)), 0.0))) + float(mx.max(mx.abs(d.v)))
                sp_dt.append(next((x for x in steps_ if x <= 0.7 * d.dx / max(sp, 1e-6)), steps_[-1]))
            dt_now = min(sp_dt); dt_min = min(dt_min, dt_now)
        if anybar and step % sync_every == 0:
            for d in doms: mx.eval(*d.args())                      # everything carried forward is evaluated here, or its graph grows without bound
            now = sum(float(d.barv) for d in doms); res.V = max(res.V - (now - D0.bar_seen), 0.0); D0.bar_seen = now
        elif step % 100 == 0:
            for d in doms: mx.eval(d.Om, d.v, d.wmax, d.vfm, d.vbm, d.qb_cum)
        for d in doms:
            if d.j_h < len(c.ts) and t >= c.ts[d.j_h] - 1e-3:
                zz = d.st.level(d.Om); mx.eval(zz, d.v); d.uf[d.st.ki] = np.array(d.v); d.hz.add(c.th[d.j_h], np.array(zz), d.uf); d.j_h += 1
            b_ = (d.br if cascade else br) if d.has_br else None
            need0 = b_ is not None and b_.t0 is not None and d.wet0 is None
            if t >= d.next_arr - 1e-3 or need0:                                 # arrival (first depth over 0.05 m) every 60 s, and the wet cells when the breach starts
                zz_ = np.array(d.st.level(d.Om)); dep = zz_ - d.m.cell_z[:len(zz_), 0]; w_ = dep > 0.05
                a_ = d.arr_fine[:len(zz_)]; a_[w_ & np.isinf(a_)] = t / 3600.0
                if need0: d.wet0 = w_.copy()
                if t >= d.next_arr - 1e-3: d.next_arr += 60.0
        if t >= next_out - 1e-3:
            speed_ = 0.0
            for d in doms:
                fl = d.st.flux(d.Om, d.v); zz = d.st.level(d.Om)
                qs = mx.stack([mx.sum(sg * fl[ix]) for ix, sg in d.sec]); mx.eval(qs, zz, d.qb_cum, d.barv, d.v, d.vfm)
                d.out_t.append(t / 3600.0); d.out_wse.append(np.array(zz[d.pts], dtype=np.float64)); d.out_q.append(np.array(qs, dtype=np.float64))
                d.out_bc.append(float(d.qb_cum)); d.out_bar.append(float(d.barv)); d.res_q.append(d.qres if d.has_br else 0.0); d.res_z.append(d.res.level if (cascade and d.has_br) else res.level)
                # time step from the flow itself (changed only on the 5-min marks): wave speed sqrt(g h) + |u| must not cross more than 0.7 of a cell per step.
                # Deep fast floods (Wanakbori: 5,700 Mm3) blew up at a fixed 3 s.
                sp = float(np.sqrt(9.80665 * max(float(np.max(np.array(zz) - d.m.cell_z[:, 0], where=d.m.area >= 1, initial=0.0)), 0.0))) + float(mx.max(mx.abs(d.v)))
                dtd = next((x for x in steps_ if x <= 0.7 * d.dx / max(sp, 1e-6)), steps_[-1]); speed_ = min(speed_ or 9e9, dtd)
                cfl_ = dt_now * sp / max(d.dx, 1e-6); cfl_max = max(cfl_max, cfl_); cfl_exceed += int(cfl_ > 1.0); om_min = min(om_min, float(mx.min(d.Om)))
                if abs(t / SNAP_S - round(t / SNAP_S)) < 1e-6: d.z_snap.append(np.array(zz, dtype=np.float32)); d.t_snap.append(t / 3600.0)
                if not np.isfinite(np.array(d.v)).all() or float(mx.max(mx.abs(d.v))) > 50.0:
                    raise SystemExit('UNSTABLE at %.2f h with dt %.1f s (area %s)' % (t / 3600.0, dt_s, d.c.area_name))
            next_out += 300.0; dt_now = speed_; dt_min = min(dt_min, dt_now)
            if os.environ.get('DAMASTRA_PROGRESS'): print('PROGRESS %.4f' % (t / t_end), flush=True)      # for the Mac app's progress bar only
    if cascade:                                                          # the last interval after the final sync (review finding 1)
        for up, dn in zip(doms[:-1], doms[1:]):
            mx.eval(up.qb_cum); now_ = float(up.qb_cum)
            if now_ > up.fed: dn.res.V += now_ - up.fed; up.fed = now_
    wall = time.time() - w0
    if qlog is not None: np.save(str(out)[:-4] + '.qlog.npy', np.array(qlog))
    for d, out_ in zip(doms, (out,) + tuple(RUNS / (x.key + ('_physics.npz' if physics else '.npz')) for x in others)):
        mx.eval(*d.args()); m = d.m; bc = np.array(d.out_bc); d.uf[:] = 0.0; d.uf[d.st.ki] = np.array(d.vfm); d.uf[d.st.kb] = np.array(d.vbm)   # outlet faces count, as in HEC-RAS's summary
        np.savez(out_, sea0=d.sea0, vol_start=d.vol0, vcell=cell_face_max(m, d.uf), t_h=np.array(d.out_t), wse_pts=np.array(d.out_wse), q_sec=np.array(d.out_q), q_bc=np.diff(np.concatenate([[0.0], bc])) / 300.0,
                 wmax=np.array(d.wmax, dtype=np.float64), wall=wall, dt=dt_s, bar_cum=np.array(d.out_bar), z_snap=np.array(d.z_snap), t_snap=np.array(d.t_snap), res_q=np.array(d.res_q),
                 res_z=np.array(d.res_z), vmax=d.hz.vmax, dvmax=d.hz.dvmax, arr=d.hz.arr, zmin=m.cell_z[:, 0], own_mesh=d.own is not None, vol_in=((d.vol_br if cascade else vol_br) if d.has_br else 0.0) + float(d.out_bar[-1]),
                 vol_end=float(mx.sum(d.Om)), vol_out=bc[-1], vol_inf=(float(mx.sum(d.inf_cum)) if d.inf else 0.0), own=True, step_rule='control' if physics else 'hec', t_breach=((d.br.t0 if cascade else br.t0) if (d.has_br and (d.br.t0 if cascade else br.t0) is not None) else np.nan),
                 cfl_max=cfl_max, cfl_exceed=cfl_exceed, t_floor_s=t_floor, om_min=om_min, res_level_end=float(d.res.level if (cascade and d.has_br) else res.level), completed=True,
                 arr_fine=d.arr_fine, wet_at_breach=(d.wet0 if d.wet0 is not None else np.zeros(len(d.arr_fine), bool)),
                 **breach_records(d.br if cascade else br, d.has_br, d.res_z))
    print('time step: %.2f s, smallest used %.2f s; largest Courant number at the checks %.2f (%d checks above 1); %.0f s at the smallest step; most negative cell volume %.3g m3' % (dt_s, dt_min, cfl_max, cfl_exceed, t_floor, om_min))
    if cascade:
        for d in doms[1:]: print('CASCADE %s: fed %.2f Mm3 by the area above; breach starts %.2f h; outflow from its reservoir %.2f Mm3; peak %.0f m3/s' % (
            d.c.key, doms[doms.index(d) - 1].fed / 1e6, (d.br.t0 or np.nan) / 3600, d.vol_br / 1e6, max(d.res_q) if d.res_q else 0.0))
    print('DONE %s wall %.1f s; breach starts %.2f h; outflow from reservoir %.2f Mm3, connection without breach %.2f Mm3' % (
        out.name, wall, (br.t0 or np.nan) / 3600, vol_br / 1e6, sum(float(d.out_bar[-1]) for d in doms) / 1e6))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dam'); ap.add_argument('--dt', type=float, default=3.0)
    ap.add_argument('--spec', metavar='FILE', help='a spec file (spec_case.py): dam-break case from terrain and parameters only, no HEC-RAS project')
    ap.add_argument('--inputs', metavar='DIR', help='HEC-RAS project folder: imported from its input files only (hec_import.py) into <runs>/<dam>_case.json, then run; no HEC-RAS result is needed (dam = name for the output file)')
    ap.add_argument('--hec-breach', action='store_true', help="impose HEC-RAS's breach flows (routing comparison) instead of our own reservoir and breach")
    ap.add_argument('--hec-mesh', action='store_true', help="use HEC-RAS's mesh and tables instead of building our own from the terrain")
    ap.add_argument('--physics', action='store_true', help="physics face rule instead of HEC-RAS's reading (exact on the known answers, agrees less with HEC-RAS; writes <dam>_physics.npz)")
    a = ap.parse_args()
    if a.physics and a.hec_breach: ap.error('--physics is for runs with our own breach')
    if a.spec:
        from spec_case import SpecCase
        c = SpecCase(a.spec); out = RUNS / (c.key + ('_physics.npz' if a.physics else '.npz'))
    elif a.inputs:                                                     # inputs only: no HEC-RAS result file is opened (the same importer as the Mac app)
        from hec_import import import_project
        from spec_case import SpecCase
        key = a.dam.lower().replace(' ', '_'); f_, _ = import_project(a.inputs, out=RUNS / (key + '_case.json'), name=key)
        c = SpecCase(f_); out = RUNS / (c.key + ('_physics.npz' if a.physics else '.npz'))
    else:
        c = Case(a.dam); out = RUNS / (c.key + ('_physics.npz' if a.physics else '.npz'))
    others = [Case(a.dam, area=x) for x in getattr(c, 'areas', [])[:] if x != c.area_name] if not (a.inputs or a.spec) else []
    if a.spec and c.S.get('cascade'):                                   # dams in cascade (Derna: Abu Mansour -> Al-Bilad): each listed spec is a reservoir fed by the previous area's outflow
        from spec_case import SpecCase
        others = [SpecCase(p_) for p_ in c.S['cascade']]
    if not (a.hec_breach or a.hec_mesh):
        for x in [c] + others: x.use_own_mesh()
    if not a.hec_breach:
        run_own(c, a.dt, out, physics=a.physics, others=others)
    elif c.bars:
        run(c, a.dt, out=RUNS / (a.dam + '_bars.npz'))
        run(c, a.dt, bars_from=RUNS / (a.dam + '_bars.npz'), out=out)
    else:
        run(c, a.dt, out=out)
