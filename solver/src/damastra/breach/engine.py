"""Reservoir and dam breach (piping, or from the top: overtopping and sudden spillway failure) computed by DamAstra (no HEC-RAS flows).

Reservoir: level pool, dV/dt = inflow - outflows, level from the storage curve.
Breach (forms found to reproduce HEC-RAS, docs/HEC_PIPING_BREACH_FINDINGS.md): starts when the reservoir first reaches the trigger level; progression
f = (1 - cos(pi t / tf)) / 2. Phase 1: a square pipe of side Wb f centred at the piping level, orifice flow Cp A sqrt(2 g (HW - zc)), cut off below by the
invert. Phase 2, once the pipe roof reaches the dam top (collapse) or the water falls below it: trapezoid weir Cw (B H^1.5 + 0.8 z H^2.5) on the invert,
B = Wb f.
From the top (HEC-RAS's non-piping breach, measured from its records, 99 % of 612 within 2 cm): bottom width B = Wb f, notch bottom = max(trigger level - B,
invert), weir flow as above from the start.
Tail water (level just downstream of the breach): the pipe works on HW - max(zc, TW); the weir flow is multiplied by Fread's DAMBRK submergence,
1 - 27.8 (s - 0.67)^3 for s = (TW - bottom) / (HW - bottom) > 0.67 (best of the curves tried against HEC-RAS's records of 204 non-piping runs)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

G = 9.80665


def submergence(s: float) -> float:
    return 1.0 if s <= 0.67 else max(1.0 - 27.8 * (min(s, 1.0) - 0.67) ** 3, 0.0)


@dataclass
class PipingBreach:
    width: float; invert: float; side: float; piping_coef: float; piping_level: float; formation_h: float; weir_coef: float
    trigger: float; top: float                       # trigger level; dam crest at the breach
    t0: float | None = None                          # start time (s), set when triggered
    collapsed: bool = False
    station: float = 0.0                             # breach centre along the dam crest
    opening: float = 0.0                             # present width of the opening in the crest (after collapse)
    from_top: bool = False                           # overtopping / sudden failure: a notch cut down from the trigger level (no pipe phase)
    bottom: float = 0.0                              # present notch bottom (from_top)
    smooth_bottom: bool = False                      # after pipe collapse the opening deepens with x from the piping level to the invert (default off: cut to the invert at once)
    # Ensemble options (docs/ENSEMBLE_DESIGN.md section 4), all off by default (then the breach is exactly as above):
    peak_trigger: bool = False                       # start when the level, having risen above 'arm', falls 'peak_eps' below its running maximum (failure at the routed peak)
    arm: float = float('inf')                        # level the reservoir must exceed before the peak trigger can fire
    peak_eps: float = 0.002                          # m below the running maximum that marks the peak
    arm_time: float = 0.0                            # s; the peak trigger cannot fire before this (the inflow peak: a multi-peaked flood must not fire on an early hump)
    ot_level: float | None = None                    # overtopping switch: if the level reaches this before the peak, the breach starts from the top at once
    sizer: object = None                             # callable(level, mode) -> (bottom width, formation time h, side slope); mode 'pipe' or 'top'; applied at the start
    start_level: float | None = None                 # recorded: reservoir level at the start
    mode: str | None = None                          # recorded: 'pipe' or 'top'
    _hmax: float = float('-inf')
    trigger_time_h: float | None = None              # optional: start at this time (h from the run start) whatever the level (HEC-RAS 'set time'; e.g. an eyewitness time); None = level trigger

    def _start(self, t: float, hw: float) -> bool:
        """Decide whether the breach starts now; True once started."""
        if self.trigger_time_h is not None:
            if t < self.trigger_time_h * 3600.0: return False
            mode = 'top' if self.from_top else 'pipe'
        elif not self.peak_trigger:
            if hw < self.trigger: return False
            mode = 'top' if self.from_top else 'pipe'
        else:
            self._hmax = max(self._hmax, hw)
            if self.ot_level is not None and hw >= self.ot_level: mode = 'top'
            elif t >= self.arm_time and self._hmax > self.arm and hw < self._hmax - self.peak_eps: mode = 'pipe'
            else: return False
            if mode == 'top': self.from_top = True; self.trigger = self.top      # the notch is cut down from the dam top at the breach
        if self.sizer is not None: self.width, self.formation_h, self.side = self.sizer(hw, mode)
        self.t0, self.start_level, self.mode = t, hw, mode
        return True

    def flow(self, t: float, hw: float, tw: float | None = None) -> float:
        if self.t0 is None:
            if not self._start(t, hw): return 0.0
        x = min((t - self.t0) / (self.formation_h * 3600.0), 1.0)
        w = self.width * 0.5 * (1.0 - np.cos(np.pi * x))
        if self.from_top:
            self.collapsed = True; self.bottom = max(self.trigger - w, self.invert)
            self.opening = w + 2.0 * self.side * (self.trigger - self.bottom)
            return self._weir(w, self.bottom, hw, tw)
        top = self.piping_level + 0.5 * w
        if not self.collapsed and (top >= self.top or (hw <= top and w > 0.0 and hw > self.piping_level)):
            self.collapsed = True
        if not self.collapsed:
            bottom = max(self.piping_level - 0.5 * w, self.invert)
            low = self.piping_level if tw is None else max(self.piping_level, tw)
            return self.piping_coef * w * (top - bottom) * np.sqrt(2.0 * G * max(hw - low, 0.0))
        self.opening = w + 2.0 * self.side * (self.top - self.invert) * w / max(self.width, 1e-9)
        return self._weir(w, (self.piping_level - (self.piping_level - self.invert) * x) if self.smooth_bottom else self.invert, hw, tw)

    def _weir(self, w: float, bottom: float, hw: float, tw: float | None) -> float:
        h = max(hw - bottom, 0.0)
        q = self.weir_coef * (w * h ** 1.5 + 0.8 * self.side * h ** 2.5)
        if tw is not None and h > 0.0: q *= submergence(max(tw - bottom, 0.0) / h)
        return q


# Ogee crest at heads other than the design head: C / C_design against He / H_design (USBR, Design of Small Dams, Fig. 9-24).
OGEE_HEAD = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4)
OGEE_COEF = (0.785, 0.85, 0.90, 0.94, 0.973, 1.0, 1.025, 1.048)


# Tail water on an ogee crest, factor against s = (TW - crest) / (HW - crest): HEC-RAS's weir flow / our free flow in programme runs before any breach
# (783 samples, 34 ogee crests; free flow itself agrees to 0.1 %). Beyond s = 0.81 there is no data: taken linearly to zero at s = 1.
OGEE_SUB_S = (0.0, 0.2, 0.3, 0.5, 0.59, 0.69, 0.75, 0.785, 0.81, 1.0)
OGEE_SUB_F = (1.0, 0.995, 0.982, 0.968, 0.951, 0.922, 0.886, 0.863, 0.861, 0.0)


@dataclass
class CrestWeir:
    """Flow over a dam or spillway crest given as station - elevation pairs: Q = C * integral of max(H - z(x), 0)^1.5 dx. A breach opening
    (centre station, width) is left out of the crest."""
    station: np.ndarray; elevation: np.ndarray; coef: float; dx: float = 0.5
    design_head: float | None = None                       # ogee crest: coef is the value at this head and falls below it

    def q_points(self, hw: float, tw: np.ndarray | None = None) -> np.ndarray:
        """Discharge over each crest piece of length dx; tw = water level just downstream of each piece, used on ogee crests only (OGEE_SUB table).
        On plain crests no reduction: the one cell read behind a piece often stands much higher than HEC-RAS's tail water there (Bela)."""
        h = np.maximum(hw - self.z, 0.0); q = self.coef * self.dx * h * np.sqrt(h)
        if self.design_head is not None: q = q * np.interp(h / self.design_head, OGEE_HEAD, OGEE_COEF)
        if tw is not None and self.design_head is not None:
            q = q * np.interp(np.clip((tw - self.z) / np.maximum(h, 1e-6), 0.0, 1.0), OGEE_SUB_S, OGEE_SUB_F)
        return q

    def __post_init__(self):
        x = np.arange(self.station[0] + 0.5 * self.dx, self.station[-1], self.dx)
        self.x, self.z = x, np.interp(x, self.station, self.elevation)
        self.zmin = float(self.z.min())

    def flow(self, hw: float, gap: tuple[float, float] | None = None) -> float:
        if hw <= self.zmin: return 0.0
        q = self.q_points(hw)
        if gap is not None and gap[1] > 0: q = np.where(np.abs(self.x - gap[0]) < 0.5 * gap[1], 0.0, q)
        return float(np.sum(q))


@dataclass
class Reservoir:
    level_curve: np.ndarray; vol_curve: np.ndarray          # m, m3
    t_in: np.ndarray; q_in: np.ndarray                      # inflow hydrograph (s, m3/s)
    level0: float

    def __post_init__(self):
        self.V = self.volume(self.level0)

    def volume(self, z):
        lv, v = self.level_curve, self.vol_curve
        if z <= lv[-1]: return float(np.interp(z, lv, v))
        return float(v[-1] + (v[-1] - v[-2]) / (lv[-1] - lv[-2]) * (z - lv[-1]))

    @property
    def level(self):
        lv, v = self.level_curve, self.vol_curve
        if self.V <= v[-1]:
            vu, iu = np.unique(v, return_index=True)                       # a flat stretch of the curve (equal volumes, e.g. rows of zero storage at the bottom)
            return float(np.interp(self.V, vu, lv[iu]))                    # maps to its LOWEST level: an empty reservoir sits at the curve bottom (Jaspara-Mandava, 2026-12-04)
        return float(lv[-1] + (self.V - v[-1]) * (lv[-1] - lv[-2]) / (v[-1] - v[-2]))

    def max_outflow(self, t: float, dt: float) -> float:
        """The most the reservoir can give over this step (m3/s): what it holds plus this step's inflow. Outflow above it would be water made from nothing."""
        return max(self.V / dt + float(np.interp(t + 0.5 * dt, self.t_in, self.q_in)), 0.0)

    def advance(self, t: float, dt: float, q_out: float):
        self.V = max(self.V + dt * (float(np.interp(t + 0.5 * dt, self.t_in, self.q_in)) - q_out), 0.0)
