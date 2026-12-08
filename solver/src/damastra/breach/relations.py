"""CWC/CDSO 2018 s4.4.1 earthen-breach relations (the programme's relations; Froehlich 2017a as printed).

    B_avg = 0.23 * k_M * Vw**(1/3)        k_M = 1.0 piping, 1.5 overtopping
    W_b   = B_avg - z * H_b               z   = 0.6 piping, 1.0 overtopping   (bottom width)
    t_f   = 60 * sqrt(Vw / (g * H_b**2))  seconds
    H_b   = top of dam - breach invert    (the breach, not the dam)
    Vw    = storage volume above the breach invert at the failure level (m3), from the storage curve; extrapolated, not clamped
            (the plans reproduce this definition; audit 2026-12-05).

Source of the arithmetic: final_100_dam_codes/run/tools/check_cwc_derivation.py (g = 9.81). Never cite Froehlich 2008.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

G = 9.81
K_M = {"piping": 1.0, "overtopping": 1.5}
Z = {"piping": 0.6, "overtopping": 1.0}


def storage_volume(level_m: float, curve_level: np.ndarray, curve_vol_m3: np.ndarray) -> float:
    """Volume at a level; above the curve top it is EXTRAPOLATED on the top segment (never clamped)."""
    lv, v = np.asarray(curve_level, float), np.asarray(curve_vol_m3, float)
    if level_m <= lv[-1]:
        return float(np.interp(level_m, lv, v))
    slope = (v[-1] - v[-2]) / (lv[-1] - lv[-2])
    return float(v[-1] + slope * (level_m - lv[-1]))


@dataclass(frozen=True)
class BreachGeometry:
    mode: str
    h_b_m: float
    vw_m3: float
    b_avg_m: float
    bottom_width_m: float
    side_slope: float
    formation_time_h: float


@dataclass(frozen=True)
class CWCEarthenBreach:
    mode: str = "piping"           # "piping" | "overtopping"

    def geometry(self, top_of_dam_m: float, invert_m: float, vw_m3: float) -> BreachGeometry:
        h_b = top_of_dam_m - invert_m
        if h_b <= 0:
            raise ValueError("breach height H_b must be positive (top of dam above the invert)")
        b_avg = 0.23 * K_M[self.mode] * vw_m3 ** (1.0 / 3.0)
        w_b = b_avg - Z[self.mode] * h_b
        t_f_h = 60.0 * math.sqrt(vw_m3 / (G * h_b ** 2)) / 3600.0
        return BreachGeometry(self.mode, h_b, vw_m3, b_avg, w_b, Z[self.mode], t_f_h)


def sine_fraction(t_since_start_h, formation_time_h):
    """HEC-RAS 'Breach Progression = 21' ramp: f = 0.5 * (1 - cos(pi * t / t_f)), clipped to [0, 1]."""
    x = np.clip(np.asarray(t_since_start_h, float) / formation_time_h, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * x))


def froehlich_peak_discharge(vw_m3, h_w_m, h_b_m, w_avg_m, overtopping=False, g=9.81):
    """CWC DS_05 s4.5.1 (Froehlich 2016) empirical peak outflow, m3/s.

    Qp = 0.0175 * kM * kH * sqrt(g * Vw * Hw * Hb^2 / Wavg);  kM = 1 (1.85 overtopping);
    kH = 1 for Hb <= 6.1 m, else (Hb/6.1)^(1/8).  Hw = water height above the breach bottom;
    Wavg = average width of the embankment above the breach bottom (the dam section, not the breach).
    """
    k_m = 1.85 if overtopping else 1.0
    k_h = 1.0 if h_b_m <= 6.1 else (h_b_m / 6.1) ** 0.125
    return 0.0175 * k_m * k_h * math.sqrt(g * vw_m3 * h_w_m * h_b_m ** 2 / w_avg_m)


def masonry_concrete_breach_width(vw_m3, h_b_m, approach_width_m, concrete=False):
    """CWC DS_05 s4.4.2 (Froehlich 2017b): Bavg = 0.12 * 1.5^Type * (Vw/Hb^3)^(1/4) * (La/Hb)^(2/3) * Hb.
    Type = 1 concrete, 0 masonry. Sides vertical; formation time 6-30 min (concrete arch < 6 min)."""
    return 0.12 * (1.5 if concrete else 1.0) * (vw_m3 / h_b_m ** 3) ** 0.25 * (approach_width_m / h_b_m) ** (2.0 / 3.0) * h_b_m
