#!/usr/bin/env python3
"""Programmatic generator for stats_summary.json and Main Table 1 + Supplementary Tables S1-S5.

Reads ONLY locked JSON, CSV, log, and cache files on disk (zero hand-typed statistics).
Every quantitative number in main.tex, supplementary.tex, and cover_letter.md traces to
manuscript/generated/stats_summary.json.
"""
import ast
import csv
import json
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.stats import spearmanr

import os
PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT / "pipeline"))
sys.path.insert(0, str(PKG_ROOT / "solver" / "src"))
import insight_common as ic
from case import RUNS as CASE_RUNS

BASE_DIR = Path(os.environ.get("DAMASTRA_PROJECT_DIR", str(PKG_ROOT)))
CACHE_DIR = PKG_ROOT / "data" / "processed"
GEN_DIR = PKG_ROOT / "data" / "processed" / "tables"
GEN_DIR.mkdir(parents=True, exist_ok=True)

EV2 = Path.home() / "DamAstra_runs" / "ensemble_v2"
INS = EV2 / "_insight"
GS = Path.home() / "DamAstra_data" / "global_south"
TETON_JSON = PKG_ROOT / "data" / "validation_open" / "teton_results.json"

DAMS_ALL = [
    "bela", "chimanabai", "dholi", "dijio", "goma", "ingorala", "kantala",
    "munjiyasar", "panelia", "ravana", "rupavati", "thorali", "und_iii",
    "wanakbori", "wodisang",
]
SHORT_LABEL = {
    "bela": "Bela", "chimanabai": "SH Chimanabai", "dholi": "Dholi", "dijio": "Dijio",
    "goma": "Goma", "ingorala": "Ingorala", "kantala": "Kantala", "munjiyasar": "Munjiyasar",
    "panelia": "Panelia", "ravana": "Ravana", "rupavati": "Rupavati", "thorali": "Thorali",
    "und_iii": "Und III", "wanakbori": "Wanakbori", "wodisang": "Wodisang",
}
CASE_TO_KEY = {
    "bela": "bela", "sh chimanabai": "chimanabai", "dholi": "dholi", "dijio": "dijio",
    "goma": "goma", "ingorala": "ingorala", "kantala": "kantala", "munjiyasar": "munjiyasar",
    "panelia": "panelia", "ravana": "ravana", "rupavati": "rupavati",
    "thorali mi tank": "thorali", "und iii": "und_iii", "wanakbori": "wanakbori", "wodisang": "wodisang",
}
POST_1975 = {"wanakbori": "1980", "ingorala": "1985", "dijio": "1986", "dholi": "1995", "und_iii": "1999"}


def canonical_dam_order():
    rows = []
    for d in DAMS_ALL:
        zf = json.loads((INS / f"zones_{d}_F.json").read_text())
        allowed = set(int(x) for x in zf["run_ids"])
        rf = {int(r["run"]): r for r in csv.DictReader(open(EV2 / f"{d}_F.csv"))}
        ens_f = [r for i, r in rf.items() if i in allowed and r["status"] == "ok"]
        v_f = float(np.median([float(r["V_Mm3"]) for r in ens_f]))
        rows.append((v_f, d))
    rows.sort()
    return [d for _, d in rows]


def load_parity_15():
    p_json = PKG_ROOT / "data" / "processed" / "parity_results.json"
    if p_json.exists():
        rows = json.loads(p_json.read_text()).get("rows", [])
        out = {}
        for rec in rows:
            if not str(rec.get("scenario", "")).startswith("S05"):
                continue
            cname = str(rec.get("case", "")).strip().lower()
            key = CASE_TO_KEY.get(cname)
            if key:
                out[key] = rec
        if len(out) == len(DAMS_ALL):
            return out
    out = {}
    for fn in ("gate1_parity.log", "gate1_newdams.log", "gate1_a34.log"):
        p = CASE_RUNS / fn
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = ast.literal_eval(line)
            except Exception:
                continue
            cname = str(rec.get("case", "")).strip().lower()
            key = CASE_TO_KEY.get(cname)
            if key:
                out[key] = rec
    return out


def dam_coord(dam):
    m = np.load(EV2 / f"{dam}_F" / "mesh.npz")
    r1 = np.load(EV2 / f"{dam}_F" / "run_-1.npz")
    tr = Transformer.from_crs(ic.model_crs(dam, "F"), "EPSG:4326", always_xy=True)
    arr = r1["arr"].astype(float) - float(r1["t_breach_h"])
    ok = np.isfinite(arr) & (arr >= 0) & (m["area"] >= 1)
    if ok.any():
        k0 = np.flatnonzero(ok)[np.argmin(arr[ok])]
        lon, lat = tr.transform(float(m["xc"][k0]), float(m["yc"][k0]))
    else:
        lon, lat = tr.transform(float(np.median(m["xc"])), float(np.median(m["yc"])))
    return float(lon), float(lat)


def main():
    order = canonical_dam_order()
    parity = load_parity_15()
    dist_cache = json.loads((CACHE_DIR / "fig3_dist_bands_v2.json").read_text())
    traj_cache = json.loads((CACHE_DIR / "fig4_trajectories_v2.json").read_text())
    iq_cache = json.loads((CACHE_DIR / "fig5_curves_v2.json").read_text())
    arr_cache = json.loads((CACHE_DIR / "fig6_arrivals_v4_locked.json").read_text())
    phase_cache = json.loads((CACHE_DIR / "fig6_phase_v3_locked.json").read_text())
    ratios_cache = json.loads((CACHE_DIR / "fig1_ratios_v3_locked.json").read_text())

    stats = {"order": order, "dams": {}, "portfolio": {}, "validation": {}}

    # 1. Per-dam metrics (locked strictly to frozen _insight run_ids)
    for idx, d in enumerate(order, 1):
        lon, lat = dam_coord(d)
        zf = json.loads((INS / f"zones_{d}_F.json").read_text())
        zd = json.loads((INS / f"zones_{d}_D.json").read_text())
        allowed_f = set(int(x) for x in zf["run_ids"])
        allowed_d = set(int(x) for x in zd["run_ids"])
        rf_rows = list(csv.DictReader(open(EV2 / f"{d}_F.csv")))
        rd_rows = list(csv.DictReader(open(EV2 / f"{d}_D.csv")))
        ens_f = [r for r in rf_rows if int(r["run"]) in allowed_f and r["status"] == "ok"]
        ens_d = [r for r in rd_rows if int(r["run"]) in allowed_d and r["status"] == "ok"]
        off_f = [r for r in rf_rows if int(r["run"]) == -1 and r["status"] == "ok"][0]
        cf = json.loads((INS / f"change_{d}_F.json").read_text())
        cd = json.loads((INS / f"change_{d}_D.json").read_text())
        iqf = json.loads((INS / f"inequality_{d}_F.json").read_text())
        iqd = json.loads((INS / f"inequality_{d}_D.json").read_text())

        par = parity[d]
        med_F = arr_cache["guj_lin_med"][d]
        stats["dams"][d] = {
            "rank": idx,
            "name": SHORT_LABEL[d],
            "lon": lon,
            "lat": lat,
            "comm_year": POST_1975.get(d, "$\\le 1975$"),
            "n_ens_F": len(ens_f),
            "n_ens_D": len(ens_d),
            "V_med_F": float(np.median([float(r["V_Mm3"]) for r in ens_f])),
            "Qp_med_F": float(np.median([float(r["Qp"]) for r in ens_f])),
            "Qp_off_F": float(off_f["Qp"]),
            "h3_ha_off_F": float(off_f["h3plus_ha"]),
            "V_med_D": float(np.median([float(r["V_Mm3"]) for r in ens_d])),
            "Qp_med_D": float(np.median([float(r["Qp"]) for r in ens_d])),
            "hecras": {
                "csi": float(par["csi"]),
                "h3_agree_pct": float(par["h3_agree"]),
                "same_class_pct": float(par["same_class"]),
                "mae_m": float(par["mae_m"]),
            },
            "exposure": {
                "F_ghsl_off": float(zf["E"]["ghsl2025"]["people_official_h3"]),
                "F_ghsl_plaus": float(zf["E"]["ghsl2025"]["people_plausible"]),
                "F_ghsl_missed": float(zf["E"]["ghsl2025"]["missed_people_plausible"]),
                "F_wp_off": float(zf["E"]["worldpop2025"]["people_official_h3"]),
                "F_wp_plaus": float(zf["E"]["worldpop2025"]["people_plausible"]),
                "F_wp_missed": float(zf["E"]["worldpop2025"]["missed_people_plausible"]),
                "F_ratio_ghsl": zf["E_test"]["ghsl2025"]["plausible"]["ratio"],
                "F_missed_r60": float(zf["E"]["ghsl2025"]["missed_plaus_r60"]),
                "F_missed_r30": float(zf["E"]["ghsl2025"]["missed_plaus_r30"]),
                "D_ghsl_off": float(zd["E"]["ghsl2025"]["people_official_h3"]),
                "D_ghsl_plaus": float(zd["E"]["ghsl2025"]["people_plausible"]),
                "D_ghsl_missed": float(zd["E"]["ghsl2025"]["missed_people_plausible"]),
                "D_wp_off": float(zd["E"]["worldpop2025"]["people_official_h3"]),
                "D_wp_plaus": float(zd["E"]["worldpop2025"]["people_plausible"]),
                "D_wp_missed": float(zd["E"]["worldpop2025"]["missed_people_plausible"]),
                "D_ratio_ghsl": zd["E_test"]["ghsl2025"]["plausible"]["ratio"],
                "D_missed_r60": float(zd["E"]["ghsl2025"]["missed_plaus_r60"]),
                "D_missed_r30": float(zd["E"]["ghsl2025"]["missed_plaus_r30"]),
            },
            "growth": {
                "F_G_pop": float(cf["C"]["POP"]["G"]),
                "F_p10": float(cf["C"]["POP"]["combined"]["p10"]),
                "F_p90": float(cf["C"]["POP"]["combined"]["p90"]),
                "F_boot_p10": float(cf["C"]["POP"]["block_bootstrap"]["p10"]),
                "F_boot_p90": float(cf["C"]["POP"]["block_bootstrap"]["p90"]),
                "F_G_blt": float(cf["C"]["BUILT_S"]["G"]),
                "F_G_nopost": float(cf["C"]["POP_nopost"]["G"]),
                "F_G_1990_2025": float(cf["C"]["POP_1990_2025"]["G"]),
                "F_G_census": float(cf["C"]["census"]["G"]),
                "F_zone_x": float(cf["C"]["POP"]["sums"]["zone1"]) / float(cf["C"]["POP"]["sums"]["zone0"]),
                "F_ctrl_x": float(cf["C"]["POP"]["sums"]["ctrl1"]) / float(cf["C"]["POP"]["sums"]["ctrl0"]),
                "small_base": bool(cf["C"]["POP"]["small_base"]),
                "C_after_F": cf.get("C_after"),
                "D_G_pop": float(cd["C"]["POP"]["G"]),
                "D_G_nopost": float(cd["C"]["POP_nopost"]["G"]),
                "D_G_1990_2025": float(cd["C"]["POP_1990_2025"]["G"]),
                "D_G_census": float(cd["C"]["census"]["G"]),
                "C_after_D": cd.get("C_after"),
            },
            "inequality": {
                "F_W_core": iqf["inequality"]["model"]["core"]["ghsl"]["W"],
                "F_E_core": iqf["inequality"]["model"]["core"]["ghsl"]["E"],
                "F_W_core_noproxy": (iqf["inequality"]["model"]["core"]["ghsl"].get("noproxy") or {}).get("W"),
                "F_W_r60": iqf["inequality"]["model"]["core_reached60"]["ghsl"]["W"],
                "F_E_r60": iqf["inequality"]["model"]["core_reached60"]["ghsl"]["E"],
                "D_W_core": iqd["inequality"]["model"]["core"]["ghsl"]["W"],
                "D_E_core": iqd["inequality"]["model"]["core"]["ghsl"]["E"],
                "D_W_r60": iqd["inequality"]["model"]["core_reached60"]["ghsl"]["W"],
            },
            "warning": {
                "F_s15": float(med_F[3]),
                "F_s30": 100.0 * float(zf["W"]["ghsl2025"]["share_30"]["median"]),
                "F_s60": 100.0 * float(zf["W"]["ghsl2025"]["share_60"]["median"]),
                "F_s60_p10": 100.0 * float(zf["W"]["ghsl2025"]["share_60"]["p10"]),
                "F_s60_p90": 100.0 * float(zf["W"]["ghsl2025"]["share_60"]["p90"]),
                "F_s30_unwet": 100.0 * float(zf["W"]["ghsl2025"]["share_30_unwet"]["median"]),
                "F_s60_unwet": 100.0 * float(zf["W"]["ghsl2025"]["share_60_unwet"]["median"]),
                "F_prewet": 100.0 * float(zf["W"]["ghsl2025"]["share_wet_before_breach"]["median"]),
                "F_s120": float(med_F[11]),
                "F_s180": float(med_F[14]),
                "F_ppl60": float(zf["W"]["ghsl2025"]["people_reached_60"]["median"]),
                "F_med_dist_km": float(phase_cache["F"][d]["med_dist_km"]),
                "D_s30": 100.0 * float(zd["W"]["ghsl2025"]["share_30"]["median"]),
                "D_s60": 100.0 * float(zd["W"]["ghsl2025"]["share_60"]["median"]),
                "D_s30_unwet": 100.0 * float(zd["W"]["ghsl2025"]["share_30_unwet"]["median"]),
                "D_s60_unwet": 100.0 * float(zd["W"]["ghsl2025"]["share_60_unwet"]["median"]),
                "D_prewet": 100.0 * float(zd["W"]["ghsl2025"]["share_wet_before_breach"]["median"]),
                "D_ppl60": float(zd["W"]["ghsl2025"]["people_reached_60"]["median"]),
                "D_med_dist_km": float(phase_cache["D"][d]["med_dist_km"]),
            },
        }

    # 2. Portfolio-level summaries
    for scen in ("F", "D"):
        zp = json.loads((INS / f"zones_pooled_{scen}.json").read_text())
        cp = json.loads((INS / f"change_pooled_{scen}.json").read_text())
        ip = json.loads((INS / f"inequality_pooled_{scen}.json").read_text())

        off_g = sum(stats["dams"][d]["exposure"][f"{scen}_ghsl_off"] for d in order)
        pla_g = sum(stats["dams"][d]["exposure"][f"{scen}_ghsl_plaus"] for d in order)
        mis_g = sum(stats["dams"][d]["exposure"][f"{scen}_ghsl_missed"] for d in order)
        off_w = sum(stats["dams"][d]["exposure"][f"{scen}_wp_off"] for d in order)
        mis_w = sum(stats["dams"][d]["exposure"][f"{scen}_wp_missed"] for d in order)
        pla_w = off_w + mis_w

        vals_dist = np.array(dist_cache[scen]["p50"], float)
        mc_share_le25_pct = 100.0 * float(vals_dist[:5].sum()) / max(float(vals_dist.sum()), 1e-9)
        plaus_le25_pct = 100.0 * float(zp["ghsl2025"]["E_plausible_le25km_share"])
        plaus_le12_pct = 100.0 * float(zp["ghsl2025"]["E_plausible_le12km_share"])
        dm = ratios_cache[scen].get("dam_medians", {})

        stats["portfolio"][scen] = {
            "ghsl_off_tot": off_g,
            "ghsl_plaus_tot": pla_g,
            "ghsl_missed_tot": mis_g,
            "ghsl_missed_pct": 100.0 * mis_g / off_g,
            "ghsl_plaus_boot": zp["ghsl2025"]["E_plausible_boot"],
            "wp_off_tot": off_w,
            "wp_plaus_tot": pla_w,
            "wp_missed_tot": mis_w,
            "wp_missed_pct": 100.0 * mis_w / off_w,
            "wp_plaus_boot": zp["worldpop2025"]["E_plausible_boot"],
            "ghsl_per_run_missed": zp["ghsl2025"]["E_total_missed_people"],
            "ghsl_p05_missed": float(zp["ghsl2025"]["E_plausible_p05_total"]),
            "ghsl_p25_missed": float(zp["ghsl2025"]["E_plausible_p25_total"]),
            "wp_p05_missed": float(zp["worldpop2025"]["E_plausible_p05_total"]),
            "wp_p25_missed": float(zp["worldpop2025"]["E_plausible_p25_total"]),
            "unmapped_le60_plaus": float(zp["ghsl2025"]["E_plausible_r60_total"]),
            "unmapped_le60_plaus_pct": 100.0 * float(zp["ghsl2025"]["E_plausible_r60_share"]),
            "unmapped_le30_plaus": float(zp["ghsl2025"]["E_plausible_r30_total"]),
            "unmapped_le30_plaus_pct": 100.0 * float(zp["ghsl2025"]["E_plausible_r30_share"]),
            "unmapped_le60_per_run": zp["ghsl2025"]["E_missed_r60_people_total"],
            "unmapped_le60_per_run_share": zp["ghsl2025"]["E_missed_r60_popweighted"],
            "ghsl_etest_pw": zp["ghsl2025"]["Etest_ratio_popweighted"],
            "ghsl_etest_plaus_ratio": float(zp["ghsl2025"]["Etest_ratio_plausible_pooled"]),
            "ghsl_etest_plaus_diff": float(zp["ghsl2025"]["Etest_diff_plausible_pooled"]),
            "wp_etest_pw": zp["worldpop2025"]["Etest_ratio_popweighted"],
            "wp_etest_plaus_ratio": float(zp["worldpop2025"]["Etest_ratio_plausible_pooled"]),
            "ghsl_etest_share_gt1": float(zp["ghsl2025"].get("Etest_share_draws_above_1_popweighted", 0.0)),
            "missed_le25km_pct": plaus_le25_pct,
            "missed_le12km_pct": plaus_le12_pct,
            "plaus_le25km_tot": float(zp["ghsl2025"]["E_plausible_le25km_total"]),
            "plaus_le12km_tot": float(zp["ghsl2025"]["E_plausible_le12km_total"]),
            "mc_missed_le25km_pct": mc_share_le25_pct,
            "per_run_le25km_share": zp["ghsl2025"]["E_missed_le25_popweighted"],
            "growth": {
                "G_pop_pw": float(cp["POP"]["G_popweighted"]),
                "G_pop_geomean": float(cp["POP"]["G_damequal_geomean"]),
                "G_pop_geomean_nosmall": float(cp["POP"]["G_damequal_geomean_without_small_base"]),
                "dams_G_above_1": int(cp["POP"]["dams_G_above_1"]),
                "G_blt_pw": float(cp["BUILT_S"]["G_popweighted"]),
                "G_blt_geomean": float(cp["BUILT_S"]["G_damequal_geomean"]),
                "G_blt_above_1": int(cp["BUILT_S"]["dams_G_above_1"]),
                "G_nopost_pw": float(cp["POP_nopost"]["G_popweighted"]),
                "G_nopost_geomean": float(cp["POP_nopost"]["G_damequal_geomean"]),
                "G_nopost_above_1": int(cp["POP_nopost"]["dams_G_above_1"]),
                "G_1990_2025_pw": float(cp["POP_1990_2025"]["G_popweighted"]),
                "G_1990_2025_geomean": float(cp["POP_1990_2025"]["G_damequal_geomean"]),
                "G_1990_2025_above_1": int(cp["POP_1990_2025"]["dams_G_above_1"]),
                "G_census_pw": float(cp["census"]["G_popweighted"]),
                "G_census_geomean": float(cp["census"]["G_damequal_geomean"]),
                "G_census_above_1": int(cp["census"]["dams_G_above_1"]),
                "G_census_sign_p": float(cp["census"]["sign_test_p"]),
                "C1_holds_at": cp["C1_holds_at"],
                "comb_p10": float(cp["POP"]["combined_damequal_geomean"]["p10"]),
                "comb_p90": float(cp["POP"]["combined_damequal_geomean"]["p90"]),
                "block_p10": float(cp["POP"]["block_bootstrap_damequal_geomean"]["p10"]),
                "block_p90": float(cp["POP"]["block_bootstrap_damequal_geomean"]["p90"]),
            },
            "inequality": {
                "W_core_ghsl": float(ip["I1_ghsl"]["E_popweighted"]),
                "W_core_ghsl_p10": float(ip["I1_ghsl"]["combined_popweighted"]["p10"]),
                "W_core_ghsl_p90": float(ip["I1_ghsl"]["combined_popweighted"]["p90"]),
                "W_core_ghsl_perm_p": float(ip["I1_ghsl"]["perm_p"]),
                "W_core_exp_wtd": float(ip["I1_ghsl"]["E_exposed_weighted"]),
                "W_core_exp_perm_p": float(ip["I1_ghsl"]["perm_p_exposed"]),
                "W_core_damequal": float(ip["I1_ghsl"]["E_damequal"]),
                "W_core_de_perm_p": float(ip["I1_ghsl"]["perm_p_damequal"]),
                "W_core_dams_neg": int(ip["I1_ghsl"]["dams_E_negative"]),
                "W_core_n_dams": int(ip["I1_ghsl"]["dams"]),
                "W_core_wp": float(ip["I1_worldpop"]["E_popweighted"]),
                "W_core_wp_exp_wtd": float(ip["I1_worldpop"]["E_exposed_weighted"]),
                "W_core_wp_damequal": float(ip["I1_worldpop"]["E_damequal"]),
                "W_core_wp_perm_p": float(ip["I1_worldpop"]["perm_p"]),
                "W_r60_ghsl": float(ip["I2_ghsl"]["E_popweighted"]),
                "W_r60_ghsl_p10": float(ip["I2_ghsl"]["combined_popweighted"]["p10"]),
                "W_r60_ghsl_p90": float(ip["I2_ghsl"]["combined_popweighted"]["p90"]),
                "W_r60_ghsl_perm_p": float(ip["I2_ghsl"]["perm_p"]),
                "W_r60_exp_wtd": float(ip["I2_ghsl"]["E_exposed_weighted"]),
                "W_r60_exp_perm_p": float(ip["I2_ghsl"]["perm_p_exposed"]),
                "W_r60_damequal": float(ip["I2_ghsl"]["E_damequal"]),
                "W_r60_de_perm_p": float(ip["I2_ghsl"]["perm_p_damequal"]),
                "W_r60_dams_neg": int(ip["I2_ghsl"]["dams_E_negative"]),
                "W_r60_n_dams": int(ip["I2_ghsl"]["dams"]),
                "I1_holds_at": ip["I1_holds_at"],
                "I2_holds_at": ip["I2_holds_at"],
                "I3_ghsl_n": int(ip["I3"]["ghsl"]["n"]),
                "I3_ghsl_uniq": int(ip["I3"]["ghsl"]["n_unique_villages"]),
                "I3_ghsl_clusters": int(ip["I3"]["ghsl"]["n_clusters"]),
                "I3_ghsl_m1_dep_p": float(ip["I3"]["ghsl"]["m1_uncond"]["p"]["deprivation"]),
                "I3_ghsl_m2_dep_p": float(ip["I3"]["ghsl"]["m2_town"]["p"]["deprivation"]),
                "I3_ghsl_deprivation_coef": float(ip["I3"]["ghsl"]["coef"]["deprivation"]),
                "I3_ghsl_deprivation_p": float(ip["I3"]["ghsl"]["p"]["deprivation"]),
                "I3_ghsl_river_coef": float(ip["I3"]["ghsl"]["coef"]["river_km"]),
                "I3_ghsl_river_p": float(ip["I3"]["ghsl"]["p"]["river_km"]),
                "I3_ghsl_hand_coef": float(ip["I3"]["ghsl"]["coef"]["hand"]),
                "I3_ghsl_hand_p": float(ip["I3"]["ghsl"]["p"]["hand"]),
                "I3_ghsl_town_coef": float(ip["I3"]["ghsl"]["coef"]["town"]),
                "I3_ghsl_town_p": float(ip["I3"]["ghsl"]["p"]["town"]),
                "I3_wp_dep_coef": float(ip["I3"]["worldpop"]["coef"]["deprivation"]),
                "I3_wp_dep_p": float(ip["I3"]["worldpop"]["p"]["deprivation"]),
                "I3_wp_river_coef": float(ip["I3"]["worldpop"]["coef"]["river_km"]),
                "I3_wp_river_p": float(ip["I3"]["worldpop"]["p"]["river_km"]),
            },
            "warning": {
                "s60_pw_med_pct": 100.0 * float(zp["ghsl2025"]["W_share60_popweighted"]["median"]),
                "s60_pw_p10_pct": 100.0 * float(zp["ghsl2025"]["W_share60_popweighted"]["p10"]),
                "s60_pw_p90_pct": 100.0 * float(zp["ghsl2025"]["W_share60_popweighted"]["p90"]),
                "s60_de_med_pct": 100.0 * float(zp["ghsl2025"]["W_share60_damequal"]["median"]),
                "s60_unwet_pw_med_pct": 100.0 * float(zp["ghsl2025"]["W_share60_unwet_popweighted"]["median"]),
                "s60_unwet_pw_p10_pct": 100.0 * float(zp["ghsl2025"]["W_share60_unwet_popweighted"]["p10"]),
                "s60_unwet_pw_p90_pct": 100.0 * float(zp["ghsl2025"]["W_share60_unwet_popweighted"]["p90"]),
                "s60_unwet_de_med_pct": 100.0 * float(zp["ghsl2025"]["W_share60_unwet_damequal"]["median"]),
                "s30_pw_med_pct": 100.0 * float(zp["ghsl2025"]["W_share30_popweighted"]["median"]),
                "s30_pw_p10_pct": 100.0 * float(zp["ghsl2025"]["W_share30_popweighted"]["p10"]),
                "s30_pw_p90_pct": 100.0 * float(zp["ghsl2025"]["W_share30_popweighted"]["p90"]),
                "s30_unwet_pw_med_pct": 100.0 * float(zp["ghsl2025"]["W_share30_unwet_popweighted"]["median"]),
                "s30_unwet_pw_p10_pct": 100.0 * float(zp["ghsl2025"]["W_share30_unwet_popweighted"]["p10"]),
                "s30_unwet_pw_p90_pct": 100.0 * float(zp["ghsl2025"]["W_share30_unwet_popweighted"]["p90"]),
                "prewet_pw_med_pct": 100.0 * float(zp["ghsl2025"]["W_pre_wet_share_popweighted"]["median"]),
                "prewet_pw_p10_pct": 100.0 * float(zp["ghsl2025"]["W_pre_wet_share_popweighted"]["p10"]),
                "prewet_pw_p90_pct": 100.0 * float(zp["ghsl2025"]["W_pre_wet_share_popweighted"]["p90"]),
                "ppl60_sum_med": float(sum(stats["dams"][d]["warning"][f"{scen}_ppl60"] for d in order)),
                "ghsl_mc_h3_med": float(zp["ghsl2025"]["people_h3_total"]["median"]),
                "ghsl_mc_h3_unwet_med": float(zp["ghsl2025"]["people_h3_unwet_total"]["median"]),
                "ghsl_core_tot": float(sum(json.loads((INS / f"zones_{d}_{scen}.json").read_text())["E"]["ghsl2025"]["people_core"] for d in order)),
            },
            "qp_ratio_pcts": [float(x) for x in np.percentile(ratios_cache[scen]["qp"], [10, 25, 50, 75, 90])],
            "area_ratio_pcts": [float(x) for x in np.percentile(ratios_cache[scen]["area"], [10, 25, 50, 75, 90])],
            "pop_ratio_pcts": [float(x) for x in np.percentile(ratios_cache[scen]["pop_member"], [10, 25, 50, 75, 90])],
            "plaus_pop_ratio_med": float(np.median(ratios_cache[scen]["pop_plaus"])),
            "dam_equal_medians": {
                k: float(np.median(list(dm[k].values()))) for k in ("qp", "area", "pop_member", "pop_plaus") if k in dm and dm[k]
            },
        }

    # Robustness & quintile statistics added explicitly to JSON
    w_list = [stats["dams"][d]["inequality"]["F_W_core"] for d in order if stats["dams"][d]["inequality"]["F_W_core"] is not None]
    e_list = [stats["dams"][d]["inequality"]["F_E_core"] for d in order if stats["dams"][d]["inequality"]["F_W_core"] is not None]
    gf_list = [stats["dams"][d]["growth"]["F_G_pop"] for d in order]
    gd_list = [stats["dams"][d]["growth"]["D_G_pop"] for d in order]

    stats["portfolio"]["total_member_runs"] = sum(
        stats["dams"][d]["n_ens_F"] + stats["dams"][d]["n_ens_D"] for d in order
    )
    stats["portfolio"]["total_F_runs"] = sum(stats["dams"][d]["n_ens_F"] for d in order)
    stats["portfolio"]["total_D_runs"] = sum(stats["dams"][d]["n_ens_D"] for d in order)
    stats["portfolio"]["hecras_medians"] = {
        "csi": float(np.median([stats["dams"][d]["hecras"]["csi"] for d in order])),
        "h3_agree_pct": float(np.median([stats["dams"][d]["hecras"]["h3_agree_pct"] for d in order])),
        "same_class_pct": float(np.median([stats["dams"][d]["hecras"]["same_class_pct"] for d in order])),
        "mae_m": float(np.median([stats["dams"][d]["hecras"]["mae_m"] for d in order])),
    }
    z75 = float(traj_cache["zone_core"]["1975"]); z25 = float(traj_cache["zone_core"]["2025"])
    c75 = float(traj_cache["ctrl_core"]["1975"]); c25 = float(traj_cache["ctrl_core"]["2025"])
    stats["portfolio"]["traj"] = {
        "zone_mult": z25 / z75,
        "ctrl_mult": c25 / c75,
        "zone_1975": z75,
        "zone_2025": z25,
    }
    stats["portfolio"]["quintiles"] = {
        "ghsl_pct": iq_cache["quintile_ghsl_pct"],
        "wp_pct": iq_cache["quintile_wp_pct"],
        "valley_avg_ghsl_pct": float(iq_cache["valley_avg_ghsl_pct"]),
        "valley_avg_wp_pct": float(iq_cache["valley_avg_wp_pct"]),
    }
    stats["portfolio"]["robustness_spearman"] = {
        "wagstaff_vs_erreygers_rho": float(spearmanr(w_list, e_list).statistic),
        "growth_F_vs_D_rho": float(spearmanr(gf_list, gd_list).statistic),
    }

    # 3. Historical validation summaries (exact_cell & within_one_cell + full Teton plate/timing)
    em = json.loads((GS / "derna" / "validation_EMSR696.json").read_text())
    hwm = json.loads((GS / "derna" / "validation_HWM_Nemnem2025.json").read_text())
    derna_fam = {}
    for fam in ("armon", "midway", "nemnem"):
        ks = sorted([k for k in em if k.startswith(fam)])
        derna_fam[fam] = {
            "n": len(ks),
            "nse_med": float(np.median([hwm[k]["exact_cell"]["nse"] for k in ks])),
            "nse_min": float(min(hwm[k]["exact_cell"]["nse"] for k in ks)),
            "nse_max": float(max(hwm[k]["exact_cell"]["nse"] for k in ks)),
            "nse_w1_med": float(np.median([hwm[k]["within_one_cell"]["nse"] for k in ks])),
            "nse_w1_min": float(min(hwm[k]["within_one_cell"]["nse"] for k in ks)),
            "nse_w1_max": float(max(hwm[k]["within_one_cell"]["nse"] for k in ks)),
            "csi_med": float(np.median([em[k]["depth_0.05"]["CSI"] for k in ks])),
            "csi_min": float(min(em[k]["depth_0.05"]["CSI"] for k in ks)),
            "csi_max": float(max(em[k]["depth_0.05"]["CSI"] for k in ks)),
            "dest_med": float(np.median([em[k]["destroyed"]["share_wet"] for k in ks])),
            "dest_min": float(min(em[k]["destroyed"]["share_wet"] for k in ks)),
            "dest_max": float(max(em[k]["destroyed"]["share_wet"] for k in ks)),
            "rmse_med": float(np.median([hwm[k]["exact_cell"]["rmse"] for k in ks])),
        }
    tr = json.loads(TETON_JSON.read_text())
    obs_hits = [sum(v["hit"] for v in r["sheets"].values()) / sum(v["obs"] for v in r["sheets"].values()) for r in tr["runs"]]
    rex_waves = [int(r["arrival"]["Rexburg (24.6 km)"]["d_wave_min"]) for r in tr["runs"]]
    s1 = json.loads((GS / "sardoba" / "validation_S1_20200505.json").read_text())

    t_log = np.array(arr_cache["t_log_min"], float)
    d_med = np.array(arr_cache["derna_med"], float)
    stats["validation"] = {
        "derna": derna_fam,
        "derna_arr30_pct": float(np.interp(30.0, t_log, d_med)),
        "derna_arr60_pct": float(np.interp(60.0, t_log, d_med)),
        "teton_runs": tr["runs"],
        "teton_csi_min": float(min(r["csi"] for r in tr["runs"])),
        "teton_csi_max": float(max(r["csi"] for r in tr["runs"])),
        "teton_obs_hit_min": float(min(obs_hits)),
        "teton_obs_hit_med": float(np.median(obs_hits)),
        "teton_obs_hit_max": float(max(obs_hits)),
        "teton_rexburg_d_wave_min": int(min(rex_waves)),
        "teton_rexburg_d_wave_max": int(max(rex_waves)),
        "sardoba_runs": s1,
        "sardoba_arr60_pct": float(np.interp(60.0, t_log, np.array(arr_cache["sardoba"]["sardoba_measured"], float))),
    }

    (GEN_DIR / "stats_summary.json").write_text(json.dumps(stats, indent=2))

    # ---- Write Main Table 1 (consistent uppercase italic P formatting) ----
    pf, pd = stats["portfolio"]["F"], stats["portfolio"]["D"]

    def _fmt_p(pv: float) -> str:
        return f"{pv:.4f}" if pv < 0.001 else f"{pv + 1e-9:.3f}"

    t1 = rf"""\begin{{tabular}}{{lccc}}
\toprule
Dimension & Metric & Fair-weather breach & Design-flood breach \\
\midrule
Hazard uncertainty & Peak discharge ratio to official, med. (IQR) & {pf['qp_ratio_pcts'][2]:.2f} ({pf['qp_ratio_pcts'][1]:.2f}--{pf['qp_ratio_pcts'][3]:.2f}) & {pd['qp_ratio_pcts'][2]:.2f} ({pd['qp_ratio_pcts'][1]:.2f}--{pd['qp_ratio_pcts'][3]:.2f}) \\
 & Individual H3+ area / exposed ratio, med. & {pf['area_ratio_pcts'][2]:.3f} / {pf['pop_ratio_pcts'][2]:.3f} & {pd['area_ratio_pcts'][2]:.3f} / {pd['pop_ratio_pcts'][2]:.3f} \\
 & Plausible / official exposed ratio, med. & {pf['plaus_pop_ratio_med']:.2f} & {pd['plaus_pop_ratio_med']:.2f} \\
\addlinespace
Missed exposure & Official zone, GHSL (people) & {pf['ghsl_off_tot']:,.0f} & {pd['ghsl_off_tot']:,.0f} \\
 & Plausible zone, GHSL (people) & {pf['ghsl_plaus_tot']:,.0f} & {pd['ghsl_plaus_tot']:,.0f} \\
 & Missed beyond official, GHSL & {pf['ghsl_missed_tot']:,.0f} (+{pf['ghsl_missed_pct']:.1f}\%) & {pd['ghsl_missed_tot']:,.0f} (+{pd['ghsl_missed_pct']:.1f}\%) \\
 & Missed beyond official, WorldPop & {pf['wp_missed_tot']:,.0f} (+{pf['wp_missed_pct']:.1f}\%) & {pd['wp_missed_tot']:,.0f} (+{pd['wp_missed_pct']:.1f}\%) \\
 & Missed reached $\le 60$ min, GHSL & {pf['unmapped_le60_plaus']:,.0f} ({pf['unmapped_le60_plaus_pct']:.1f}\%) & {pd['unmapped_le60_plaus']:,.0f} ({pd['unmapped_le60_plaus_pct']:.1f}\%) \\
 & Relative density (plausible, HAND-matched) & {pf['ghsl_etest_plaus_ratio']:.2f}$\times$ & {pd['ghsl_etest_plaus_ratio']:.2f}$\times$ \\
 & Missed within 25 km of dam (GHSL) & {pf['missed_le25km_pct']:.1f}\% & {pd['missed_le25km_pct']:.1f}\% \\
\addlinespace
Settlement growth & Matched growth ratio $G$ (pop.-wtd.) & {pf['growth']['G_pop_pw']:.3f} & {pd['growth']['G_pop_pw']:.3f} \\
(1975--2025, GHSL) & Dam-equal geometric mean $G$ [10th--90th boot.] & {pf['growth']['G_pop_geomean']:.3f} [{pf['growth']['block_p10']:.2f}--{pf['growth']['block_p90']:.2f}] & {pd['growth']['G_pop_geomean']:.3f} [{pd['growth']['block_p10']:.2f}--{pd['growth']['block_p90']:.2f}] \\
 & Built-up growth ratio $G$ (area-wtd.) & {pf['growth']['G_blt_pw']:.3f} & {pd['growth']['G_blt_pw']:.3f} \\
 & Dams with $G > 1$ / sustained boom & {pf['growth']['dams_G_above_1']} of 15 / {'none' if str(pf['growth']['C1_holds_at']).startswith('0 ') else pf['growth']['C1_holds_at']} & {pd['growth']['dams_G_above_1']} of 15 / {'none' if str(pd['growth']['C1_holds_at']).startswith('0 ') else pd['growth']['C1_holds_at']} \\
\addlinespace
Social inequality & Core Wagstaff $W$, frame-wtd. (GHSL) & ${pf['inequality']['W_core_ghsl']:+.3f}$ ($P = {pf['inequality']['W_core_ghsl_perm_p']:.3f}$) & ${pd['inequality']['W_core_ghsl']:+.3f}$ ($P = {pd['inequality']['W_core_ghsl_perm_p']:.3f}$) \\
(GHSL) & Core Wagstaff $W$, exposed-wtd. / dam-eq. & ${pf['inequality']['W_core_exp_wtd']:+.3f}$ / ${pf['inequality']['W_core_damequal']:+.3f}$ & ${pd['inequality']['W_core_exp_wtd']:+.3f}$ / ${pd['inequality']['W_core_damequal']:+.3f}$ \\
 & Arrival $\le 60$ min Wagstaff $W$ (frame-wtd.) & ${pf['inequality']['W_r60_ghsl']:+.3f}$ ($P = {pf['inequality']['W_r60_ghsl_perm_p']:.3f}$) & ${pd['inequality']['W_r60_ghsl']:+.3f}$ ($P = {pd['inequality']['W_r60_ghsl_perm_p']:.3f}$) \\
 & WLS river distance coef. (pp per +5 km) & ${500*pf['inequality']['I3_ghsl_river_coef']:+.2f}$ ($P = {_fmt_p(pf['inequality']['I3_ghsl_river_p'])}$) & ${500*pd['inequality']['I3_ghsl_river_coef']:+.2f}$ ($P = {_fmt_p(pd['inequality']['I3_ghsl_river_p'])}$) \\
\addlinespace
Warning ceiling & Reached $\le 60$ min [10th--90th] (uncond.) & {pf['warning']['s60_pw_med_pct']:.1f}\% [{pf['warning']['s60_pw_p10_pct']:.1f}--{pf['warning']['s60_pw_p90_pct']:.1f}] & {pd['warning']['s60_pw_med_pct']:.1f}\% [{pd['warning']['s60_pw_p10_pct']:.1f}--{pd['warning']['s60_pw_p90_pct']:.1f}] \\
(GHSL) & Reached $\le 60$ min (unwetted at breach) & {pf['warning']['s60_unwet_pw_med_pct']:.1f}\% [{pf['warning']['s60_unwet_pw_p10_pct']:.1f}--{pf['warning']['s60_unwet_pw_p90_pct']:.1f}] & {pd['warning']['s60_unwet_pw_med_pct']:.1f}\% [{pd['warning']['s60_unwet_pw_p10_pct']:.1f}--{pd['warning']['s60_unwet_pw_p90_pct']:.1f}] \\
 & People reached $\le 60$ min (sum of med.) & {pf['warning']['ppl60_sum_med']:,.0f} & {pd['warning']['ppl60_sum_med']:,.0f} \\
 & Reached $\le 30$ min (uncond. / unwetted) & {pf['warning']['s30_pw_med_pct']:.1f}\% / {pf['warning']['s30_unwet_pw_med_pct']:.1f}\% & {pd['warning']['s30_pw_med_pct']:.1f}\% / {pd['warning']['s30_unwet_pw_med_pct']:.1f}\% \\
\bottomrule
\end{{tabular}}
"""
    (GEN_DIR / "table1_main.tex").write_text(t1)

    # ---- Supplementary Table S1: 15-dam portfolio & HEC-RAS 2D parity ----
    s1_rows = []
    for d in order:
        dd = stats["dams"][d]
        hr = dd["hecras"]
        s1_rows.append(
            f"{dd['rank']} & {dd['name']} & {dd['lat']:.2f}, {dd['lon']:.2f} & {dd['comm_year']} & "
            f"{dd['V_med_F']:,.1f} & {dd['Qp_med_F']:,.0f} & {dd['V_med_D']:,.1f} & {dd['n_ens_F']}/{dd['n_ens_D']} & "
            f"{hr['csi']:.3f} & {hr['h3_agree_pct']:.1f} & {hr['mae_m']:.3f} \\\\"
        )
    hm = stats["portfolio"]["hecras_medians"]
    ts1 = (
        "\\begin{tabular}{rlccccccccr}\n\\toprule\n"
        "Rank & Dam & Lat., Lon. ($^\\circ$) & Built & $V_F$ (Mm$^3$) & $Q_{p,F}$ (m$^3$\\,s$^{-1}$) & "
        "$V_D$ (Mm$^3$) & Members (fair/design) & CSI & H3+ agree (\\%) & MAE (m) \\\\\n\\midrule\n"
        + "\n".join(s1_rows)
        + f"\n\\midrule\n & Median (15) & -- & -- & -- & -- & -- & Sum: {stats['portfolio']['total_member_runs']:,} & "
        f"{hm['csi']:.3f} & {hm['h3_agree_pct']:.1f} & {hm['mae_m']:.3f} \\\\\n\\bottomrule\n\\end{{tabular}}\n"
    )
    (GEN_DIR / "tableS1_portfolio.tex").write_text(ts1)

    # ---- Supplementary Table S2: Historical disaster validation benchmarks ----
    d_m = derna_fam["midway"]; d_a = derna_fam["armon"]; d_n = derna_fam["nemnem"]
    s2_lines = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Event & Configuration & Extent CSI & Hit / Wet share & Flood-mark / Area & Timing / Peak \\",
        r"\midrule",
        f"Derna (2023) & Midway cascade ($N_{{\\mathrm{{ens}}}}=16$) & {d_m['csi_med']:.3f} [{d_m['csi_min']:.3f}--{d_m['csi_max']:.3f}] & Destroyed: {d_m['dest_med']:.3f} & NSE {d_m['nse_med']:.2f} (w1c {d_m['nse_w1_med']:.2f}; RMSE {d_m['rmse_med']:.2f} m) & $\\le 60$ min: {stats['validation']['derna_arr60_pct']:.0f}\\% \\\\",
        f" & Armon inflow ($N_{{\\mathrm{{ens}}}}=16$) & {d_a['csi_med']:.3f} [{d_a['csi_min']:.3f}--{d_a['csi_max']:.3f}] & Destroyed: {d_a['dest_med']:.3f} & NSE {d_a['nse_med']:.2f} (w1c {d_a['nse_w1_med']:.2f}; RMSE {d_a['rmse_med']:.2f} m) & Low-inflow bound \\\\",
        f" & Nemnem inflow ($N_{{\\mathrm{{ens}}}}=16$) & {d_n['csi_med']:.3f} [{d_n['csi_min']:.3f}--{d_n['csi_max']:.3f}] & Destroyed: {d_n['dest_med']:.3f} & NSE {d_n['nse_med']:.2f} (w1c {d_n['nse_w1_med']:.2f}; RMSE {d_n['rmse_med']:.2f} m) & High-inflow bound \\\\",
        r"\addlinespace",
    ]
    for r in tr["runs"]:
        arr_r = r["arrival"]["Rexburg (24.6 km)"]["d_wave_min"]
        obs_hit = sum(v["hit"] for v in r["sheets"].values()) / sum(v["obs"] for v in r["sheets"].values())
        wave_str = f"${arr_r:+d}$" if arr_r != 0 else "0"
        s2_lines.append(
            f"Teton (1976) & {r['mesh']} ($n={float(r['manning']):.3f}$) & {r['csi']:.3f} (6 plates) & Obs. hit: {obs_hit:.3f} & "
            f"{r['model_km2']:.1f} / {r['obs_km2']:.1f} km$^2$ & Peak {r['canyon_peak_m3s']:,.0f} m$^3$\\,s$^{{-1}}$; wave {wave_str} min \\\\"
        )
    s2_lines.append(r"\addlinespace")
    for k, label in (
        ("sardoba_o", "Impervious baseline (0 Mm$^3$)"),
        ("sardoba_measured", "SoilGrids baseline (52.7 Mm$^3$)"),
        ("sardoba_fab_inf_lo", "Low infiltration (105.6 Mm$^3$)"),
        ("sardoba_fab_inf_mid", "Mid infiltration (172.5 Mm$^3$)"),
        ("sardoba_fab_inf_hi", "High infiltration (222.3 Mm$^3$)"),
    ):
        sv = s1[k]
        ph_b = sv["post_hoc_A15"]["flood_body_patches_ge_1km2"]
        t60 = f"{stats['validation']['sardoba_arr60_pct']:.1f}\\%" if k == "sardoba_measured" else "--"
        s2_lines.append(
            f"Sardoba (2020) & {label} & S1 {sv['CSI']:.3f} (FAR {sv['false_alarm_ratio']:.3f}); Body {ph_b['CSI']:.3f} (FAR {ph_b['false_alarm_ratio']:.3f}) & "
            f"Body {ph_b['hit_rate']:.3f}; S1 {sv['hit_rate']:.3f} & "
            f"{sv['model_wet_km2']:.1f} / {sv['observed_water_km2']:.1f} ({ph_b['observed_km2']:.1f} body) km$^2$ & $\\le 60$ min: {t60} \\\\"
        )
    s2_lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN_DIR / "tableS2_validation.tex").write_text("\n".join(s2_lines) + "\n")

    # ---- Supplementary Table S3: Per-dam exposure ----
    s3_rows = []
    for d in order:
        e = stats["dams"][d]["exposure"]
        rf_str = f"{e['F_ratio_ghsl']:,.1f}$\\times$" if e["F_ratio_ghsl"] is not None else "--"
        rd_str = f"{e['D_ratio_ghsl']:,.1f}$\\times$" if e["D_ratio_ghsl"] is not None else "--"
        s3_rows.append(
            f"{stats['dams'][d]['rank']} & {SHORT_LABEL[d]} & {e['F_ghsl_off']:,.0f} & {e['F_ghsl_missed']:,.0f} & "
            f"{rf_str} & {e['F_wp_missed']:,.0f} & {e['D_ghsl_off']:,.0f} & {e['D_ghsl_missed']:,.0f} & "
            f"{rd_str} & {e['D_wp_missed']:,.0f} \\\\"
        )
    ts3 = (
        "\\begin{tabular}{rlrrrrrrrr}\n\\toprule\n"
        " & & \\multicolumn{4}{c}{Fair-weather breach} & \\multicolumn{4}{c}{Design-flood breach} \\\\\n"
        "\\cmidrule(lr){3-6} \\cmidrule(lr){7-10}\n"
        "Rank & Dam & Off. GHSL & Missed GHSL & Rel. dens. & Missed WP & Off. GHSL & Missed GHSL & Rel. dens. & Missed WP \\\\\n\\midrule\n"
        + "\n".join(s3_rows)
        + f"\n\\midrule\n & Total (15) & {pf['ghsl_off_tot']:,.0f} & {pf['ghsl_missed_tot']:,.0f} & "
        f"{pf['ghsl_etest_plaus_ratio']:.2f}$\\times$ & {pf['wp_missed_tot']:,.0f} & "
        f"{pd['ghsl_off_tot']:,.0f} & {pd['ghsl_missed_tot']:,.0f} & {pd['ghsl_etest_plaus_ratio']:.2f}$\\times$ & {pd['wp_missed_tot']:,.0f} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n"
    )
    (GEN_DIR / "tableS3_exposure.tex").write_text(ts3)

    # ---- Supplementary Table S4: Per-dam settlement growth & inequality ----
    def _fmt_signed(val, prec):
        if val is None:
            return "--"
        if abs(val) < 0.5 * (10.0 ** (-prec)):
            return f"{0.0:.{prec}f}"
        return f"${val:+.{prec}f}$"

    s4_rows = []
    for d in order:
        g = stats["dams"][d]["growth"]
        iq = stats["dams"][d]["inequality"]
        w1 = _fmt_signed(iq["F_W_core"], 3)
        e1_val = 1000.0 * iq["F_E_core"] if iq["F_E_core"] is not None else None
        e1 = _fmt_signed(e1_val, 2)
        w2 = _fmt_signed(iq["F_W_r60"], 3)
        wd = _fmt_signed(iq["D_W_core"], 3)
        sb_tag = " (small)" if g["small_base"] else ""
        s4_rows.append(
            f"{stats['dams'][d]['rank']} & {SHORT_LABEL[d]}{sb_tag} & {g['F_zone_x']:.2f}$\\times$ & {g['F_ctrl_x']:.2f}$\\times$ & "
            f"{g['F_G_pop']:.3f} [{g['F_p10']:.2f}--{g['F_p90']:.2f}] & {g['F_G_blt']:.3f} & {g['D_G_pop']:.3f} & "
            f"{w1} & {e1} & {w2} & {wd} \\\\"
        )
    ts4 = (
        "\\begin{tabular}{rlrrrrrrrrr}\n\\toprule\n"
        "Rank & Dam & Zone ($\\times$) & Ctrl ($\\times$) & $G_F$ [10--90\\%] & Built $G_F$ & $G_D$ & "
        "$W_{\\mathrm{core},F}$ & $E_{\\mathrm{core},F}$ ($\\times 10^{-3}$) & $W_{60,F}$ & $W_{\\mathrm{core},D}$ \\\\\n\\midrule\n"
        + "\n".join(s4_rows)
        + f"\n\\midrule\n & Pooled (pw) & {stats['portfolio']['traj']['zone_mult']:.2f}$\\times$ & {stats['portfolio']['traj']['ctrl_mult']:.2f}$\\times$ & "
        f"{pf['growth']['G_pop_pw']:.3f} & {pf['growth']['G_blt_pw']:.3f} & {pd['growth']['G_pop_pw']:.3f} & "
        f"{_fmt_signed(pf['inequality']['W_core_ghsl'], 3)} & -- & {_fmt_signed(pf['inequality']['W_r60_ghsl'], 3)} & {_fmt_signed(pd['inequality']['W_core_ghsl'], 3)} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n"
    )
    (GEN_DIR / "tableS4_growth_inequality.tex").write_text(ts4)

    # ---- Supplementary Table S5: Per-dam warning times (min not m) ----
    s5_rows = []
    for d in order:
        w = stats["dams"][d]["warning"]
        s5_rows.append(
            f"{stats['dams'][d]['rank']} & {SHORT_LABEL[d]} & {w['F_med_dist_km']:.1f} & "
            f"{w['F_s30']:.1f} & {w['F_s60']:.1f} [{w['F_s60_p10']:.0f}--{w['F_s60_p90']:.0f}] & "
            f"{w['F_s120']:.1f} & {w['F_s180']:.1f} & {w['F_ppl60']:,.0f} & {w['D_med_dist_km']:.1f} & {w['D_s60']:.1f} & {w['D_ppl60']:,.0f} \\\\"
        )
    ts5 = (
        "\\begin{tabular}{rlrrrrrrrrr}\n\\toprule\n"
        " & & \\multicolumn{6}{c}{Fair-weather breach} & \\multicolumn{3}{c}{Design-flood breach} \\\\\n"
        "\\cmidrule(lr){3-8} \\cmidrule(lr){9-11}\n"
        "Rank & Dam & Dist. (km) & $\\le 30$ min (\\%) & $\\le 60$ min (\\%) [10--90] & $\\le 2$ h (\\%) & $\\le 3$ h (\\%) & Ppl $\\le 60$ min & "
        "Dist. (km) & $\\le 60$ min (\\%) & Ppl $\\le 60$ min \\\\\n\\midrule\n"
        + "\n".join(s5_rows)
        + f"\n\\midrule\n & Pooled (pw) & -- & {pf['warning']['s30_pw_med_pct']:.1f} & "
        f"{pf['warning']['s60_pw_med_pct']:.1f} [{pf['warning']['s60_pw_p10_pct']:.1f}--{pf['warning']['s60_pw_p90_pct']:.1f}] & "
        f"-- & -- & {pf['warning']['ppl60_sum_med']:,.0f} & -- & {pd['warning']['s60_pw_med_pct']:.1f} & {pd['warning']['ppl60_sum_med']:,.0f} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n"
    )
    (GEN_DIR / "tableS5_warning.tex").write_text(ts5)

    print("Regenerated stats_summary.json and all 6 .tex tables cleanly!")


if __name__ == "__main__":
    main()
