#!/usr/bin/env python3
"""Verify locked N=1,471 portfolio statistics, open-data validations, caches, tables, and repo AST imports."""
import ast
import importlib.util
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def check_stats_summary() -> dict:
    st = json.loads((DATA / "processed/stats_summary.json").read_text())
    p = st["portfolio"]
    assert p["total_member_runs"] == 1471, f"Expected 1471 runs, got {p['total_member_runs']}"
    assert p["total_F_runs"] == 640 and p["total_D_runs"] == 831

    pf, pd = p["F"], p["D"]
    assert abs(pf["ghsl_missed_pct"] - 13.1) < 0.1, pf["ghsl_missed_pct"]
    assert abs(pd["ghsl_missed_pct"] - 17.5) < 0.1, pd["ghsl_missed_pct"]
    assert abs(pf["wp_missed_pct"] - 9.8) < 0.1, pf["wp_missed_pct"]
    assert abs(pd["wp_missed_pct"] - 19.4) < 0.1, pd["wp_missed_pct"]

    assert abs(pf["growth"]["G_pop_pw"] - 0.831) < 0.002, pf["growth"]["G_pop_pw"]
    assert abs(pf["growth"]["G_nopost_pw"] - 0.765) < 0.002, pf["growth"]["G_nopost_pw"]
    assert abs(pf["growth"]["G_1990_2025_pw"] - 0.883) < 0.002, pf["growth"]["G_1990_2025_pw"]
    assert abs(pf["inequality"]["W_core_ghsl"] - (-0.162)) < 0.002, pf["inequality"]["W_core_ghsl"]
    assert abs(pf["warning"]["s60_pw_med_pct"] - 6.7) < 0.1, pf["warning"]["s60_pw_med_pct"]
    print(
        f"[OK] stats_summary.json: N={p['total_member_runs']} ({p['total_F_runs']} F + {p['total_D_runs']} D), "
        f"GHSL missed +{pf['ghsl_missed_pct']:.1f}%/+{pd['ghsl_missed_pct']:.1f}%, "
        f"G={pf['growth']['G_pop_pw']:.3f}, W={pf['inequality']['W_core_ghsl']:.3f}, s60={pf['warning']['s60_pw_med_pct']:.1f}%"
    )
    return st


def check_figure_caches() -> None:
    caches = [
        "fig1_ratios_v3_locked.json",
        "fig3_dist_bands_v2.json",
        "fig4_trajectories_v2.json",
        "fig5_curves_v2.json",
        "fig6_arrivals_v4_locked.json",
        "fig6_phase_v3_locked.json",
    ]
    for fn in caches:
        obj = json.loads((DATA / "processed" / fn).read_text())
        assert isinstance(obj, (dict, list)) and len(obj) > 0, f"Empty cache: {fn}"
    f3 = json.loads((DATA / "processed" / "fig3_dist_bands_v2.json").read_text())
    assert abs(f3["F"]["plausible_le25_pct"] - 95.8) < 0.2, f3["F"]["plausible_le25_pct"]
    assert abs(f3["D"]["plausible_le25_pct"] - 67.6) < 0.2, f3["D"]["plausible_le25_pct"]
    f5 = json.loads((DATA / "processed" / "fig5_curves_v2.json").read_text())
    q_ghsl = f5["quintile_ghsl_pct"]
    assert len(q_ghsl) == 5 and all(abs(a - b) < 0.05 for a, b in zip(q_ghsl, [1.69, 1.25, 2.70, 0.88, 0.34])), q_ghsl
    print(f"[OK] All {len(caches)} locked figure JSON caches verified.")


def check_open_validations() -> None:
    vdir = DATA / "validation_open"
    hwm = json.loads((vdir / "derna_validation_HWM_Nemnem2025.json").read_text())
    ems = json.loads((vdir / "derna_validation_EMSR696.json").read_text())
    mid_nse = [v["within_one_cell"]["nse"] for k, v in hwm.items() if k.startswith("midway_")]
    mid_csi = [v["depth_0.05"]["CSI"] for k, v in ems.items() if k.startswith("midway_")]
    assert len(mid_nse) == 16 and len(mid_csi) == 16
    assert abs(statistics.median(mid_nse) - 0.64) < 0.02, statistics.median(mid_nse)
    assert abs(statistics.median(mid_csi) - 0.46) < 0.02, statistics.median(mid_csi)

    tet = json.loads((vdir / "teton_results.json").read_text())
    runs = tet["runs"]
    assert len(runs) == 7
    r0 = next(r for r in runs if r["run"] == "teton_r1_30mN_n0.03")
    tet_hit = sum(s["hit"] for s in r0["sheets"].values()) / r0["obs_km2"]
    assert abs(r0["csi"] - 0.756) < 0.005 and abs(tet_hit - 0.842) < 0.01

    sard = json.loads((vdir / "sardoba_validation_S1_20200505.json").read_text())
    sm = sard["sardoba_measured"]
    assert abs(sm["infiltrated_Mm3"] - 52.7) < 0.1
    assert abs(sm["CSI"] - 0.269) < 0.005 and abs(sm["hit_rate"] - 0.574) < 0.005
    assert abs(sm["post_hoc_A15"]["flood_body_patches_ge_1km2"]["hit_rate"] - 0.971) < 0.005

    for fn in ("derna_exposure.json", "sardoba_exposure.json"):
        obj = json.loads((vdir / fn).read_text())
        assert len(obj) > 0

    print(
        f"[OK] Open validations: Derna (n=16, med NSE={statistics.median(mid_nse):.2f}, CSI={statistics.median(mid_csi):.2f}), "
        f"Teton (7 runs, 30m CSI={r0['csi']:.3f}, hit={tet_hit:.3f}), "
        f"Sardoba (52.7 Mm3, CSI={sm['CSI']:.3f}, body hit={sm['post_hoc_A15']['flood_body_patches_ge_1km2']['hit_rate']:.3f})"
    )


def check_tables() -> None:
    tdir = DATA / "processed/tables"
    expected = {
        "table1_main.tex": ["0.831", "-0.162"],
        "tableS1_portfolio.tex": ["Wanakbori", "Bela"],
        "tableS2_validation.tex": ["0.64", "0.756", "0.269"],
        "tableS3_exposure.tex": ["9,512", "34,464", "4.20"],
        "tableS4_growth_inequality.tex": ["0.831", "-0.162"],
        "tableS5_warning.tex": ["6.7"],
    }
    for fn, needles in expected.items():
        txt = (tdir / fn).read_text()
        for nd in needles:
            assert nd in txt, f"Expected '{nd}' missing in {fn}"
    print(f"[OK] All {len(expected)} LaTeX tables verified.")


def check_ast_imports() -> None:
    stdlib = getattr(sys, "stdlib_module_names", set()) | {"__future__"}
    third_party = {
        "mlx", "cupy", "torch", "jax", "numba", "qgis", "PyQt5", "PyQt6",
        "yaml", "rasterio", "geopandas", "shapely", "pyproj", "osmium",
        "scipy", "numpy", "pandas", "matplotlib", "seaborn", "PIL", "cv2", "fiona",
        "statsmodels", "sklearn", "netCDF4", "h5py", "pyarrow", "hypothesis", "tqdm", "psutil", "pytest",
    }
    local_tops = set()
    py_files = [p for p in ROOT.rglob("*.py") if ".git" not in p.parts and "__pycache__" not in p.parts]
    for p in py_files:
        local_tops.add(p.stem)
        if p.name == "__init__.py":
            local_tops.add(p.parent.name)
    missing = []
    for p in py_files:
        tree = ast.parse(p.read_text(errors="ignore"), filename=str(p))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and (not node.level or node.level == 0) and node.module:
                mods = [node.module.split(".")[0]]
            for head in mods:
                if head in stdlib or head in local_tops or head in third_party:
                    continue
                if importlib.util.find_spec(head) is None:
                    missing.append(f"{p.relative_to(ROOT)}:{node.lineno}->{head}")
    assert not missing, f"Unresolved local/project imports: {missing[:10]}"
    print(f"[OK] AST import completeness verified across {len(py_files)} Python files (0 missing).")


if __name__ == "__main__":
    check_ast_imports()
    check_stats_summary()
    check_figure_caches()
    check_open_validations()
    check_tables()
    print("VERIFICATION_PASS: all repo imports, locked portfolio stats, caches, open validations, and tables verified.")
