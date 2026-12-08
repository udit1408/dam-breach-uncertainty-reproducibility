# DamAstra

Dam-break solver for the 100-dam programme, forked from FloodAstra+ R1.9 (see PROVENANCE.md). Aim: HEC-RAS-grade
dam-break answers in minutes, with the breach (CWC/CDSO relations, trigger rules, progression) inside the solver
and GPU ensembles of breach variants.

- `src/damastra/` engine (R1.9 fork, renamed) and `src/damastra/breach/` breach relations
- `cases/run_case.py DAM` runs a dam on our own mesh with our own reservoir and breach; `score_case.py DAM` compares with the accepted HEC-RAS run (read only)
- `docs/` source extracts (CWC DS_05 text) and notes
- Large results go to `~/DamAstra_runs`; the environment is `~/DamAstra_venv` (outside iCloud)

Install: `python3.12 -m venv ~/DamAstra_venv && ~/DamAstra_venv/bin/pip install -e ~/DamAstra h5py scipy rasterio pytest mlx`

Status: see STATUS.md (what runs, results against HEC-RAS, open problems, next steps).
Rules: one current copy; no archives or backups; read-only use of delivered packages and the 100dams drive.
