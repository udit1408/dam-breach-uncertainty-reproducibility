# Code and Processed Data for *Single-scenario dam-breach maps miss historically settled communities inside sub-hour arrival zones*

This archive accompanies the manuscript submitted to *Nature Water*. It packages:
- **`solver/`**: The GPU-accelerated finite-volume hydrodynamic solver (`damastra`, Python 3.12+, supporting Apple Silicon MLX and Linux NVIDIA CUDA) together with its unit and analytic verification suite (`solver/tests/unit`, `solver/tests/analytic`).
- **`pipeline/`**: Reference production and validation scripts that configure scenarios, propagate Sobol parameter ensembles (`ensemble_v2.py`), reconstruct open-data historical disasters (Derna, Teton nested-mesh checks via `teton_nested.py`, and Sardoba; Teton summary outputs are included in `data/validation_open/teton_results.json`), compute exposure/matching/inequality/warning diagnostics (`insight_*.py`, `insight_supporting.py`), and build summary statistics and LaTeX tables (`build_tables_and_stats.py`).
- **`figures/`**: Plotting scripts for all 6 main figures and 4 supplementary figures plus programmatic audit helpers (`nature_audit.py`).
- **`data/processed/`**: Locked processed summary outputs (`stats_summary.json`, 6 locked figure JSON caches, and 6 LaTeX tables) for the `N = 1,471` study portfolio.
- **`data/validation_open/`**: Open-data historical validation benchmarks for Derna (2023), Teton (1976), and Sardoba (2020).

See [DATA_ACCESS.md](./DATA_ACCESS.md) for public dataset sources and statutory custody boundaries for the Gujarat dam models.

---

## 1. Quick Verification (Docker — Recommended)

Runs SHA-256 integrity checks (`MANIFEST_SHA256.txt`), verifies all locked statistics, open-data validations, and LaTeX tables (`verify.py`), and executes the solver's unit and analytic test suite inside a clean Python 3.12 container:

```bash
docker build -t dam-breach-repro .
docker run --rm dam-breach-repro
```

#### Docker Validation Checklist
A healthy verification run exits with code `0` and prints:
1. All `19/19` entries in `MANIFEST_SHA256.txt` reporting `: OK`.
2. `VERIFICATION_PASS: all locked portfolio stats, caches, open validations, and tables verified.`
3. `62 passed, 3 skipped` across the solver unit and fast analytic tests (the 3 skipped tests are GPU-only Apple Metal kernels / optional probe parameterizations inside a CPU container).

To run the full analytic PDE verification suite inside the container (longer CPU runtime):
```bash
docker run --rm dam-breach-repro pytest solver/tests/analytic
```

---

## 2. Native Python Setup

### A. Analysis, Verification & Plotting Environment (Cross-Platform CPU)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps ./solver
python verify.py
PYTHONPATH=pipeline pytest solver/tests/unit
```

### B. Full Hydrodynamic Ensemble Runs (GPU Hardware)
- **macOS (Apple Silicon / Metal):**
  ```bash
  pip install mlx==0.32.5 mlx-metal==0.32.5
  ```
  *(Note: macOS Docker VMs cannot expose Apple Metal GPUs, so MLX runs natively on macOS.)*
- **Linux (NVIDIA CUDA 13.x):**
  ```bash
  pip install "cupy-cuda13x>=13.6"
  ```

---

## 3. Verification Scope and Code-to-Display-Item Mapping

- **Directly runnable inside Docker / CPU (`verify.py` & `pytest`):** `MANIFEST_SHA256.txt`, `verify.py`, and the 62 unit and fast analytic tests in `solver/tests/` execute directly out of the box inside the Docker container on CPU without GPU hardware or restricted Gujarat files.
- **Reference production scripts (`pipeline/` & `figures/`):** The scripts below document the exact code that produced every manuscript figure and table from the full local simulation archives, upstream public datasets (e.g., Geofabrik OSM extracts requiring optional `pyosmium`), and custody-restricted Gujarat HEC-RAS meshes (local spatial map panels in Figs. 1b, 3a, 6b and Supp. Fig. 1a–d rely on restricted Gujarat meshes/terrain that are not redistributed; quantitative outputs and figure caches are locked in `data/processed/` and `data/validation_open/`).

| Manuscript Item | Production Script | Locked Data Outputs (`data/`) |
| :--- | :--- | :--- |
| Main Figs. 1–6 | `figures/fig1_*.py` – `figures/fig6_*.py` | `data/processed/stats_summary.json`, `data/processed/fig*.json`, `data/validation_open/` |
| Supplementary Figs. 1–4 | `figures/figS1_*.py` – `figures/figS4_*.py` | `data/processed/stats_summary.json`, `data/validation_open/` |
| Table 1 & Supp. Tables 1–5 | `pipeline/build_tables_and_stats.py` | `data/processed/tables/table*.tex`, `data/processed/stats_summary.json` |
| Solver & Ensemble Driver | `solver/src/damastra/`, `pipeline/ensemble_v2.py` | Open validation benchmarks documented in `DATA_ACCESS.md` |

---

## 4. Citation & Archiving

If you use this software or processed dataset, please cite the manuscript and repository metadata in [CITATION.cff](./CITATION.cff) (with structured archival metadata in [.zenodo.json](./.zenodo.json)). Upon acceptance of the accompanying *Nature Water* article, the final release of both code and processed data will be permanently archived on Zenodo with a citable DOI.

---

## 5. Licence

The entire codebase (`solver/`, `pipeline/`, `figures/`) is released under the GNU Affero General Public License v3.0 (`AGPL-3.0-only`; see `LICENSE`, commercial licensing contact in `COMMERCIAL_LICENSE.md`, and fork provenance in `PROVENANCE.md` and `NOTICE`). No HEC-RAS source code is included; HEC-RAS 7.0.1 outputs were used strictly as read-only external benchmarks.
