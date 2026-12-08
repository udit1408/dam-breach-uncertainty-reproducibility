# Code and Processed Data for *Single-scenario dam-breach plans leave proximal communities unmapped and under-warned*

This archive accompanies the manuscript submitted to *Nature Water*. It packages:
- **`solver/`**: The GPU-accelerated finite-volume hydrodynamic solver (`damastra`, Python 3.12+, supporting Apple Silicon MLX and Linux NVIDIA CUDA) together with its unit and analytic verification suite (`solver/tests/unit`, `solver/tests/analytic`).
- **`pipeline/`**: Scripts that configure scenarios, propagate Sobol parameter ensembles (`ensemble_v2.py`), reconstruct open-data historical disasters (Derna, Teton, Sardoba), compute exposure/matching/inequality/warning diagnostics (`insight_*.py`), and build summary statistics and LaTeX tables (`build_tables_and_stats.py`).
- **`figures/`**: Plotting scripts for all 6 main figures and 4 supplementary figures plus programmatic audit helpers (`nature_audit.py`).
- **`data/processed/`**: Locked processed summary outputs (`stats_summary.json`, 6 locked figure JSON caches, and 6 LaTeX tables) for the `N = 1,151` study portfolio.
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

## 3. Code-to-Display-Item Mapping

| Manuscript Item | Generating Script | Locked Data Inputs |
| :--- | :--- | :--- |
| Main Figs. 1–6 | `figures/fig1_*.py` – `figures/fig6_*.py` | `data/processed/stats_summary.json`, `data/processed/fig*.json`, `data/validation_open/` |
| Supplementary Figs. 1–4 | `figures/figS1_*.py` – `figures/figS4_*.py` | `data/processed/stats_summary.json`, `data/validation_open/` |
| Table 1 & Supp. Tables 1–5 | `pipeline/build_tables_and_stats.py` | `data/processed/tables/table*.tex`, `data/processed/stats_summary.json` |
| Solver & Ensemble Driver | `solver/src/damastra/`, `pipeline/ensemble_v2.py` | Open validation inputs documented in `DATA_ACCESS.md` |

---

## 4. Archiving & Minting a Zenodo DOI

`.zenodo.json` and `CITATION.cff` are pre-populated with manuscript metadata, updated author affiliations, and `AGPL-3.0-only` licensing so Zenodo automatically ingests record metadata on release:

1. Push this directory (`reproducibility_package/`) to a public GitHub repository (separate from internal manuscript drafts).
2. In Zenodo (**Account → GitHub**), toggle the repository **ON** before creating a release.
3. Publish a versioned GitHub release (e.g., `v1.0.0`); Zenodo mints a permanent concept/version DOI and populates metadata from `.zenodo.json`.
4. Insert both the public GitHub repository URL and the minted Zenodo DOI into the **Data and Code Availability** section of `manuscript/main.tex` prior to final acceptance.

---

## 5. Licence

The solver (`solver/`) is released under the GNU Affero General Public License v3.0 (`LICENSE`; commercial licensing terms in `COMMERCIAL_LICENSE.md`, provenance in `PROVENANCE.md` and `NOTICE`). No HEC-RAS source code is included.
