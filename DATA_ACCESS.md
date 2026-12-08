# Data Availability and Provenance

## 1. Included in This Package (`data/`)

- **`data/processed/stats_summary.json`**, **`data/processed/fig*.json`**, and **`data/processed/tables/`**: Anonymized and aggregated portfolio metrics, uncertainty intervals, matched-growth and socio-economic inequality outputs, warning-time shares, and LaTeX tables for the locked `N = 1,151` (`576` fair-weather, `575` design-flood) ensemble.
- **`data/validation_open/`**: Complete site-uncalibrated benchmark evaluation metrics for the three historical disasters constructed strictly from public datasets:
  - Derna (Libya, 2023): `derna_validation_EMSR696.json`, `derna_validation_HWM_Nemnem2025.json`, `derna_exposure.json`
  - Teton (Idaho, United States, 1976): `teton_results.json`
  - Sardoba (Uzbekistan and Kazakhstan, 2020): `sardoba_validation_S1_20200505.json`, `sardoba_exposure.json`

## 2. Public Upstream Datasets

All terrain, exposure, socio-economic, and disaster-validation inputs used outside restricted state dam plans are publicly accessible from their original providers:
- **Elevation:** FABDEM V1-2; Copernicus GLO-30 Digital Elevation Model
- **Population & Built-up:** Global Human Settlement Layer (GHSL R2023A, 100 m); WorldPop Global2 R2025A
- **Socio-economic & Census:** SHRUG v2.0 (Census of India 1991–2011 / asset deprivation indices)
- **Historical validations:** Copernicus EMSR696 (Derna); Nemnem et al. (2025) high-water marks; USGS Teton Dam Hydrologic Atlas plates; Sentinel-1 SAR imagery (Sardoba); SoilGrids 2.0 saturated hydraulic conductivity; ERA5-Land soil moisture

## 3. Statutory Data Custody Restrictions

Geometry, reservoir storage-elevation tables, breach specifications, and original HEC-RAS 2D regulatory outputs for the 15 Gujarat earthen embankment dams are held under state emergency-planning custody and cannot be redistributed in raw geospatial/hydraulic form. To ensure transparency without violating custody terms, this repository provides:
1. Complete solver, ensemble-generation, exposure, matching, inequality, warning-time, and figure/table code (`solver/`, `pipeline/`, `figures/`).
2. Complete locked portfolio statistics, anonymized per-dam summary outputs, and LaTeX tables (`data/processed/`).
3. Full validation benchmark outputs (`data/validation_open/`) for the three open-data disaster reconstructions.
