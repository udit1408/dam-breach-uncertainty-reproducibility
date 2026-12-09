# Data Availability and Provenance

## 1. Included in This Package (`data/`)

- **`data/processed/stats_summary.json`**, **`data/processed/fig*.json`**, and **`data/processed/tables/`**: Aggregated, non-geospatial per-dam and portfolio summary outputs (excluding raw statutory meshes, terrain rasters, storage curves, and HEC-RAS project files), uncertainty intervals, matched-growth and socio-economic inequality outputs, warning-time shares, and LaTeX tables for the locked `N = 1,471` (`640` fair-weather, `831` design-flood) ensemble.
- **`data/validation_open/`**: Complete site-uncalibrated benchmark evaluation metrics for the three historical disasters constructed from public datasets:
  - Derna (Libya, 2023): `derna_validation_EMSR696.json`, `derna_validation_HWM_Nemnem2025.json`, `derna_exposure.json`
  - Teton (Idaho, United States, 1976): `teton_results.json`
  - Sardoba (Uzbekistan and Kazakhstan, 2020): `sardoba_validation_S1_20200505.json`, `sardoba_exposure.json`

## 2. Public Third-Party Upstream Datasets

All terrain, land-cover, population, socio-economic, and disaster-validation datasets used outside restricted Gujarat statutory dam plans are publicly accessible from their original providers:

| Dataset | Scope / Version | Direct Source / DOI | Notes / Licence |
| :--- | :--- | :--- | :--- |
| **FABDEM V1-2** | 30 m bare-earth DEM | `https://doi.org/10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn` | CC BY-NC-SA 4.0 (external non-commercial academic validation input; not bundled with `damastra`) |
| **Copernicus DEM GLO-30** | 30 m DSM | `https://doi.org/10.5270/ESA-c5d3d65` | Parent DSM of FABDEM and fallback terrain |
| **ESA WorldCover 2021** | v200 (10 m) | `https://doi.org/10.5281/zenodo.7254221` | Uncalibrated Manning roughness (Derna/Sardoba; uniform $n = 0.030$ baseline at 1976 Teton) & permanent water mask (class 80) |
| **GHSL R2023A (`GHS-POP`)** | 100 m (1975–2025) | `https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE` | Copernicus GHSL (`https://human-settlement.emergency.copernicus.eu`) |
| **GHSL R2023A (`GHS-BUILT-S`)** | 100 m (1975, 2025) | `https://doi.org/10.2905/9F06F36F-4B11-47EC-ABB0-4F8B7B1D72EA` | Copernicus GHSL built-up surface |
| **WorldPop Global2 R2025A** | Constrained 100 m (2015, 2025) | `https://hub.worldpop.org` | Cross-check population grids |
| **SHRUG** | v2.2 (India) | `https://www.devdatalab.org/shrug` | Census of India 1991–2011, SECC, and village/town polygons (Asher et al., 2021) |
| **OpenStreetMap (Geofabrik)** | Road, waterway & dam vectors | `https://download.geofabrik.de` | ODbL (`https://www.openstreetmap.org`); matching covariates, river-distance regressor, and open disaster vectors |
| **Copernicus EMSR696** | AOI01 Grading Product v1 | `https://mapping.emergency.copernicus.eu/activations/EMSR696/` | Derna 2023 flooded extent & destroyed building points (`observedEventA_v1`, `builtUpP_v1`) |
| **Wadi Derna HWM & Inflows** | 23 surveyed flood marks | Armon et al. (2025); Nemnem et al. (2025) | Published hydrographs & HWM coordinates |
| **USGS Teton Dam Atlas** | HA-565 to HA-570 & eyewitness timings | `https://pubs.usgs.gov` | Mapped inundation plates & Rexburg arrival records (Spero et al., 2022; Aureli et al., 2021) |
| **Sentinel-1 C-band SAR** | 5 May 2020, 01:30 UTC (+96.5 h) | `https://dataspace.copernicus.eu` | Copernicus Data Space Ecosystem (Otsu-thresholded Sardoba wet mask) |
| **SoilGrids 2.0** | 250 m, 0–30 cm sand/clay | `https://doi.org/10.5194/soil-7-217-2021` | `https://soilgrids.org`; saturated hydraulic conductivity for Sardoba |
| **ERA5-Land** | Hourly `swvl1`/`swvl2` (0–28 cm, 1 May 2020) | `https://doi.org/10.24381/cds.e2161bac` | Initial pre-breach soil moisture deficit (Sardoba) |
| **Sardoba Failure Records** | Breach & reservoir levels | Tavus et al. (2021); Xiao et al. (2022) | Published breach dimensions & satellite water levels |
| **Cartographic Basemaps** | Reference borders & imagery | `https://www.naturalearthdata.com` | Natural Earth & Esri World Imagery / Hillshade |

## 3. Statutory Data Custody Restrictions and Two-Tier Reproducibility

Statutory engineering records for the 15 Gujarat earthen embankment dams (dam geometry, reservoir storage-elevation curves, design inflow hydrographs, breach specifications, high-resolution local terrain, and official regulatory HEC-RAS 2D baseline models generated under the state Dam Break Analysis and Emergency Action Plan [DBEAP] exercise) are restricted from public redistribution under critical-infrastructure and emergency-planning custody agreements with the Government of Gujarat.

- **Institutional access requests:** Qualified academic or institutional researchers may request access via the Narmada, Water Resources, Water Supply and Kalpsar Department (State Dam Safety Organisation), Government of Gujarat (`https://guj-nwrws.gujarat.gov.in`), subject to departmental review, institutional authorization, and non-redistribution conditions. The corresponding author (`bhatia.u@iitgn.ac.in`) will facilitate initial enquiries within 10 business days, while final release timelines follow state statutory review procedures.
- **Two-tier reproducibility without custody files:** Independent readers can (i) reproduce the three site-uncalibrated historical disaster validations (Derna 2023, Teton 1976, and Sardoba 2020) and run the 62 solver unit/analytic tests from public inputs, and (ii) cryptographically verify (`MANIFEST_SHA256.txt` + `verify.py`) all aggregated, non-geospatial per-dam and portfolio summary outputs, uncertainty intervals, figure source data, and LaTeX tables in `data/processed/` and `data/validation_open/`.
