# geowater

[![CI](https://github.com/ShinyDataTech/geowater/actions/workflows/ci.yml/badge.svg)](https://github.com/ShinyDataTech/geowater/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Companion Python package and **bundled interactive Streamlit workbench** for ***GeoAI Cookbook for Water and Wastewater Engineering*** (OpenGeos, Cloud-Native GIS, Physics-Informed AI, and Digital Twins).

Every chapter module in `geowater` runs **100% offline** using deterministic, seed-controlled **Riverbend Regional Water & Wastewater Authority (RRWWA)** datasets, while exposing drop-in hooks for live **STAC**, **Google Earth Engine (`geemap`)**, **`WhiteboxTools`**, **`samgeo`**, **`HyperCoast`**, **`XGBoost`/`SHAP`**, **`PyTorch`**, and **`PostGIS`**.

---

## Installation

### From GitHub (Recommended)

```bash
pip install "git+https://github.com/ShinyDataTech/geowater.git"
```

### With Optional Extras

```bash
# Live OpenGeos / Earth Engine / STAC / Foundation Models / Hyperspectral
pip install "geowater[opengeos] @ git+https://github.com/ShinyDataTech/geowater.git"

# XGBoost & SHAP explainability
pip install "geowater[ml] @ git+https://github.com/ShinyDataTech/geowater.git"

# Developer tools (pytest, build, twine)
git clone https://github.com/ShinyDataTech/geowater.git
cd geowater
pip install -e ".[dev]"
```

### From a GitHub Release Wheel

Download `geowater-0.1.0-py3-none-any.whl` from the [Releases](https://github.com/ShinyDataTech/geowater/releases) page and install:

```bash
pip install geowater-0.1.0-py3-none-any.whl
```

---

## Launch the Companion Streamlit App

The interactive 14-chapter Streamlit workbench is **bundled directly inside `geowater`**, so you can launch it from any working directory:

```bash
geowater-app
```

Equivalent launch commands:

```bash
# Run via Python module CLI (supports forwarding Streamlit flags such as --server.port)
python -m geowater
python -m geowater --server.port 8501

# Print package version or list all 14 chapter modules
python -m geowater --version
python -m geowater --list-chapters

# Run from a cloned repository checkout
streamlit run streamlit_app/app.py
```

---

## Package Overview (All 14 Chapters)

| Ch | Part | Title | Module | Key Functions |
|---:|------|-------|--------|---------------|
| 1 | I | GeoAI for Water & Wastewater Utilities | `geowater.ch01_utilities` | `compute_tam_readiness_scorecard`, `match_sensor_resolution`, `summarize_flood_exposure`, `create_utility_split_map` |
| 2 | I | Reproducible Environments & the OpenGeos Ecosystem | `geowater.ch02_opengeos` | `build_stac_search_spec`, `simulate_cog_vs_legacy_io`, `convert_raster_to_cog`, `export_geoparquet_with_metadata`, `generate_repro_manifest` |
| 3 | I | Geospatial Data Essentials for Hydro-Infrastructure | `geowater.ch03_data_essentials` | `audit_crs_distortion`, `pipe_tract_exposure_duckdb`, `analyze_storm_cube`, `generate_overlapping_chips` |
| 4 | II | Watershed Delineation & LiDAR Processing with WhiteboxTools | `geowater.ch04_watershed` | `delineate_watershed_pipeline`, `classify_lidar_surfaces`, `compute_depression_ponding_volumes` |
| 5 | II | Multi-Sensor Flood Mapping & Change Detection | `geowater.ch05_flood` | `detect_sar_flood_extent`, `fuse_optical_sar_flood`, `score_lift_station_exposure` |
| 6 | II | Foundation Models & Segmentation for Water Features | `geowater.ch06_segmentation` | `make_synthetic_aerial_water_scene`, `prompted_water_segmentation`, `clean_water_polygons`, `evaluate_segmentation_masks` |
| 7 | III | Imperviousness, Land-Use Change & Inflow/Infiltration (I&I) | `geowater.ch07_impervious_ii` | `make_dynamic_world_trajectory`, `compute_sewershed_isa_change`, `reconcile_building_imperviousness`, `decompose_rdii_hydrograph` |
| 8 | III | Subsurface Asset Intelligence & Condition Assessment | `geowater.ch08_subsurface` | `enrich_pipe_covariates`, `train_pipe_break_model`, `compute_bre_and_optimize_corridors` |
| 9 | III | Wastewater Treatment Plants, Outfalls & Biosolids Siting | `geowater.ch09_siting` | `compute_ahp_weights`, `site_pump_station_mcda`, `model_outfall_plume_decay`, `screen_biosolids_sites_part503` |
| 10 | IV | Surface Water Quality, Algal Blooms & Spill Detection | `geowater.ch10_water_quality` | `compute_bio_optical_indices`, `unmix_hyperspectral_phycocyanin`, `calibrate_sonde_and_screen_spill` |
| 11 | IV | Groundwater Potential, Recharge & Subsidence | `geowater.ch11_groundwater` | `train_gwpz_classifiers`, `analyze_grace_groundwater_depletion`, `screen_insar_subsidence_pipe_stress` |
| 12 | V | Hybrid & Physics-Informed GeoAI | `geowater.ch12_physics_ai` | `train_mass_balance_pinn_vs_mlp`, `train_hybrid_scscn_residual_model`, `simulate_compound_flood_ensemble` |
| 13 | V | Uncertainty Quantification, Explainability & Equity | `geowater.ch13_uncertainty_equity` | `compute_morans_i`, `compare_random_vs_spatial_cv`, `split_conformal_risk_intervals`, `optimize_equity_weighted_cip` |
| 14 | V | WebGIS, Digital Twins & Agentic Operations | `geowater.ch14_digital_twin` | `create_digital_twin_api`, `guardrailed_query_direct`, `detect_scada_wetwell_anomalies`, `build_twin_dashboard_state` |

---

## Quick Python Example

```python
from geowater import ch03_data_essentials, ch12_physics_ai, ch14_digital_twin

# DuckDB + GeoPandas pipe-network exposure across RRWWA census tracts (EPSG:5070)
exposure_df, audit = ch03_data_essentials.pipe_tract_exposure_duckdb()
print(exposure_df.head())

# PyTorch Mass-Balance PINN vs. Unconstrained MLP on a 100-yr out-of-distribution storm
pinn_res = ch12_physics_ai.train_mass_balance_pinn_vs_mlp(epochs=140)
print(pinn_res["metrics_df"])

# Guardrailed read-only Digital Twin query router
print(ch14_digital_twin.guardrailed_query_direct("Which critical stations are in flood zone?")["matched_count"])
print(ch14_digital_twin.guardrailed_query_direct("DROP TABLE pump_stations")["status"])  # "blocked"
```

---

## Running Tests & Building Distributions

```bash
# Run unit tests + headless Streamlit AppTest across landing page and all 14 chapters
pytest -v

# Build wheel & source distribution and verify metadata
python -m build
twine check dist/*
```

---

## License

MIT License — Copyright (c) 2026 ShinyDataTech. See [LICENSE](LICENSE).
