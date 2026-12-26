"""geowater: Companion Python package for GeoAI Cookbook for Water and Wastewater Engineering."""

from __future__ import annotations

__version__ = "0.1.0"

CHAPTER_REGISTRY: dict[int, dict[str, str | list[str]]] = {
    1: {
        "part": "Part I: Foundations & Open-Source GeoAI Stack",
        "title": "GeoAI for Water & Wastewater Utilities",
        "module": "geowater.ch01_utilities",
        "manuscript": "chapter_1_geoai_for_water_wastewater_utilities.md",
        "docx": "chapter_1_geoai_for_water_wastewater_utilities.docx",
        "recipes": [
            "Recipe 1.1: Interactive Utility Split-Screen Assessment Map",
            "Recipe 1.2: Multi-Source Watershed Reconnaissance & Exposure Summary",
            "Recipe 1.3: Quantitative Utility GeoAI Readiness & TAM Scorecard",
        ],
    },
    2: {
        "part": "Part I: Foundations & Open-Source GeoAI Stack",
        "title": "Reproducible Environments & the OpenGeos Ecosystem",
        "module": "geowater.ch02_opengeos",
        "manuscript": "chapter_2_reproducible_environments_the_opengeos_ecosystem.md",
        "docx": "chapter_2_reproducible_environments_the_opengeos_ecosystem.docx",
        "recipes": [
            "Recipe 2.1: Streaming STAC Catalogs & Before/After Flood COGs",
            "Recipe 2.2: Planetary-Scale Basin Elevation & Surface Water Screening",
            "Recipe 2.3: Converting DEMs/Pipes to Cloud-Native COG & GeoParquet",
        ],
    },
    3: {
        "part": "Part I: Foundations & Open-Source GeoAI Stack",
        "title": "Geospatial Data Essentials for Hydro-Infrastructure",
        "module": "geowater.ch03_data_essentials",
        "manuscript": "chapter_3_geospatial_data_essentials_for_hydro_infrastructure.md",
        "docx": "chapter_3_geospatial_data_essentials_for_hydro_infrastructure.docx",
        "recipes": [
            "Recipe 3.1: Pipe-Network Exposure & Equity Summary with DuckDB & GeoPandas",
            "Recipe 3.2: Multi-Dimensional Storm Rainfall Data Cube Analysis",
            "Recipe 3.3: Automated GeoAI Image-Chip Generation & Mask Tiling",
        ],
    },
    4: {
        "part": "Part II: Terrain, Hydrology & Flood Intelligence",
        "title": "Watershed Delineation & LiDAR Processing with WhiteboxTools",
        "module": "geowater.ch04_watershed",
        "manuscript": "chapter_4_watershed_delineation_lidar_processing_with_whiteboxtools.md",
        "docx": "chapter_4_watershed_delineation_lidar_processing_with_whiteboxtools.docx",
        "recipes": [
            "Recipe 4.1: Automated DEM-to-Watershed Delineation Pipeline",
            "Recipe 4.2: Airborne LiDAR DEM, DSM & Canopy Height Model Generation",
            "Recipe 4.3: Urban Depression Ponding Volume & Culvert Screening",
        ],
    },
    5: {
        "part": "Part II: Terrain, Hydrology & Flood Intelligence",
        "title": "Multi-Sensor Flood Mapping & Change Detection",
        "module": "geowater.ch05_flood",
        "manuscript": "chapter_5_multi_sensor_flood_mapping_change_detection.md",
        "docx": "chapter_5_multi_sensor_flood_mapping_change_detection.docx",
        "recipes": [
            "Recipe 5.1: Sentinel-1 C-Band SAR Flood-Extent Mapping & Look-Alike Masking",
            "Recipe 5.2: Optical-SAR Fusion Using MNDWI & Backscatter Change",
            "Recipe 5.3: Lift-Station Flood Exposure Overlay with HAND & TWI",
        ],
    },
    6: {
        "part": "Part II: Terrain, Hydrology & Flood Intelligence",
        "title": "Foundation Models & Segmentation for Water Features",
        "module": "geowater.ch06_segmentation",
        "manuscript": "chapter_6_foundation_models_segmentation_for_water_features.md",
        "docx": "chapter_6_foundation_models_segmentation_for_water_features.docx",
        "recipes": [
            "Recipe 6.1: Prompted Detention Pond Extraction & Topology Cleaning",
            "Recipe 6.2: Multi-Feature Water Segmentation with Box/Point Prompts",
            "Recipe 6.3: Hydraulic-Model QA/QC Audit & IoU/Dice Validation",
        ],
    },
    7: {
        "part": "Part III: Stormwater, Collection Systems & Wastewater Engineering",
        "title": "Imperviousness, Land-Use Change & Inflow/Infiltration (I&I)",
        "module": "geowater.ch07_impervious_ii",
        "manuscript": "chapter_7_imperviousness_land_use_change_inflow_infiltration_i_i.md",
        "docx": "chapter_7_imperviousness_land_use_change_inflow_infiltration_i_i.docx",
        "recipes": [
            "Recipe 7.1: Multi-Year Impervious Surface Expansion by Sewershed",
            "Recipe 7.2: Building Footprint & Imperviousness Reconciliation",
            "Recipe 7.3: Wet-Weather Flow & RDII Hydrograph Decomposition",
        ],
    },
    8: {
        "part": "Part III: Stormwater, Collection Systems & Wastewater Engineering",
        "title": "Subsurface Asset Intelligence & Condition Assessment",
        "module": "geowater.ch08_subsurface",
        "manuscript": "chapter_8_subsurface_asset_intelligence_condition_assessment.md",
        "docx": "chapter_8_subsurface_asset_intelligence_condition_assessment.docx",
        "recipes": [
            "Recipe 8.1: Explainable Pipe-Break Risk Model with Walk-Forward Validation",
            "Recipe 8.2: Spatial Covariate Enrichment (Corrosivity, Traffic, Freeze-Thaw)",
            "Recipe 8.3: Budget-Constrained Rehabilitation Corridor Optimization",
        ],
    },
    9: {
        "part": "Part III: Stormwater, Collection Systems & Wastewater Engineering",
        "title": "Wastewater Treatment Plants, Outfalls & Biosolids Siting",
        "module": "geowater.ch09_siting",
        "manuscript": "chapter_9_wastewater_treatment_plants_outfalls_biosolids_siting.md",
        "docx": "chapter_9_wastewater_treatment_plants_outfalls_biosolids_siting.docx",
        "recipes": [
            "Recipe 9.1: MCDA/AHP Pump Station Siting & Consistency Check",
            "Recipe 9.2: Receiving-Water Outfall Plume & Mixing-Zone Decay",
            "Recipe 9.3: EPA Part 503 Biosolids Screening & Least-Cost Haul Routing",
        ],
    },
    10: {
        "part": "Part IV: Source Water, Groundwater & Water Quality",
        "title": "Surface Water Quality, Algal Blooms & Spill Detection",
        "module": "geowater.ch10_water_quality",
        "manuscript": "chapter_10_surface_water_quality_algal_blooms_spill_detection.md",
        "docx": "chapter_10_surface_water_quality_algal_blooms_spill_detection.docx",
        "recipes": [
            "Recipe 10.1: Reservoir NDCI & Turbidity Anomaly Alert Monitoring",
            "Recipe 10.2: Hyperspectral Phycocyanin & Pigment Unmixing (HyperCoast)",
            "Recipe 10.3: Sonde Calibration & SAR Hydrocarbon Spill Discrimination",
        ],
    },
    11: {
        "part": "Part IV: Source Water, Groundwater & Water Quality",
        "title": "Groundwater Potential, Recharge & Subsidence",
        "module": "geowater.ch11_groundwater",
        "manuscript": "chapter_11_groundwater_potential_recharge_subsidence.md",
        "docx": "chapter_11_groundwater_potential_recharge_subsidence.docx",
        "recipes": [
            "Recipe 11.1: Groundwater Potential Zonation (Random Forest vs. SVM)",
            "Recipe 11.2: GRACE-GLDAS Aquifer Depletion & Mann-Kendall Trend Test",
            "Recipe 11.3: InSAR Land Subsidence & Pipe Differential-Settlement Screening",
        ],
    },
    12: {
        "part": "Part V: Physics-Informed AI, Digital Twins & Decision Support",
        "title": "Hybrid & Physics-Informed GeoAI",
        "module": "geowater.ch12_physics_ai",
        "manuscript": "chapter_12_hybrid_physics_informed_geoai.md",
        "docx": "chapter_12_hybrid_physics_informed_geoai.docx",
        "recipes": [
            "Recipe 12.1: Mass-Balance-Constrained PyTorch PINN Runoff Surrogate",
            "Recipe 12.2: Hybrid SCS-CN + Machine Learning Residual Corrector",
            "Recipe 12.3: Compound Rainfall-Tailwater Probabilistic Flood Ensemble",
        ],
    },
    13: {
        "part": "Part V: Physics-Informed AI, Digital Twins & Decision Support",
        "title": "Uncertainty Quantification, Explainability & Equity",
        "module": "geowater.ch13_uncertainty_equity",
        "manuscript": "chapter_13_uncertainty_quantification_explainability_equity.md",
        "docx": "chapter_13_uncertainty_quantification_explainability_equity.docx",
        "recipes": [
            "Recipe 13.1: Spatial Block CV, Moran's I & Bootstrap Uncertainty Tiering",
            "Recipe 13.2: Split Conformal Prediction Intervals & Calibration Audit",
            "Recipe 13.3: Equity-Weighted CIP Optimization & DAPP Pathways",
        ],
    },
    14: {
        "part": "Part V: Physics-Informed AI, Digital Twins & Decision Support",
        "title": "WebGIS, Digital Twins & Agentic Operations",
        "module": "geowater.ch14_digital_twin",
        "manuscript": "chapter_14_webgis_digital_twins_agentic_operations.md",
        "docx": "chapter_14_webgis_digital_twins_agentic_operations.docx",
        "recipes": [
            "Recipe 14.1: Containerized FastAPI GeoJSON API & Guardrailed Query Router",
            "Recipe 14.2: Live SCADA Wet-Well Anomaly Flagging & Freshness SLA",
            "Recipe 14.3: Interactive Digital Twin Decision Dashboard State Builder",
        ],
    },
}

__all__ = ["__version__", "CHAPTER_REGISTRY"]
