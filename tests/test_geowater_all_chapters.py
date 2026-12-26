"""End-to-end tests covering all 14 geowater chapter modules and RRWWA datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import geowater
from geowater import (
    CHAPTER_REGISTRY,
    ch01_utilities,
    ch02_opengeos,
    ch03_data_essentials,
    ch04_watershed,
    ch05_flood,
    ch06_segmentation,
    ch07_impervious_ii,
    ch08_subsurface,
    ch09_siting,
    ch10_water_quality,
    ch11_groundwater,
    ch12_physics_ai,
    ch13_uncertainty_equity,
    ch14_digital_twin,
    datasets,
)


def test_registry_complete() -> None:
    assert geowater.__version__ == "0.1.0"
    assert sorted(CHAPTER_REGISTRY.keys()) == list(range(1, 15))
    for ch, meta in CHAPTER_REGISTRY.items():
        assert len(meta["recipes"]) == 3
        assert "geowater.ch" in meta["module"]


def test_datasets() -> None:
    assert len(datasets.make_rrwwa_pump_stations()) == 12
    assert len(datasets.make_rrwwa_census_tracts()) == 12
    assert len(datasets.make_rrwwa_pipe_network(n_pipes=60)) == 60
    dem, meta = datasets.make_synthetic_dem(nx=40, ny=35)
    assert dem.shape == (35, 40)
    assert meta["crs"] == "EPSG:5070"
    cube, t_hrs, _ = datasets.make_synthetic_storm_cube(nt=12, ny=20, nx=24)
    assert cube.shape == (12, 20, 24)
    assert len(t_hrs) == 12
    assert len(datasets.make_sewersheds()) == 8
    wl, sp = datasets.make_reservoir_spectra()
    assert len(wl) == len(sp)
    assert len(datasets.make_borehole_inventory(n_wells=80)) == 80
    assert len(datasets.make_scada_wetwell_stream(n_steps=60)) == 60


def test_ch01_utilities() -> None:
    sc = ch01_utilities.compute_tam_readiness_scorecard()
    assert len(sc) == 8
    assert {"composite_score", "priority_tier", "rank"}.issubset(sc.columns)
    sr = ch01_utilities.match_sensor_resolution(feature_scale_m=20.0, revisit_req_hours=120.0)
    assert "recommended" in sr.columns
    gdf, kpi = ch01_utilities.summarize_flood_exposure()
    assert len(gdf) == 12
    assert kpi["total_stations"] == 12
    m = ch01_utilities.create_utility_split_map(gdf)
    assert m is not None


def test_ch02_opengeos(tmp_path: Path) -> None:
    spec = ch02_opengeos.build_stac_search_spec([-90.3, 38.5, -90.1, 38.7], "2024-06-01/2024-09-01")
    assert spec["collection"] == "sentinel-2-l2a"
    io_df = ch02_opengeos.simulate_cog_vs_legacy_io()
    assert (io_df["bytes_saved_pct"] > 0).any()
    dem, _ = datasets.make_synthetic_dem(nx=64, ny=64)
    cog_info = ch02_opengeos.convert_raster_to_cog(dem, tmp_path / "dem_cog.tif")
    assert Path(cog_info["path"]).exists()
    assert cog_info["size_bytes"] > 0
    pq_info = ch02_opengeos.export_geoparquet_with_metadata(
        datasets.make_rrwwa_pump_stations(), tmp_path / "stations.parquet"
    )
    assert pq_info["row_count"] == 12
    manifest = ch02_opengeos.generate_repro_manifest()
    assert "python_version" in manifest


def test_ch03_data_essentials() -> None:
    crs_df = ch03_data_essentials.audit_crs_distortion()
    assert {"EPSG:4326", "EPSG:3857", "EPSG:5070"}.issubset(set(crs_df["crs"]))
    exp_df, audit = ch03_data_essentials.pipe_tract_exposure_duckdb()
    assert len(exp_df) > 0
    assert "sql_executed" in audit
    cube_res = ch03_data_essentials.analyze_storm_cube()
    assert cube_res["peak_1hr_mm"] > 0
    arr = np.random.default_rng(0).random((100, 100))
    chips = ch03_data_essentials.generate_overlapping_chips(arr, mask=(arr > 0.5).astype(int), chip_size=32, stride=24)
    assert len(chips["chips"]) > 4


def test_ch04_watershed() -> None:
    dem, meta = datasets.make_synthetic_dem(nx=80, ny=70)
    res = ch04_watershed.delineate_watershed_pipeline(dem=dem, pour_point_rc=meta["pour_point_rc"])
    assert res["metrics"]["area_km2"] > 0
    lidar = ch04_watershed.classify_lidar_surfaces(nx=60, ny=40)
    assert lidar["summary"]["outlier_count_removed"] > 0
    depth, dep_df = ch04_watershed.compute_depression_ponding_volumes(res["dem_raw"], res["dem_filled"])
    assert depth.shape == dem.shape
    assert len(dep_df) >= 1


def test_ch05_flood() -> None:
    sar = ch05_flood.detect_sar_flood_extent()
    assert sar["kpis"]["filtered_km2"] > 0
    assert sar["kpis"]["false_positives_removed_pct"] > 0
    fused = ch05_flood.fuse_optical_sar_flood(sar["filtered_flood_mask"])
    assert fused["provenance"].shape == sar["filtered_flood_mask"].shape
    ls_gdf, ls_kpi = ch05_flood.score_lift_station_exposure()
    assert len(ls_gdf) == 12
    assert "stations_at_risk" in ls_kpi or "critical_count" in ls_kpi or len(ls_kpi) >= 3


def test_ch06_segmentation() -> None:
    scene = ch06_segmentation.make_synthetic_aerial_water_scene()
    seg = ch06_segmentation.prompted_water_segmentation(prompt="all water features", scene=scene)
    gdf, qa = ch06_segmentation.clean_water_polygons(seg["mask"])
    assert qa["all_valid"] is True
    assert len(gdf) >= 1
    ev = ch06_segmentation.evaluate_segmentation_masks(seg["mask"], scene["gt_mask"])
    assert ev["iou_jaccard"] > 0.5


def test_ch07_impervious_ii() -> None:
    traj = ch07_impervious_ii.make_dynamic_world_trajectory()
    assert len(traj) == 64
    isa_df, isa_sum = ch07_impervious_ii.compute_sewershed_isa_change()
    assert isa_sum["r2"] > 0.4
    rec_df, rec_sum = ch07_impervious_ii.reconcile_building_imperviousness()
    assert len(rec_df) == 60
    assert rec_sum["flagged_unpermitted_count"] > 0
    rdii = ch07_impervious_ii.decompose_rdii_hydrograph()
    assert rdii["peaking_factor"] > 1.5


def test_ch08_subsurface() -> None:
    enriched, sum_d = ch08_subsurface.enrich_pipe_covariates()
    assert "length_m" in enriched.columns
    assert sum_d["n_pipes"] == 420
    mod = ch08_subsurface.train_pipe_break_model(enriched)
    assert mod["metrics"]["pr_auc"] > 0.2
    cor_df, curve_df, opt = ch08_subsurface.compute_bre_and_optimize_corridors(mod["scored_df"])
    assert opt["selected_corridors"] >= 1
    assert len(curve_df) >= 3


def test_ch09_siting() -> None:
    mat = np.array(
        [
            [1.0, 2.0, 3.0, 2.0],
            [0.5, 1.0, 2.0, 1.0],
            [1 / 3, 0.5, 1.0, 0.5],
            [0.5, 1.0, 2.0, 1.0],
        ]
    )
    ahp = ch09_siting.compute_ahp_weights(mat)
    assert ahp["is_consistent"] is True
    cands, sens, ssum = ch09_siting.site_pump_station_mcda()
    assert ssum["eligible_count"] >= 1
    assert len(sens) >= 4
    plume = ch09_siting.model_outfall_plume_decay()
    assert plume["delta_T_c"].iloc[0] > plume["delta_T_c"].iloc[-1]
    bio = ch09_siting.screen_biosolids_sites_part503()
    assert bio["eligible_count"] >= 1


def test_ch10_water_quality() -> None:
    idx_df = ch10_water_quality.compute_bio_optical_indices()
    assert "ndci" in idx_df.columns
    unmix = ch10_water_quality.unmix_hyperspectral_phycocyanin()
    assert unmix["unmixing_rmse"] < 0.01
    cal = ch10_water_quality.calibrate_sonde_and_screen_spill()
    assert len(cal["alerts_df"]) >= 10
    assert cal["spill_summary"]["accuracy"] >= 0.8


def test_ch11_groundwater() -> None:
    gw = ch11_groundwater.train_gwpz_classifiers()
    assert gw["metrics_df"]["roc_auc"].max() > 0.65
    grace = ch11_groundwater.analyze_grace_groundwater_depletion()
    assert grace["trend_significant"] is True
    assert grace["secular_rate_cm_yr"] < 0
    insar = ch11_groundwater.screen_insar_subsidence_pipe_stress()
    assert len(insar["flagged_pipes_df"]) >= 1


def test_ch12_physics_ai() -> None:
    pinn = ch12_physics_ai.train_mass_balance_pinn_vs_mlp(epochs=80)
    assert pinn["pinn_metrics"]["negative_flow_count"] == 0
    assert pinn["pinn_metrics"]["mass_balance_error_pct"] < pinn["mlp_metrics"]["mass_balance_error_pct"]
    hyb = ch12_physics_ai.train_hybrid_scscn_residual_model()
    assert len(hyb["metrics_df"]) == 3
    ens = ch12_physics_ai.simulate_compound_flood_ensemble(n_members=30)
    assert ens["stage_ensemble"].shape[0] == 30


def test_ch13_uncertainty_equity() -> None:
    df = ch13_uncertainty_equity.make_tract_vulnerability_dataset(n_tracts=120)
    mi = ch13_uncertainty_equity.compute_morans_i(df["infra_failure_index"].to_numpy(), df[["x_km", "y_km"]].to_numpy())
    assert mi["morans_i"] > 0
    cv = ch13_uncertainty_equity.compare_random_vs_spatial_cv(df)
    assert cv["random_cv"]["rmse"] > 0
    conf = ch13_uncertainty_equity.split_conformal_risk_intervals(df, alpha=0.10)
    assert conf["empirical_coverage"] >= 0.75
    cip = ch13_uncertainty_equity.optimize_equity_weighted_cip(df)
    assert len(cip["dapp_df"]) == 3


def test_ch14_digital_twin(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit.jsonl"
    app = ch14_digital_twin.create_digital_twin_api(audit_log_path=audit_path)
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assets = client.get("/assets?in_fema_100yr=true")
    assert assets.status_code == 200
    assert assets.json()["type"] == "FeatureCollection"
    blocked = client.post("/agent/query", json={"question": "DROP TABLE pump_stations"})
    assert blocked.status_code == 200
    assert blocked.json()["allowed"] is False
    assert blocked.json()["status"] == "blocked"
    ok = client.post("/agent/query", json={"question": "Which critical stations are in flood zone?"})
    assert ok.status_code == 200
    assert ok.json()["allowed"] is True
    assert audit_path.exists()
    scada_df, kpis = ch14_digital_twin.detect_scada_wetwell_anomalies()
    assert kpis["anomaly_steps"] >= 1
    assert kpis["stale_telemetry_steps"] >= 1
    state = ch14_digital_twin.build_twin_dashboard_state()
    assert len(state["stations_gdf"]) == 12
