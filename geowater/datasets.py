"""Deterministic synthetic Riverbend Regional Water & Wastewater Authority (RRWWA) datasets.

All generators are seed-controlled and return standard NumPy/Pandas/GeoPandas objects
centered around the mid-continental RRWWA demonstration basin (~420,000 residents,
1,850 km^2 watershed, centered near 38.63 N, -90.20 W).
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, Polygon

RRWWA_CENTER = (38.6270, -90.1994)
RRWWA_EPSG_GEO = "EPSG:4326"
RRWWA_EPSG_PROJ = "EPSG:5070"


def make_rrwwa_pump_stations(seed: int = 42) -> gpd.GeoDataFrame:
    """Return 12 RRWWA pump and lift stations with criticality and elevation metadata."""
    rng = np.random.default_rng(seed)
    names = [
        "Northside Lift Station",
        "Mill Creek Booster",
        "Riverfront PS-01",
        "Oakwood Terrace LS",
        "Southbend Influent PS",
        "Westridge Relay",
        "Harbor View LS",
        "Clearwater Transfer PS",
        "Industrial Park LS",
        "East Fork Lift Station",
        "Greenway Force PS",
        "Valley Junction LS",
    ]
    n = len(names)
    lons = -90.28 + rng.uniform(0.01, 0.16, size=n)
    lats = 38.57 + rng.uniform(0.01, 0.11, size=n)
    capacity_mgd = np.round(rng.uniform(2.5, 42.0, size=n), 1)
    install_year = rng.integers(1962, 2021, size=n)
    ground_elev_m = np.round(132.0 + rng.uniform(-6.0, 28.0, size=n), 1)
    criticality = np.where(capacity_mgd >= 25, "Critical", np.where(capacity_mgd >= 12, "High", "Moderate"))
    customers = (capacity_mgd * 1850 + rng.integers(-1200, 1800, size=n)).clip(1800).astype(int)
    in_fema_100yr = ground_elev_m < 139.0
    hand_m = np.round(np.clip(ground_elev_m - 131.5 + rng.normal(0.0, 1.2, size=n), 0.3, 24.0), 2)

    return gpd.GeoDataFrame(
        {
            "station_id": [f"PS-{i+1:02d}" for i in range(n)],
            "name": names,
            "capacity_mgd": capacity_mgd,
            "install_year": install_year,
            "ground_elev_m": ground_elev_m,
            "hand_m": hand_m,
            "customers_served": customers,
            "criticality": criticality,
            "in_fema_100yr": in_fema_100yr,
            "backup_power": rng.choice([True, False], size=n, p=[0.65, 0.35]),
            "flood_barrier": rng.choice([True, False], size=n, p=[0.35, 0.65]),
        },
        geometry=[Point(lon, lat) for lon, lat in zip(lons, lats)],
        crs=RRWWA_EPSG_GEO,
    )


def make_rrwwa_census_tracts(nx: int = 4, ny: int = 3, seed: int = 42) -> gpd.GeoDataFrame:
    """Return a contiguous grid of RRWWA census tracts with CDC-style SVI attributes."""
    rng = np.random.default_rng(seed)
    x0, y0 = -90.29, 38.56
    dx, dy = 0.045, 0.038
    rows = []
    idx = 1
    for j in range(ny):
        for i in range(nx):
            poly = Polygon(
                [
                    (x0 + i * dx, y0 + j * dy),
                    (x0 + (i + 1) * dx, y0 + j * dy),
                    (x0 + (i + 1) * dx, y0 + (j + 1) * dy),
                    (x0 + i * dx, y0 + (j + 1) * dy),
                ]
            )
            svi = float(np.clip(0.18 + 0.55 * (1.0 - i / max(nx - 1, 1)) + rng.normal(0.0, 0.11), 0.08, 0.96))
            pop = int(rng.integers(14000, 52000))
            median_income = int(np.clip(118000 - 76000 * svi + rng.normal(0, 5000), 28000, 145000))
            rows.append(
                {
                    "tract_id": f"29510{idx:04d}",
                    "basin_id": f"B{(i // 2) + 1 + 2 * (j // 2)}",
                    "population": pop,
                    "svi": round(svi, 3),
                    "median_income_usd": median_income,
                    "ej_priority": svi >= 0.65,
                    "geometry": poly,
                }
            )
            idx += 1
    return gpd.GeoDataFrame(rows, crs=RRWWA_EPSG_GEO)


def make_rrwwa_pipe_network(n_pipes: int = 420, seed: int = 42) -> gpd.GeoDataFrame:
    """Return synthetic RRWWA water and sewer main segments with failure-risk covariates."""
    rng = np.random.default_rng(seed)
    materials = np.array(["Cast Iron", "Vitrified Clay", "Ductile Iron", "RCP", "PVC"])
    mat_probs = [0.30, 0.20, 0.20, 0.15, 0.15]
    rows = []
    for i in range(n_pipes):
        lon0 = rng.uniform(-90.285, -90.125)
        lat0 = rng.uniform(38.565, 38.670)
        angle = rng.choice([0.0, np.pi / 2.0, np.pi / 4.0, -np.pi / 4.0]) + rng.normal(0.0, 0.08)
        seg_deg = rng.uniform(0.004, 0.016)
        lon1 = np.clip(lon0 + seg_deg * np.cos(angle), -90.289, -90.111)
        lat1 = np.clip(lat0 + seg_deg * np.sin(angle), 38.561, 38.673)
        mat = str(rng.choice(materials, p=mat_probs))
        if mat in ("Cast Iron", "Vitrified Clay"):
            install_year = int(rng.integers(1945, 1982))
        elif mat in ("Ductile Iron", "RCP"):
            install_year = int(rng.integers(1972, 2008))
        else:
            install_year = int(rng.integers(1998, 2024))
        age = 2025 - install_year
        diam_mm = int(rng.choice([150, 200, 300, 450, 600, 900], p=[0.22, 0.26, 0.22, 0.15, 0.10, 0.05]))
        soil_corrosivity = float(np.clip(rng.uniform(0.1, 0.98), 0.05, 1.0))
        traffic_aadt = int(rng.integers(800, 38000))
        freeze_thaw_cycles = int(rng.integers(18, 62))
        prior_breaks = int(rng.poisson(lam=max(0.05, 0.012 * age + 0.55 * soil_corrosivity - 0.3)))
        pressure_surge_psi = round(float(rng.uniform(8.0, 58.0)), 1)
        near_hospital_or_school = bool(rng.random() < 0.22)
        cctv_pacp_score = round(float(np.clip(1.0 + 0.045 * age + 1.4 * soil_corrosivity + rng.normal(0, 0.6), 1.0, 5.0)), 2)

        logit = (
            -3.4
            + 0.038 * age
            + 1.9 * soil_corrosivity
            + 0.65 * prior_breaks
            + 0.024 * freeze_thaw_cycles
            + 0.018 * pressure_surge_psi
            - 0.0012 * diam_mm
            + (0.55 if mat in ("Cast Iron", "Vitrified Clay") else -0.45)
        )
        prob_fail = 1.0 / (1.0 + np.exp(-logit))
        record_year = int(rng.choice([2019, 2020, 2021, 2022, 2023, 2024], p=[0.14, 0.15, 0.17, 0.18, 0.18, 0.18]))
        failed = int(rng.random() < prob_fail)

        rows.append(
            {
                "pipe_id": f"P-{i+1:04d}",
                "asset_type": "Water Main" if mat in ("Cast Iron", "Ductile Iron", "PVC") else "Trunk Sewer",
                "material": mat,
                "install_year": install_year,
                "age_years": age,
                "diameter_mm": diam_mm,
                "soil_corrosivity": round(soil_corrosivity, 3),
                "traffic_aadt": traffic_aadt,
                "freeze_thaw_cycles": freeze_thaw_cycles,
                "prior_breaks": prior_breaks,
                "pressure_surge_psi": pressure_surge_psi,
                "cctv_pacp_score": cctv_pacp_score,
                "near_critical_facility": near_hospital_or_school,
                "record_year": record_year,
                "failed": failed,
                "rehab_cost_usd_per_m": int(380 + 0.85 * diam_mm + (120 if traffic_aadt > 15000 else 0)),
                "corridor_id": f"COR-{(i % 28) + 1:02d}",
                "geometry": LineString([(lon0, lat0), (lon1, lat1)]),
            }
        )
    return gpd.GeoDataFrame(rows, crs=RRWWA_EPSG_GEO)


def make_synthetic_dem(nx: int = 120, ny: int = 100, cell_size_m: float = 30.0, seed: int = 42) -> tuple[np.ndarray, dict]:
    """Generate a realistic valley DEM containing a central channel, tributary, road berm, and depressions."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 1, nx)
    ys = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(xs, ys)

    # Sloping river valley toward Y=0 (south)
    channel_center = 0.50 + 0.08 * np.sin(2.5 * np.pi * Y)
    valley = 24.0 * np.abs(X - channel_center) ** 1.35 + 14.0 * Y
    trib_center = 0.25 + 0.35 * (Y - 0.35)
    tributary = -4.2 * np.exp(-((X - trib_center) / 0.06) ** 2) * (Y > 0.32)
    channel_incision = -5.5 * np.exp(-((X - channel_center) / 0.055) ** 2)

    # Road embankment ("digital dam") crossing the valley near Y = 0.42
    road_berm = 3.2 * np.exp(-((Y - 0.42) / 0.018) ** 2)

    # Two natural/urban topographic depressions (retention pockets)
    dep1 = -2.4 * np.exp(-(((X - 0.30) / 0.06) ** 2 + ((Y - 0.55) / 0.05) ** 2))
    dep2 = -2.0 * np.exp(-(((X - 0.72) / 0.055) ** 2 + ((Y - 0.30) / 0.05) ** 2))

    micro_noise = rng.normal(0.0, 0.12, size=(ny, nx))
    dem = 130.0 + valley + tributary + channel_incision + road_berm + dep1 + dep2 + micro_noise
    meta = {
        "cell_size_m": cell_size_m,
        "nx": nx,
        "ny": ny,
        "crs": RRWWA_EPSG_PROJ,
        "nodata": -32768.0,
        "pour_point_rc": (4, int(nx * (0.50 + 0.08 * np.sin(2.5 * np.pi * 0.04)))),
        "road_berm_row": int(ny * 0.42),
    }
    return dem.astype(np.float64), meta


def make_synthetic_storm_cube(nt: int = 24, ny: int = 40, nx: int = 48, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a 3D hourly precipitation cube (time, y, x) in mm/hr with moving convective cell."""
    rng = np.random.default_rng(seed)
    t_hrs = np.arange(nt, dtype=float)
    xs = np.linspace(0, 1, nx)
    ys = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(xs, ys)
    cube = np.zeros((nt, ny, nx), dtype=np.float64)
    for t in range(nt):
        cx = 0.12 + 0.76 * (t / max(nt - 1, 1))
        cy = 0.32 + 0.36 * np.sin(np.pi * t / max(nt - 1, 1))
        intensity = 42.0 * np.exp(-((t - 10.5) / 4.2) ** 2)
        cell = intensity * np.exp(-(((X - cx) / 0.18) ** 2 + ((Y - cy) / 0.22) ** 2))
        stratiform = 0.18 * intensity * np.exp(-(((X - 0.5) / 0.55) ** 2 + ((Y - 0.5) / 0.55) ** 2))
        cube[t] = np.clip(cell + stratiform + rng.normal(0.0, 0.35, size=(ny, nx)), 0.0, None)
    return cube, t_hrs, np.array([38.56, 38.68, -90.29, -90.11])


def make_sewersheds(seed: int = 42) -> pd.DataFrame:
    """Return 8 RRWWA sewersheds with multi-year imperviousness and wet-weather flow metrics."""
    rng = np.random.default_rng(seed)
    names = [
        "SW-1 Urban Core",
        "SW-2 Mill Creek",
        "SW-3 Westridge Fringe",
        "SW-4 Harbor Industrial",
        "SW-5 Northside Suburbs",
        "SW-6 Oakwood Heights",
        "SW-7 Valley Junction",
        "SW-8 East Fork Growth",
    ]
    area_ha = np.array([620, 840, 1280, 510, 1050, 760, 690, 1180], dtype=float)
    isa_2018 = np.array([68.4, 41.2, 22.5, 62.0, 34.8, 38.1, 46.5, 19.6])
    isa_delta = np.array([2.1, 7.8, 19.4, 3.6, 13.5, 6.2, 8.9, 17.8])
    pipe_age_mean = np.array([64, 48, 26, 58, 32, 44, 53, 21], dtype=float)
    dwf_mgd = np.round(area_ha * (0.008 + 0.00012 * isa_2018), 2)
    peaking = np.round(1.9 + 0.048 * pipe_age_mean + 0.14 * isa_delta + rng.normal(0.0, 0.28, size=len(names)), 2)
    sso_5yr = np.round(np.clip(0.4 + 0.35 * isa_delta + 0.09 * pipe_age_mean - 3.2 + rng.normal(0, 0.8, len(names)), 0, 18)).astype(int)
    return pd.DataFrame(
        {
            "sewershed_id": [f"SW-{i+1}" for i in range(len(names))],
            "name": names,
            "area_ha": area_ha,
            "isa_2018_pct": isa_2018,
            "isa_2025_pct": np.round(isa_2018 + isa_delta, 1),
            "isa_delta_pct": isa_delta,
            "mean_pipe_age_yr": pipe_age_mean,
            "dwf_mgd": dwf_mgd,
            "peak_wwf_mgd": np.round(dwf_mgd * peaking, 2),
            "peaking_factor": peaking,
            "sso_events_5yr": sso_5yr,
        }
    )


def make_reservoir_spectra(seed: int = 42) -> tuple[np.ndarray, pd.DataFrame]:
    """Return wavelengths (400-900 nm) and reflectance curves for Clearwater Reservoir water classes."""
    rng = np.random.default_rng(seed)
    wl = np.linspace(400.0, 900.0, 101)
    # Clear Case I water
    clear = 0.042 * np.exp(-((wl - 455.0) / 110.0) ** 2) + 0.004
    # Chlorophyll-a rich algal bloom with 620 nm phycocyanin dip, 665 nm Chl absorption, 709 nm red-edge peak
    algae = (
        0.018 * np.exp(-((wl - 555.0) / 70.0) ** 2)
        - 0.009 * np.exp(-((wl - 620.0) / 18.0) ** 2)
        - 0.014 * np.exp(-((wl - 665.0) / 16.0) ** 2)
        + 0.048 * np.exp(-((wl - 709.0) / 22.0) ** 2)
        + 0.015 * np.exp(-((wl - 790.0) / 65.0) ** 2)
        + 0.016
    )
    algae = np.clip(algae, 0.003, 0.12)
    # Turbid SPM-dominated river plume
    turbid = 0.068 * np.exp(-((wl - 605.0) / 155.0) ** 2) + 0.014 * (wl > 700) * np.exp(-((wl - 700.0) / 140.0))
    # CDOM humic water (strong blue absorption)
    cdom = 0.019 * (1.0 - 0.72 * np.exp(-(wl - 400.0) / 75.0)) * np.exp(-((wl - 590.0) / 180.0) ** 2)
    df = pd.DataFrame(
        {
            "wavelength_nm": wl,
            "clear_water": np.clip(clear + rng.normal(0, 0.0004, len(wl)), 0.001, None),
            "hab_cyanobacteria": np.clip(algae + rng.normal(0, 0.0006, len(wl)), 0.001, None),
            "turbid_plume": np.clip(turbid + rng.normal(0, 0.0006, len(wl)), 0.001, None),
            "cdom_rich": np.clip(cdom + rng.normal(0, 0.0004, len(wl)), 0.001, None),
        }
    )
    return wl, df


def make_borehole_inventory(n_wells: int = 240, seed: int = 42) -> pd.DataFrame:
    """Return synthetic borehole hydrogeologic inventory for groundwater potential zonation."""
    rng = np.random.default_rng(seed)
    lithology_score = rng.choice([0.2, 0.5, 0.75, 0.95], size=n_wells, p=[0.2, 0.3, 0.3, 0.2])
    lineament_density = np.round(rng.uniform(0.1, 3.8, size=n_wells), 2)
    drainage_density = np.round(rng.uniform(0.3, 3.6, size=n_wells), 2)
    slope_deg = np.round(rng.exponential(4.2, size=n_wells).clip(0.2, 26.0), 2)
    rainfall_mm = np.round(rng.uniform(760, 1280, size=n_wells), 1)
    twi = np.round(np.clip(11.5 - 0.35 * slope_deg + rng.normal(0, 1.4, size=n_wells), 3.0, 17.5), 2)
    soil_perm = np.round(rng.uniform(0.1, 1.0, size=n_wells), 3)
    lulc_recharge = np.round(rng.uniform(0.15, 0.95, size=n_wells), 3)

    logit = (
        -3.8
        + 2.4 * lithology_score
        + 0.75 * lineament_density
        - 0.42 * drainage_density
        - 0.16 * slope_deg
        + 0.0022 * (rainfall_mm - 900)
        + 0.22 * twi
        + 1.3 * soil_perm
        + 0.8 * lulc_recharge
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    high_yield = (rng.random(n_wells) < prob).astype(int)
    yield_gpm = np.round(np.where(high_yield == 1, rng.uniform(45, 220, n_wells), rng.uniform(3, 44, n_wells)), 1)
    basin_id = [f"B{(i % 6) + 1}" for i in range(n_wells)]
    return pd.DataFrame(
        {
            "well_id": [f"W-{i+1:03d}" for i in range(n_wells)],
            "basin_id": basin_id,
            "lithology_score": lithology_score,
            "lineament_density": lineament_density,
            "drainage_density": drainage_density,
            "slope_deg": slope_deg,
            "rainfall_mm": rainfall_mm,
            "twi": twi,
            "soil_permeability": soil_perm,
            "lulc_recharge": lulc_recharge,
            "yield_gpm": yield_gpm,
            "high_yield": high_yield,
        }
    )


def make_scada_wetwell_stream(n_steps: int = 240, seed: int = 42) -> pd.DataFrame:
    """Return 15-minute wet-well level, pump flow, rainfall, and telemetry delay stream with injected anomalies."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-08-14 00:00", periods=n_steps, freq="15min")
    t = np.arange(n_steps, dtype=float)
    rain_mm = (
        11.0 * np.exp(-((t - 82) / 6.0) ** 2)
        + 18.5 * np.exp(-((t - 178) / 5.0) ** 2)
        + rng.uniform(0, 0.25, n_steps)
    )
    inflow_lps = 95.0 + 28.0 * np.sin(2 * np.pi * t / 96.0 - 1.1) + 4.8 * rain_mm + rng.normal(0, 3.0, n_steps)
    outflow_lps = np.clip(inflow_lps * 0.99 + rng.normal(0, 2.5, n_steps), 40.0, 210.0)
    # Inject pump failure around steps 180-192 (outflow drops sharply while level surges)
    if n_steps > 180:
        end_f = min(192, n_steps)
        outflow_lps[180:end_f] = 68.0 + rng.normal(0, 2.0, end_f - 180)
    level_m = np.zeros(n_steps)
    level_m[0] = 2.1
    for i in range(1, n_steps):
        delta_h = (inflow_lps[i] - outflow_lps[i]) * 0.011
        level_m[i] = np.clip(level_m[i - 1] + delta_h - 0.06 * (level_m[i - 1] - 2.1), 0.7, 5.4)
    # Inject sensor stuck/stale telemetry lag at steps 120-128
    age_sec = rng.integers(5, 45, size=n_steps).astype(float)
    if n_steps > 120:
        end_s = min(129, n_steps)
        age_sec[120:end_s] = np.linspace(120, 960, end_s - 120)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "station_id": "PS-05",
            "rainfall_mm_hr": np.round(rain_mm, 2),
            "inflow_lps": np.round(inflow_lps, 2),
            "outflow_lps": np.round(outflow_lps, 2),
            "wetwell_level_m": np.round(level_m, 3),
            "telemetry_age_sec": np.round(age_sec, 1),
        }
    )
