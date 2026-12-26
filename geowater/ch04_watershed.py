"""Chapter 4: Watershed Delineation & LiDAR Processing with WhiteboxTools.

Provides a fast pure-NumPy/SciPy hydrologically conditioned D8 watershed
pipeline (priority-flood depression filling, road-berm least-cost breach,
flow direction & accumulation, stream extraction, pour-point snapping, and
upstream watershed delineation), an optional WhiteboxTools hook, airborne
LiDAR surface classification (DEM/DSM/CHM), and depression ponding volumes.
"""

from __future__ import annotations

import heapq
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage

from geowater.datasets import make_synthetic_dem

try:
    import whitebox as _whitebox
except ImportError:  # pragma: no cover - optional fallback
    _whitebox = None

# ESRI D8 neighbor offsets: (dr, dc, esri_code, step_distance_factor)
_D8_NEIGHBORS: tuple[tuple[int, int, int, float], ...] = (
    (0, 1, 1, 1.0),          # East
    (1, 1, 2, np.sqrt(2.0)), # SE
    (1, 0, 4, 1.0),          # South
    (1, -1, 8, np.sqrt(2.0)),# SW
    (0, -1, 16, 1.0),        # West
    (-1, -1, 32, np.sqrt(2.0)), # NW
    (-1, 0, 64, 1.0),        # North
    (-1, 1, 128, np.sqrt(2.0)), # NE
)

_ESRI_TO_OFFSET: dict[int, tuple[int, int, float]] = {
    code: (dr, dc, dist) for dr, dc, code, dist in _D8_NEIGHBORS
}


def _priority_flood_fill(dem: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Run Barnes et al. (2014) priority-flood depression filling with cycle-free flow pointers.

    Returns
    -------
    filled : np.ndarray
        Hydrologically filled DEM.
    flow_dir : np.ndarray
        ESRI D8 code pointing downstream toward the cell from which water floods.
    parent_rc : np.ndarray
        Shape ``(ny, nx, 2)`` downstream parent indices (``-1`` for boundary outlets).
    visit_order : list[tuple[int, int]]
        Order in which cells were popped from the priority queue (guaranteed
        downstream-before-upstream for accumulation).
    """
    ny, nx = dem.shape
    filled = dem.astype(np.float64, copy=True)
    closed = np.zeros((ny, nx), dtype=bool)
    flow_dir = np.zeros((ny, nx), dtype=np.uint8)
    parent_rc = np.full((ny, nx, 2), -1, dtype=np.int32)

    heap: list[tuple[float, int, int]] = []
    # Seed all boundary cells as drainage outlets
    for r in range(ny):
        for c in (0, nx - 1):
            if not closed[r, c]:
                closed[r, c] = True
                heapq.heappush(heap, (float(filled[r, c]), r, c))
    for c in range(1, nx - 1):
        for r in (0, ny - 1):
            if not closed[r, c]:
                closed[r, c] = True
                heapq.heappush(heap, (float(filled[r, c]), r, c))

    visit_order: list[tuple[int, int]] = []
    # Reverse lookup for direction from neighbor -> current cell
    rev_code = {(-dr, -dc): code for dr, dc, code, _ in _D8_NEIGHBORS}

    while heap:
        elev, r, c = heapq.heappop(heap)
        visit_order.append((r, c))
        for dr, dc, _, _ in _D8_NEIGHBORS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ny and 0 <= nc < nx and not closed[nr, nc]:
                closed[nr, nc] = True
                ne = float(filled[nr, nc])
                if ne < elev:
                    filled[nr, nc] = elev
                    push_e = elev
                else:
                    push_e = ne
                parent_rc[nr, nc, 0] = r
                parent_rc[nr, nc, 1] = c
                flow_dir[nr, nc] = rev_code[(dr, dc)]
                heapq.heappush(heap, (push_e, nr, nc))

    return filled, flow_dir, parent_rc, visit_order


def _breach_road_berm(dem: np.ndarray, road_berm_row: int) -> tuple[np.ndarray, float]:
    """Carve a least-cost culvert breach across a road embankment crossing the main channel."""
    ny, nx = dem.shape
    breached = dem.copy()
    r0 = max(2, min(ny - 3, int(road_berm_row)))

    # Locate the sinuous thalweg minimum along each row across the embankment zone
    up_row = min(ny - 1, r0 + 6)
    dn_row = max(0, r0 - 6)
    c_start = int(nx * 0.25)
    c_end = int(nx * 0.75)

    thalweg_cols = {
        r: c_start + int(np.argmin(breached[r, c_start:c_end]))
        for r in range(dn_row, up_row + 1)
    }
    z_up = float(breached[up_row, thalweg_cols[up_row]])
    z_dn = float(breached[dn_row, thalweg_cols[dn_row]])

    # Carve a narrow 3-cell culvert notch monotonically sloping from upstream to downstream
    span = max(1, up_row - dn_row)
    max_cut = 0.0
    for r in range(dn_row, up_row + 1):
        frac = (r - dn_row) / span
        target_z = z_dn + frac * (z_up - z_dn)
        c_center = thalweg_cols[r]
        for dc, offset in ((-1, 0.35), (0, 0.0), (1, 0.35)):
            c = c_center + dc
            if 0 <= c < nx:
                old_z = float(breached[r, c])
                new_z = min(old_z, target_z + offset)
                cut = old_z - new_z
                if cut > max_cut:
                    max_cut = cut
                breached[r, c] = new_z

    return breached, float(max_cut)


def _compute_flow_accumulation(
    parent_rc: np.ndarray,
    visit_order: list[tuple[int, int]],
) -> np.ndarray:
    """Compute exact D8 flow accumulation (cell counts including self) in topological order."""
    ny, nx, _ = parent_rc.shape
    accum = np.ones((ny, nx), dtype=np.int32)
    # Reverse of priority-flood pop order processes every upstream cell before its parent
    for r, c in reversed(visit_order):
        pr = int(parent_rc[r, c, 0])
        pc = int(parent_rc[r, c, 1])
        if pr >= 0 and pc >= 0:
            accum[pr, pc] += accum[r, c]
    return accum


def _delineate_upstream_mask(
    parent_rc: np.ndarray,
    pour_rc: tuple[int, int],
) -> np.ndarray:
    """Trace all cells draining into ``pour_rc`` via reverse-pointer BFS."""
    ny, nx, _ = parent_rc.shape
    children: list[list[tuple[int, int]]] = [[] for _ in range(ny * nx)]
    for r in range(ny):
        for c in range(nx):
            pr = int(parent_rc[r, c, 0])
            pc = int(parent_rc[r, c, 1])
            if pr >= 0 and pc >= 0:
                children[pr * nx + pc].append((r, c))

    mask = np.zeros((ny, nx), dtype=bool)
    sr, sc = int(pour_rc[0]), int(pour_rc[1])
    if not (0 <= sr < ny and 0 <= sc < nx):
        return mask

    q: deque[tuple[int, int]] = deque([(sr, sc)])
    mask[sr, sc] = True
    while q:
        r, c = q.popleft()
        for cr, cc in children[r * nx + c]:
            if not mask[cr, cc]:
                mask[cr, cc] = True
                q.append((cr, cc))
    return mask


def delineate_watershed_pipeline(
    dem: np.ndarray | None = None,
    cell_size_m: float = 30.0,
    stream_threshold: int = 45,
    pour_point_rc: tuple[int, int] | None = None,
    use_whitebox_tif_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute a DEM-to-watershed hydrologic conditioning and delineation pipeline.

    Runs priority-flood depression filling, least-cost culvert breaching across
    a central road berm, cycle-free D8 flow direction and accumulation, stream
    extraction, pour-point snapping, and upstream basin delineation. Optionally
    triggers ``whitebox.WhiteboxTools`` if ``use_whitebox_tif_path`` points to an
    existing GeoTIFF on disk.

    Parameters
    ----------
    dem : np.ndarray, optional
        2D elevation raster in meters. Defaults to
        :func:`geowater.datasets.make_synthetic_dem`.
    cell_size_m : float, default=30.0
        Horizontal pixel spacing in meters.
    stream_threshold : int, default=45
        Minimum upstream cell count defining stream channel pixels.
    pour_point_rc : tuple[int, int], optional
        Initial pour-point ``(row, col)`` to snap onto the nearest high-accumulation
        channel cell.
    use_whitebox_tif_path : str or Path, optional
        Optional path to an existing GeoTIFF DEM to additionally process via
        ``whitebox.WhiteboxTools``.

    Returns
    -------
    dict[str, Any]
        Dictionary containing arrays (``dem_raw``, ``dem_filled``,
        ``dem_breached``, ``diff_fill``, ``flow_dir``, ``flow_accum``,
        ``streams``, ``watershed``), ``metrics``, and optional
        ``whitebox_status``.
    """
    if dem is None:
        dem_raw, meta = make_synthetic_dem(cell_size_m=cell_size_m)
        road_berm_row = int(meta["road_berm_row"])
        init_pp = meta["pour_point_rc"] if pour_point_rc is None else pour_point_rc
    else:
        dem_raw = np.asarray(dem, dtype=np.float64)
        if dem_raw.ndim != 2:
            raise ValueError(f"Expected 2D DEM array, got shape {dem_raw.shape}.")
        road_berm_row = int(dem_raw.shape[0] * 0.42)
        init_pp = (
            (max(1, int(dem_raw.shape[0] * 0.04)), dem_raw.shape[1] // 2)
            if pour_point_rc is None
            else pour_point_rc
        )

    ny, nx = dem_raw.shape
    dem_filled, _, _, _ = _priority_flood_fill(dem_raw)
    diff_fill = np.clip(dem_filled - dem_raw, 0.0, None)

    dem_breached_raw, road_breach_m = _breach_road_berm(dem_raw, road_berm_row)
    dem_breached, flow_dir, parent_rc, visit_order = _priority_flood_fill(dem_breached_raw)
    flow_accum = _compute_flow_accumulation(parent_rc, visit_order)
    streams = flow_accum >= int(stream_threshold)

    # Snap pour point to maximum accumulation cell within search window
    pr_in = int(np.clip(init_pp[0], 0, ny - 1))
    pc_in = int(np.clip(init_pp[1], 0, nx - 1))
    radius = 8
    r_lo, r_hi = max(0, pr_in - radius), min(ny, pr_in + radius + 1)
    c_lo, c_hi = max(0, pc_in - radius), min(nx, pc_in + radius + 1)
    sub_acc = flow_accum[r_lo:r_hi, c_lo:c_hi]
    local_idx = np.unravel_index(int(np.argmax(sub_acc)), sub_acc.shape)
    snapped_rc = (r_lo + int(local_idx[0]), c_lo + int(local_idx[1]))
    snap_dist_m = float(np.hypot(snapped_rc[0] - pr_in, snapped_rc[1] - pc_in) * cell_size_m)

    watershed = _delineate_upstream_mask(parent_rc, snapped_rc)

    cell_area_m2 = float(cell_size_m) ** 2
    ws_cells = int(watershed.sum())
    area_km2 = ws_cells * cell_area_m2 / 1e6
    area_ha = ws_cells * cell_area_m2 / 1e4

    # Approximate stream length inside the delineated watershed
    stream_in_ws = streams & watershed
    stream_len_m = 0.0
    sr_idx, sc_idx = np.where(stream_in_ws)
    for r, c in zip(sr_idx, sc_idx):
        code = int(flow_dir[r, c])
        step_factor = _ESRI_TO_OFFSET[code][2] if code in _ESRI_TO_OFFSET else 1.0
        stream_len_m += step_factor * float(cell_size_m)
    stream_length_km = float(stream_len_m / 1000.0)
    drainage_density = float(stream_length_km / area_km2) if area_km2 > 0 else 0.0

    # Optional WhiteboxTools execution path
    whitebox_status: dict[str, Any] | None = None
    if use_whitebox_tif_path is not None:
        tif_path = Path(use_whitebox_tif_path)
        if not tif_path.exists():
            whitebox_status = {"executed": False, "reason": f"File not found: {tif_path}"}
        elif _whitebox is None:
            whitebox_status = {"executed": False, "reason": "whitebox package not installed"}
        else:
            try:
                wbt = _whitebox.WhiteboxTools()
                wbt.verbose = False
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp = Path(tmpdir)
                    breached_tif = tmp / "breached.tif"
                    d8_tif = tmp / "d8_pointer.tif"
                    acc_tif = tmp / "d8_accum.tif"
                    wbt.breach_depressions_least_cost(
                        dem=str(tif_path.resolve()),
                        output=str(breached_tif),
                        dist=5,
                        fill=True,
                    )
                    wbt.d8_pointer(dem=str(breached_tif), output=str(d8_tif))
                    wbt.d8_flow_accumulation(i=str(d8_tif), output=str(acc_tif), pntr=True)
                    whitebox_status = {
                        "executed": True,
                        "breached_exists": breached_tif.exists(),
                        "d8_pointer_exists": d8_tif.exists(),
                        "flow_accum_exists": acc_tif.exists(),
                    }
            except Exception as exc:  # pragma: no cover - runtime binary guard
                whitebox_status = {"executed": False, "reason": str(exc)}

    metrics: dict[str, Any] = {
        "area_km2": round(area_km2, 3),
        "area_ha": round(area_ha, 1),
        "watershed_cells": ws_cells,
        "stream_cells": int(stream_in_ws.sum()),
        "stream_length_km": round(stream_length_km, 3),
        "drainage_density": round(drainage_density, 3),
        "input_pour_point_rc": (pr_in, pc_in),
        "snapped_rc": snapped_rc,
        "snap_distance_m": round(snap_dist_m, 1),
        "max_accum_cells": int(flow_accum[snapped_rc]),
        "road_berm_breach_m": round(road_breach_m, 2),
        "max_fill_depth_m": round(float(diff_fill.max()), 2),
        "mean_fill_depth_m": round(float(diff_fill[diff_fill > 0].mean()), 2) if (diff_fill > 0).any() else 0.0,
        "filled_cell_count": int((diff_fill > 0.01).sum()),
        "cell_size_m": float(cell_size_m),
        "stream_threshold": int(stream_threshold),
        "engine": "numpy_priority_flood",
    }

    result: dict[str, Any] = {
        "dem_raw": dem_raw,
        "dem_filled": dem_filled,
        "dem_breached": dem_breached,
        "diff_fill": diff_fill,
        "flow_dir": flow_dir,
        "flow_accum": flow_accum,
        "streams": streams,
        "watershed": watershed,
        "metrics": metrics,
    }
    if whitebox_status is not None:
        result["whitebox_status"] = whitebox_status
    return result


def classify_lidar_surfaces(
    nx: int = 100,
    ny: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize and classify airborne LiDAR DEM, DSM, and Canopy Height Model (CHM).

    Injects realistic urban buildings, tree canopy crowns, a bridge deck over
    a incised channel, and noisy high/low outlier returns, then filters outliers
    via a robust local-median MAD z-score filter.

    Parameters
    ----------
    nx : int, default=100
        Grid width (columns).
    ny : int, default=60
        Grid height (rows).
    seed : int, default=42
        Random seed for deterministic generation.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``dem_bare``, ``dsm_raw``, ``dsm_clean``, ``chm``,
        ``outlier_mask``, ``classification`` (``0=ground``, ``1=vegetation``,
        ``2=building``, ``3=bridge``, ``4=noise_outlier``), ``class_labels``,
        and ``summary`` statistics.
    """
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 1.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(xs, ys)

    # Bare-earth terrain with central incised stream valley
    channel = -3.8 * np.exp(-((X - 0.50) / 0.08) ** 2)
    dem_bare = 135.0 + 12.0 * (X - 0.5) ** 2 + 6.0 * Y + channel + rng.normal(0.0, 0.08, (ny, nx))

    dsm_true = dem_bare.copy()
    true_class = np.zeros((ny, nx), dtype=np.uint8)  # 0=ground

    # Rectilinear buildings (class 2)
    bldg_specs = [
        (0.10, 0.24, 0.16, 0.36, 9.5),
        (0.14, 0.29, 0.56, 0.78, 13.0),
        (0.66, 0.80, 0.18, 0.38, 11.2),
        (0.72, 0.88, 0.54, 0.74, 8.4),
    ]
    for x0, x1, y0, y1, height in bldg_specs:
        b_mask = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        dsm_true[b_mask] = dem_bare[b_mask] + height + rng.normal(0.0, 0.06, int(b_mask.sum()))
        true_class[b_mask] = 2

    # Tree canopy crowns (class 1)
    n_trees = 18
    veg_height = np.zeros((ny, nx), dtype=np.float64)
    for _ in range(n_trees):
        tx = rng.uniform(0.06, 0.94)
        ty = rng.uniform(0.06, 0.94)
        rad = rng.uniform(0.035, 0.065)
        h_crown = rng.uniform(6.5, 19.0)
        crown = h_crown * np.exp(-(((X - tx) / rad) ** 2 + ((Y - ty) / (rad * 1.25)) ** 2))
        veg_height = np.maximum(veg_height, crown)
    veg_mask = (veg_height > 1.2) & (true_class == 0)
    dsm_true[veg_mask] = dem_bare[veg_mask] + veg_height[veg_mask]
    true_class[veg_mask] = 1

    # Bridge deck spanning the stream channel (class 3)
    bridge_mask = (np.abs(Y - 0.45) <= 0.032) & (X >= 0.39) & (X <= 0.61)
    bank_elev = float(np.median(dem_bare[(np.abs(Y - 0.45) <= 0.04) & ((np.abs(X - 0.38) < 0.02) | (np.abs(X - 0.62) < 0.02))]))
    dsm_true[bridge_mask] = bank_elev + 1.4
    true_class[bridge_mask] = 3

    # Inject noisy bird/multipath high and low outliers
    dsm_raw = dsm_true.copy()
    n_outliers = max(12, int(0.008 * nx * ny))
    oy = rng.integers(1, ny - 1, size=n_outliers)
    ox = rng.integers(1, nx - 1, size=n_outliers)
    spikes = rng.choice([-1.0, 1.0], size=n_outliers) * rng.uniform(18.0, 42.0, size=n_outliers)
    dsm_raw[oy, ox] += spikes

    # Robust local-median MAD outlier filtering
    local_med = ndimage.median_filter(dsm_raw, size=5)
    residual = dsm_raw - local_med
    mad = float(np.median(np.abs(residual - np.median(residual))))
    robust_sigma = max(1.4826 * mad, 0.35)
    robust_z = np.abs(residual) / robust_sigma
    outlier_mask = (robust_z > 12.0) & (np.abs(residual) > 15.0)

    dsm_clean = np.where(outlier_mask, local_med, dsm_raw)
    chm = np.clip(dsm_clean - dem_bare, 0.0, None)

    classification = true_class.copy()
    classification[outlier_mask] = 4

    veg_chm = chm[true_class == 1]
    summary: dict[str, Any] = {
        "grid_shape": (int(ny), int(nx)),
        "mean_canopy_height_m": round(float(veg_chm.mean()), 2) if veg_chm.size else 0.0,
        "max_canopy_height_m": round(float(veg_chm.max()), 2) if veg_chm.size else 0.0,
        "outlier_count_injected": int(n_outliers),
        "outlier_count_removed": int(outlier_mask.sum()),
        "building_area_fraction": round(float((classification == 2).mean()), 4),
        "vegetation_area_fraction": round(float((classification == 1).mean()), 4),
        "bridge_area_fraction": round(float((classification == 3).mean()), 4),
        "ground_area_fraction": round(float((classification == 0).mean()), 4),
    }

    return {
        "dem_bare": dem_bare,
        "dsm_raw": dsm_raw,
        "dsm_clean": dsm_clean,
        "chm": chm,
        "outlier_mask": outlier_mask,
        "classification": classification,
        "class_labels": {
            0: "Ground",
            1: "Vegetation Canopy",
            2: "Building",
            3: "Bridge Deck",
            4: "Noise Outlier",
        },
        "summary": summary,
    }


def compute_depression_ponding_volumes(
    dem_raw: np.ndarray,
    dem_filled: np.ndarray,
    cell_size_m: float = 30.0,
    min_depth_m: float = 0.15,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Identify topographic depressions and quantify potential stormwater ponding volumes.

    Parameters
    ----------
    dem_raw : np.ndarray
        Unconditioned raw elevation grid (meters).
    dem_filled : np.ndarray
        Hydrologically filled elevation grid (meters).
    cell_size_m : float, default=30.0
        Pixel spacing in meters.
    min_depth_m : float, default=0.15
        Minimum ponding depth threshold (meters) to retain as a depression cell.

    Returns
    -------
    tuple[np.ndarray, pd.DataFrame]
        2D ponding depth grid (``dem_filled - dem_raw``) and ranked DataFrame of
        connected depressions sorted descending by ``storage_volume_m3``.
    """
    raw = np.asarray(dem_raw, dtype=np.float64)
    filled = np.asarray(dem_filled, dtype=np.float64)
    if raw.shape != filled.shape:
        raise ValueError(f"DEM shapes must match: {raw.shape} vs {filled.shape}.")

    depth_grid = np.clip(filled - raw, 0.0, None)
    mask = depth_grid >= float(min_depth_m)

    structure = np.ones((3, 3), dtype=int)  # 8-connectivity
    labeled, n_features = ndimage.label(mask, structure=structure)
    cell_area_m2 = float(cell_size_m) ** 2

    rows: list[dict[str, Any]] = []
    for dep_id in range(1, n_features + 1):
        comp = labeled == dep_id
        depths = depth_grid[comp]
        px_count = int(comp.sum())
        area_m2 = px_count * cell_area_m2
        max_d = float(depths.max())
        mean_d = float(depths.mean())
        vol_m3 = float(depths.sum() * cell_area_m2)
        rr, cc = np.where(comp)

        if vol_m3 >= 50_000.0 or max_d >= 1.5:
            tier = "High"
        elif vol_m3 >= 10_000.0 or max_d >= 0.75:
            tier = "Moderate"
        else:
            tier = "Low"

        rows.append(
            {
                "depression_id": int(dep_id),
                "pixel_count": px_count,
                "area_m2": round(area_m2, 1),
                "max_depth_m": round(max_d, 3),
                "mean_depth_m": round(mean_d, 3),
                "storage_volume_m3": round(vol_m3, 1),
                "centroid_row": round(float(rr.mean()), 1),
                "centroid_col": round(float(cc.mean()), 1),
                "risk_tier": tier,
            }
        )

    columns = [
        "depression_id",
        "pixel_count",
        "area_m2",
        "max_depth_m",
        "mean_depth_m",
        "storage_volume_m3",
        "centroid_row",
        "centroid_col",
        "risk_tier",
    ]
    df = pd.DataFrame(rows, columns=columns)
    if not df.empty:
        df = df.sort_values("storage_volume_m3", ascending=False).reset_index(drop=True)
    return depth_grid, df


__all__ = [
    "delineate_watershed_pipeline",
    "classify_lidar_surfaces",
    "compute_depression_ponding_volumes",
]
