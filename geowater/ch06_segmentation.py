"""Chapter 6: Foundation Models & Segmentation for Water Features.

Implements synthetic RGB+NIR aerial water-feature generation, prompt-conditioned
segmentation (with optional ``samgeo`` LangSAM hook and deterministic offline
spectral/morphological fallback), GIS polygon topology cleaning, and pixel +
boundary + missed-pond audit metrics.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import shapes
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import Polygon, shape

try:
    from samgeo.text_sam import LangSAM  # type: ignore[import-untyped]

    _HAS_SAMGEO = True
except ImportError:
    LangSAM = None
    _HAS_SAMGEO = False


def make_synthetic_aerial_water_scene(
    nx: int = 128,
    ny: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a synthetic RGB+NIR aerial orthophoto with water features and decoys.

    The scene contains 4 stormwater detention ponds, 1 meandering open channel,
    1 shadow artifact (low RGB, moderate-low NIR), and 1 dark asphalt parking lot
    (low brightness across RGB+NIR). Ground-truth binary masks and feature IDs are
    included for validation and QA/QC auditing.

    Parameters
    ----------
    nx : int, default=128
        Image width in pixels.
    ny : int, default=128
        Image height in pixels.
    seed : int, default=42
        Random seed for deterministic texture and sensor noise.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:
        - ``red``, ``green``, ``blue``, ``nir``: float32 arrays in ``[0, 1]``
        - ``rgb``: ``(ny, nx, 3)`` uint8 RGB composite
        - ``ndwi``: float32 McFeeters NDWI ``(G - NIR) / (G + NIR + eps)``
        - ``gt_mask``: bool array of all true water features (ponds + channel)
        - ``gt_ponds_mask``: bool array of the 4 detention ponds
        - ``gt_channel_mask``: bool array of the meandering open channel
        - ``shadow_mask``: bool array of the shadow artifact
        - ``asphalt_mask``: bool array of the dark asphalt parking lot
        - ``feature_ids``: int32 label map (0=background, 1-4=ponds, 5=channel)
        - ``feature_table``: DataFrame describing each water feature and decoy
        - ``pixel_size_m``: float pixel resolution (0.5 m)
        - ``crs``: projected CRS string (``"EPSG:5070"``)
        - ``transform``: affine transform for raster-to-vector conversion
    """
    rng = np.random.default_rng(seed)
    pixel_size_m = 0.5
    crs = "EPSG:5070"
    transform = from_origin(500000.0, 1750000.0, pixel_size_m, pixel_size_m)

    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    xn = xx / max(nx - 1, 1)
    yn = yy / max(ny - 1, 1)

    # Background vegetated urban-suburban grass/soil matrix
    red = 0.24 + 0.05 * np.sin(6.0 * xn) + rng.normal(0.0, 0.015, (ny, nx))
    green = 0.34 + 0.04 * np.cos(5.0 * yn) + rng.normal(0.0, 0.015, (ny, nx))
    blue = 0.19 + 0.03 * np.sin(4.0 * (xn + yn)) + rng.normal(0.0, 0.012, (ny, nx))
    nir = 0.56 + 0.06 * np.cos(5.0 * xn - 3.0 * yn) + rng.normal(0.0, 0.020, (ny, nx))

    feature_ids = np.zeros((ny, nx), dtype=np.int32)
    gt_ponds = np.zeros((ny, nx), dtype=bool)
    records: list[dict[str, Any]] = []

    # 4 stormwater detention ponds (varied sizes and mild turbidity)
    pond_specs = [
        (1, "Pond-1 North Detention", 0.22, 0.22, 0.095, 0.072, 0.2),
        (2, "Pond-2 West Forebay", 0.24, 0.72, 0.085, 0.068, -0.35),
        (3, "Pond-3 East Basin", 0.78, 0.26, 0.105, 0.078, 0.1),
        (4, "Pond-4 South Retention", 0.76, 0.74, 0.082, 0.066, -0.15),
    ]
    for fid, name, cx, cy, rx, ry, ang in pond_specs:
        dx = xn - cx
        dy = yn - cy
        xr = dx * np.cos(ang) + dy * np.sin(ang)
        yr = -dx * np.sin(ang) + dy * np.cos(ang)
        dist = (xr / rx) ** 2 + (yr / ry) ** 2
        pond_mask = dist <= 1.0
        # Shallow rim edge mixes slightly more soil/vegetation reflectance
        edge_factor = np.clip((dist - 0.65) / 0.35, 0.0, 1.0)
        red = np.where(pond_mask, 0.08 + 0.04 * edge_factor + rng.normal(0.0, 0.008, (ny, nx)), red)
        green = np.where(pond_mask, 0.19 + 0.05 * edge_factor + rng.normal(0.0, 0.009, (ny, nx)), green)
        blue = np.where(pond_mask, 0.26 + 0.03 * edge_factor + rng.normal(0.0, 0.009, (ny, nx)), blue)
        nir = np.where(pond_mask, 0.055 + 0.03 * edge_factor + rng.normal(0.0, 0.007, (ny, nx)), nir)
        gt_ponds |= pond_mask
        feature_ids[pond_mask] = fid
        records.append(
            {
                "feature_id": fid,
                "name": name,
                "feature_type": "detention_pond",
                "area_px": int(pond_mask.sum()),
                "area_m2": round(float(pond_mask.sum()) * pixel_size_m**2, 1),
            }
        )

    # 1 meandering open channel crossing north-to-south near center
    channel_center_x = 0.50 + 0.075 * np.sin(2.5 * np.pi * yn)
    half_width = 0.028 + 0.004 * np.cos(4.0 * np.pi * yn)
    gt_channel = np.abs(xn - channel_center_x) <= half_width
    gt_channel &= ~gt_ponds
    red = np.where(gt_channel, 0.095 + rng.normal(0.0, 0.008, (ny, nx)), red)
    green = np.where(gt_channel, 0.21 + rng.normal(0.0, 0.009, (ny, nx)), green)
    blue = np.where(gt_channel, 0.24 + rng.normal(0.0, 0.009, (ny, nx)), blue)
    nir = np.where(gt_channel, 0.065 + rng.normal(0.0, 0.007, (ny, nx)), nir)
    feature_ids[gt_channel] = 5
    records.append(
        {
            "feature_id": 5,
            "name": "Channel-1 Mill Creek",
            "feature_type": "open_channel",
            "area_px": int(gt_channel.sum()),
            "area_m2": round(float(gt_channel.sum()) * pixel_size_m**2, 1),
        }
    )

    # Decoy 1: Shadow artifact (dark RGB, NIR still slightly above green so NDWI < 0)
    shadow_mask = (
        (xn >= 0.06) & (xn <= 0.19) & (yn >= 0.42) & (yn <= 0.56)
        & (~gt_ponds) & (~gt_channel)
    )
    red = np.where(shadow_mask, 0.06 + rng.normal(0.0, 0.006, (ny, nx)), red)
    green = np.where(shadow_mask, 0.09 + rng.normal(0.0, 0.006, (ny, nx)), green)
    blue = np.where(shadow_mask, 0.10 + rng.normal(0.0, 0.006, (ny, nx)), blue)
    nir = np.where(shadow_mask, 0.17 + rng.normal(0.0, 0.008, (ny, nx)), nir)
    records.append(
        {
            "feature_id": -1,
            "name": "Decoy-Shadow",
            "feature_type": "shadow_artifact",
            "area_px": int(shadow_mask.sum()),
            "area_m2": round(float(shadow_mask.sum()) * pixel_size_m**2, 1),
        }
    )

    # Decoy 2: Dark asphalt parking lot (uniformly low flat spectrum across RGB+NIR)
    asphalt_mask = (
        (xn >= 0.68) & (xn <= 0.92) & (yn >= 0.44) & (yn <= 0.59)
        & (~gt_ponds) & (~gt_channel)
    )
    red = np.where(asphalt_mask, 0.12 + rng.normal(0.0, 0.008, (ny, nx)), red)
    green = np.where(asphalt_mask, 0.125 + rng.normal(0.0, 0.008, (ny, nx)), green)
    blue = np.where(asphalt_mask, 0.13 + rng.normal(0.0, 0.008, (ny, nx)), blue)
    nir = np.where(asphalt_mask, 0.135 + rng.normal(0.0, 0.008, (ny, nx)), nir)
    records.append(
        {
            "feature_id": -2,
            "name": "Decoy-Asphalt Lot",
            "feature_type": "dark_asphalt",
            "area_px": int(asphalt_mask.sum()),
            "area_m2": round(float(asphalt_mask.sum()) * pixel_size_m**2, 1),
        }
    )

    red = np.clip(red, 0.001, 1.0).astype(np.float32)
    green = np.clip(green, 0.001, 1.0).astype(np.float32)
    blue = np.clip(blue, 0.001, 1.0).astype(np.float32)
    nir = np.clip(nir, 0.001, 1.0).astype(np.float32)

    ndwi = ((green - nir) / (green + nir + 1e-6)).astype(np.float32)
    rgb = np.stack([red, green, blue], axis=-1)
    rgb_u8 = np.clip(rgb * 255.0 * 1.4, 0, 255).astype(np.uint8)
    gt_mask = gt_ponds | gt_channel

    return {
        "red": red,
        "green": green,
        "blue": blue,
        "nir": nir,
        "rgb": rgb_u8,
        "ndwi": ndwi,
        "gt_mask": gt_mask,
        "gt_ponds_mask": gt_ponds,
        "gt_channel_mask": gt_channel,
        "shadow_mask": shadow_mask,
        "asphalt_mask": asphalt_mask,
        "feature_ids": feature_ids,
        "feature_table": pd.DataFrame(records),
        "pixel_size_m": pixel_size_m,
        "crs": crs,
        "transform": transform,
    }


def _component_shape_metrics(comp_mask: np.ndarray) -> dict[str, float]:
    """Compute area, perimeter, compactness, and bounding-box elongation of a binary component."""
    area = float(comp_mask.sum())
    if area == 0.0:
        return {"area": 0.0, "perimeter": 0.0, "compactness": 0.0, "elongation": 1.0}
    eroded = ndimage.binary_erosion(comp_mask)
    boundary = comp_mask & ~eroded
    perimeter = max(float(boundary.sum()), 1.0)
    compactness = float(4.0 * np.pi * area / (perimeter**2))

    ys, xs = np.where(comp_mask)
    h = float(ys.max() - ys.min() + 1)
    w = float(xs.max() - xs.min() + 1)
    elongation = max(h, w) / max(min(h, w), 1.0)
    # Use covariance-axis ratio for curved channels
    if len(xs) > 3:
        coords = np.column_stack([xs - xs.mean(), ys - ys.mean()])
        eigvals = np.linalg.eigvalsh(np.cov(coords.T))
        eig_ratio = float(np.sqrt(max(eigvals[-1], 1e-6) / max(eigvals[0], 1e-6)))
    else:
        eig_ratio = elongation
    return {
        "area": area,
        "perimeter": perimeter,
        "compactness": compactness,
        "elongation": max(elongation, eig_ratio),
    }


def prompted_water_segmentation(
    prompt: str = "detention pond",
    image_path: str | None = None,
    scene: dict[str, Any] | None = None,
    box_threshold: float = 0.35,
    min_area_px: int = 25,
) -> dict[str, Any]:
    """Run text-prompted water-feature segmentation with offline spectral fallback.

    When ``image_path`` is supplied and ``samgeo`` (LangSAM) is installed, invokes
    the LangSAM foundation-model wrapper. Otherwise performs deterministic
    prompt-conditioned spectral (NDWI + blue/red contrast) and morphological
    segmentation on ``scene``.

    Parameters
    ----------
    prompt : str, default="detention pond"
        Natural-language prompt such as ``"detention pond"``, ``"open channel"``,
        ``"reservoir"``, or ``"all water features"``.
    image_path : str or None, default=None
        Optional GeoTIFF/orthophoto file path for ``samgeo`` LangSAM inference.
    scene : dict[str, Any] or None, default=None
        Scene dictionary from :func:`make_synthetic_aerial_water_scene`. Generated
        automatically when omitted.
    box_threshold : float, default=0.35
        Minimum spectral/model confidence threshold in ``[0, 1]``.
    min_area_px : int, default=25
        Minimum connected-component area in pixels.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``mask``, ``confidence``, ``mode`` (``"samgeo"`` or
        ``"offline_demo"``), ``prompt``, ``object_count``, ``boxes``,
        ``box_threshold``, ``min_area_px``, and ``ndwi``.
    """
    if image_path is not None and _HAS_SAMGEO:
        sam = LangSAM()
        sam.predict(image_path, prompt, box_threshold=box_threshold, text_threshold=0.25)
        raw_mask = np.asarray(getattr(sam, "prediction", np.zeros((1, 1))), dtype=bool)
        labeled, n_obj = ndimage.label(raw_mask)
        final_mask = np.zeros_like(raw_mask, dtype=bool)
        boxes: list[tuple[int, int, int, int]] = []
        for idx in range(1, n_obj + 1):
            comp = labeled == idx
            if int(comp.sum()) >= min_area_px:
                final_mask |= comp
                ys, xs = np.where(comp)
                boxes.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
        return {
            "mask": final_mask,
            "confidence": final_mask.astype(np.float32),
            "mode": "samgeo",
            "prompt": prompt,
            "object_count": len(boxes),
            "boxes": boxes,
            "box_threshold": float(box_threshold),
            "min_area_px": int(min_area_px),
            "ndwi": None,
        }

    if scene is None:
        scene = make_synthetic_aerial_water_scene()

    red = scene["red"]
    green = scene["green"]
    blue = scene["blue"]
    nir = scene["nir"]
    ndwi = (green - nir) / (green + nir + 1e-6)

    # Water exhibits positive NDWI and stronger blue/green than red (rejects shadows & asphalt)
    ndwi_score = np.clip((ndwi + 0.05) / 0.55, 0.0, 1.0)
    blue_red_score = np.clip((blue - red) / 0.16, 0.0, 1.0)
    nir_low_score = np.clip((0.16 - nir) / 0.12, 0.0, 1.0)
    water_conf = (0.50 * ndwi_score + 0.30 * blue_red_score + 0.20 * nir_low_score).astype(np.float32)

    raw_water = (water_conf >= box_threshold) & (ndwi > 0.12)
    raw_water = ndimage.binary_opening(raw_water, structure=np.ones((2, 2)))
    labeled, n_raw = ndimage.label(raw_water)

    prompt_l = prompt.strip().lower()
    want_ponds = any(k in prompt_l for k in ("pond", "basin", "detention", "retention", "forebay"))
    want_channel = any(k in prompt_l for k in ("channel", "stream", "creek", "river", "canal", "ditch"))
    want_reservoir = any(k in prompt_l for k in ("reservoir", "lake"))
    want_all = (
        "all" in prompt_l
        or (not want_ponds and not want_channel and not want_reservoir)
    )

    final_mask = np.zeros_like(raw_water, dtype=bool)
    shape_conf = np.zeros_like(water_conf, dtype=np.float32)
    boxes = []

    for idx in range(1, n_raw + 1):
        comp = labeled == idx
        if int(comp.sum()) < min_area_px:
            continue
        metrics = _component_shape_metrics(comp)
        is_compact = metrics["compactness"] >= 0.42 and metrics["elongation"] < 2.8
        is_elongated = metrics["elongation"] >= 2.8 or metrics["compactness"] < 0.38

        keep = False
        shape_weight = 1.0
        if want_all:
            keep = True
        elif want_ponds and not want_channel:
            keep = is_compact
            shape_weight = 1.0 if is_compact else 0.2
        elif want_channel and not want_ponds:
            keep = is_elongated
            shape_weight = 1.0 if is_elongated else 0.2
        elif want_reservoir:
            keep = is_compact and metrics["area"] >= 350.0
            shape_weight = 1.0 if keep else 0.35
        else:
            keep = True

        if keep:
            final_mask |= comp
            shape_conf[comp] = np.clip(water_conf[comp] * shape_weight, 0.0, 1.0)
            ys, xs = np.where(comp)
            boxes.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))

    # Retain low residual spectral confidence outside kept objects for visualization
    confidence = np.where(final_mask, shape_conf, water_conf * 0.25).astype(np.float32)

    return {
        "mask": final_mask,
        "confidence": confidence,
        "mode": "offline_demo",
        "prompt": prompt,
        "object_count": len(boxes),
        "boxes": boxes,
        "box_threshold": float(box_threshold),
        "min_area_px": int(min_area_px),
        "ndwi": ndwi.astype(np.float32),
    }


def _count_vertices(geom: Any) -> int:
    """Count total vertices across exterior and interior rings of a Polygon."""
    if geom is None or geom.is_empty:
        return 0
    if geom.geom_type == "Polygon":
        total = len(geom.exterior.coords)
        for ring in geom.interiors:
            total += len(ring.coords)
        return total
    if geom.geom_type == "MultiPolygon":
        return sum(_count_vertices(part) for part in geom.geoms)
    return 0


def clean_water_polygons(
    mask: np.ndarray,
    pixel_size_m: float = 0.5,
    min_area_m2: float = 50.0,
    simplify_tol_m: float = 1.0,
    crs: str = "EPSG:5070",
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Vectorize and topologically clean a binary water segmentation mask.

    Uses ``rasterio.features.shapes`` and Shapely to remove slivers below
    ``min_area_m2``, fill tiny interior holes, repair invalid geometry with
    ``buffer(0)``, and apply Douglas-Peucker simplification.

    Parameters
    ----------
    mask : np.ndarray
        2D binary water mask.
    pixel_size_m : float, default=0.5
        Ground sample distance in meters.
    min_area_m2 : float, default=50.0
        Minimum polygon area threshold to retain in square meters.
    simplify_tol_m : float, default=1.0
        Douglas-Peucker simplification tolerance in meters.
    crs : str, default="EPSG:5070"
        Projected CRS for output GeoDataFrame.

    Returns
    -------
    tuple[gpd.GeoDataFrame, dict[str, Any]]
        ``(cleaned_gdf, qa_stats)`` containing cleaned polygon features and
        topology QA statistics.
    """
    bin_mask = np.asarray(mask, dtype=np.uint8)
    transform = from_origin(500000.0, 1750000.0, pixel_size_m, pixel_size_m)

    raw_geoms = [
        shape(geom)
        for geom, val in shapes(bin_mask, mask=bin_mask == 1, transform=transform)
        if val == 1
    ]
    raw_count = len(raw_geoms)
    raw_vertices = sum(_count_vertices(g) for g in raw_geoms)

    hole_area_thresh = max(min_area_m2 * 0.5, 10.0 * pixel_size_m**2)
    holes_filled = 0
    removed_slivers = 0
    cleaned_rows: list[dict[str, Any]] = []
    cleaned_vertices = 0

    fid = 1
    for geom in raw_geoms:
        repaired = geom.buffer(0)
        if repaired.is_empty:
            removed_slivers += 1
            continue
        if repaired.area < min_area_m2:
            removed_slivers += 1
            continue

        # Fill small interior holes
        if repaired.geom_type == "Polygon" and repaired.interiors:
            kept_holes = []
            for ring in repaired.interiors:
                if Polygon(ring).area >= hole_area_thresh:
                    kept_holes.append(ring)
                else:
                    holes_filled += 1
            repaired = Polygon(repaired.exterior, kept_holes).buffer(0)

        simplified = repaired.simplify(simplify_tol_m, preserve_topology=True).buffer(0)
        if simplified.is_empty or simplified.area < min_area_m2:
            removed_slivers += 1
            continue

        verts = _count_vertices(simplified)
        cleaned_vertices += verts
        area_m2 = float(simplified.area)
        perim_m = float(simplified.length)
        compactness = float(4.0 * np.pi * area_m2 / max(perim_m**2, 1e-6))

        cleaned_rows.append(
            {
                "feature_id": fid,
                "area_m2": round(area_m2, 2),
                "perimeter_m": round(perim_m, 2),
                "compactness": round(compactness, 3),
                "vertices": verts,
                "is_valid": bool(simplified.is_valid),
                "geometry": simplified,
            }
        )
        fid += 1

    if cleaned_rows:
        cleaned_gdf = gpd.GeoDataFrame(cleaned_rows, crs=crs)
        total_area_m2 = float(cleaned_gdf["area_m2"].sum())
        all_valid = bool(cleaned_gdf["is_valid"].all())
    else:
        cleaned_gdf = gpd.GeoDataFrame(
            columns=["feature_id", "area_m2", "perimeter_m", "compactness", "vertices", "is_valid", "geometry"],
            crs=crs,
        )
        total_area_m2 = 0.0
        all_valid = True

    vertex_reduction_pct = (
        100.0 * (raw_vertices - cleaned_vertices) / raw_vertices
        if raw_vertices > 0
        else 0.0
    )

    qa_stats: dict[str, Any] = {
        "raw_polygon_count": raw_count,
        "cleaned_polygon_count": len(cleaned_gdf),
        "removed_slivers": removed_slivers,
        "raw_vertices": raw_vertices,
        "cleaned_vertices": cleaned_vertices,
        "vertex_reduction_pct": round(float(vertex_reduction_pct), 2),
        "holes_filled": holes_filled,
        "total_area_m2": round(total_area_m2, 2),
        "all_valid": all_valid,
        "crs": crs,
    }
    return cleaned_gdf, qa_stats


def evaluate_segmentation_masks(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    feature_ids: np.ndarray | None = None,
    pond_recall_threshold: float = 0.50,
    boundary_tol_px: int = 1,
) -> dict[str, Any]:
    """Evaluate predicted vs. ground-truth binary segmentation masks.

    Computes pixel-level Precision, Recall, F1/Dice, IoU (Jaccard), confusion
    counts (TP, FP, FN, TN), perimeter-based Boundary-F1 via
    ``scipy.ndimage.binary_erosion``, and a per-object missed-pond audit flag.

    Parameters
    ----------
    pred_mask : np.ndarray
        Predicted binary mask.
    gt_mask : np.ndarray
        Ground-truth binary mask.
    feature_ids : np.ndarray or None, default=None
        Optional integer label map of ground-truth objects for object-level
        missed-pond auditing. When omitted, connected components of ``gt_mask``
        are audited instead.
    pond_recall_threshold : float, default=0.50
        Object recall below which an object triggers ``missed_pond_audit_flag``.
    boundary_tol_px : int, default=1
        Pixel dilation tolerance for Boundary-F1 matching.

    Returns
    -------
    dict[str, Any]
        Validation metrics, confusion matrix counts, Boundary-F1 details, and
        missed-pond audit summary.
    """
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shapes must match, got {pred.shape} vs {gt.shape}.")

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_dice = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    iou_jaccard = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    # Perimeter extraction using binary erosion
    pred_b = pred & ~ndimage.binary_erosion(pred)
    gt_b = gt & ~ndimage.binary_erosion(gt)
    if boundary_tol_px > 0:
        struct = ndimage.generate_binary_structure(2, 1)
        gt_b_dil = ndimage.binary_dilation(gt_b, structure=struct, iterations=boundary_tol_px)
        pred_b_dil = ndimage.binary_dilation(pred_b, structure=struct, iterations=boundary_tol_px)
    else:
        gt_b_dil = gt_b
        pred_b_dil = pred_b

    b_prec = float(np.logical_and(pred_b, gt_b_dil).sum()) / max(float(pred_b.sum()), 1.0)
    b_rec = float(np.logical_and(gt_b, pred_b_dil).sum()) / max(float(gt_b.sum()), 1.0)
    boundary_f1 = (2.0 * b_prec * b_rec) / (b_prec + b_rec) if (b_prec + b_rec) > 0 else 0.0

    # Object-level missed-pond audit
    if feature_ids is not None:
        labels = np.asarray(feature_ids, dtype=np.int32)
        obj_ids = [int(i) for i in np.unique(labels) if i > 0]
    else:
        labels, n_objs = ndimage.label(gt)
        obj_ids = list(range(1, n_objs + 1))

    per_object_recall: dict[int, float] = {}
    missed_feature_ids: list[int] = []
    for oid in obj_ids:
        obj_mask = labels == oid
        obj_area = int(obj_mask.sum())
        if obj_area == 0:
            continue
        obj_rec = float(np.logical_and(pred, obj_mask).sum()) / obj_area
        per_object_recall[oid] = round(obj_rec, 4)
        if obj_rec < pond_recall_threshold:
            missed_feature_ids.append(oid)

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_dice": round(float(f1_dice), 4),
        "iou_jaccard": round(float(iou_jaccard), 4),
        "boundary_precision": round(float(b_prec), 4),
        "boundary_recall": round(float(b_rec), 4),
        "boundary_f1": round(float(boundary_f1), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "missed_pond_audit_flag": bool(len(missed_feature_ids) > 0),
        "missed_feature_ids": missed_feature_ids,
        "per_object_recall": per_object_recall,
    }
