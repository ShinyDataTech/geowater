"""Chapter 2: Reproducible Environments & the OpenGeos Ecosystem.

Provides standardized STAC search specifications, Cloud-Optimized GeoTIFF (COG)
vs. legacy GeoTIFF I/O modeling, real COG and GeoParquet writers, and
deterministic environment reproducibility manifests.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin

_COLLECTION_SPECS: dict[str, dict[str, Any]] = {
    "sentinel-2-l2a": {
        "planetary_computer_url": "https://planetarycomputer.microsoft.com/api/stac/v1/search",
        "earth_search_url": "https://earth-search.aws.element84.com/v1/search",
        "is_optical": True,
        "band_aliases": {
            "blue": "B02",
            "green": "B03",
            "red": "B04",
            "rededge1": "B05",
            "rededge2": "B06",
            "nir": "B08",
            "swir1": "B11",
            "swir2": "B12",
            "scl": "SCL",
        },
        "notes": "10–20 m L2A surface reflectance; suitable for MNDWI, NDCI, and imperviousness.",
    },
    "sentinel-1-rtc": {
        "planetary_computer_url": "https://planetarycomputer.microsoft.com/api/stac/v1/search",
        "earth_search_url": "https://earth-search.aws.element84.com/v1/search",
        "is_optical": False,
        "band_aliases": {"vv": "vv", "vh": "vh"},
        "notes": "Radiometrically terrain-corrected C-band SAR backscatter; cloud-penetrating.",
    },
    "landsat-c2-l2": {
        "planetary_computer_url": "https://planetarycomputer.microsoft.com/api/stac/v1/search",
        "earth_search_url": "https://earth-search.aws.element84.com/v1/search",
        "is_optical": True,
        "band_aliases": {
            "blue": "blue",
            "green": "green",
            "red": "red",
            "nir": "nir08",
            "swir1": "swir16",
            "swir2": "swir22",
            "lwir": "lwir11",
            "qa": "qa_pixel",
        },
        "notes": "30 m USGS Collection 2 Level-2 surface reflectance & thermal archive.",
    },
    "cop-dem-glo-30": {
        "planetary_computer_url": "https://planetarycomputer.microsoft.com/api/stac/v1/search",
        "earth_search_url": "https://earth-search.aws.element84.com/v1/search",
        "is_optical": False,
        "band_aliases": {"elevation": "data"},
        "notes": "30 m global Copernicus DEM (COG) for watershed & slope screening.",
    },
    "naip": {
        "planetary_computer_url": "https://planetarycomputer.microsoft.com/api/stac/v1/search",
        "earth_search_url": "https://earth-search.aws.element84.com/v1/search",
        "is_optical": True,
        "band_aliases": {"red": "image", "green": "image", "blue": "image", "nir": "image"},
        "notes": "0.6 m US aerial imagery ideal for detention pond and parcel-level mapping.",
    },
}

_DEFAULT_REPRO_PACKAGES: list[str] = [
    "numpy",
    "pandas",
    "scipy",
    "geopandas",
    "shapely",
    "pyproj",
    "rasterio",
    "duckdb",
    "pyarrow",
    "scikit-learn",
    "torch",
    "networkx",
    "folium",
    "leafmap",
    "whitebox",
    "fastapi",
    "pydantic",
]


def build_stac_search_spec(
    bbox: tuple[float, float, float, float] | list[float],
    date_range: tuple[str, str] | str,
    collection: str = "sentinel-2-l2a",
    max_cloud_pct: float = 20.0,
) -> dict[str, Any]:
    """Build a standardized STAC API Item Search POST specification.

    Parameters
    ----------
    bbox : sequence of float
        Geographic bounding box ``[west, south, east, north]`` in EPSG:4326.
    date_range : tuple[str, str] or str
        ISO date interval as ``(start, end)`` or ``"start/end"``.
    collection : str, default="sentinel-2-l2a"
        Target STAC collection ID (e.g., ``"sentinel-2-l2a"``, ``"sentinel-1-rtc"``,
        ``"landsat-c2-l2"``, ``"cop-dem-glo-30"``, ``"naip"``).
    max_cloud_pct : float, default=20.0
        Maximum scene cloud cover percentage (applied to optical collections).

    Returns
    -------
    dict[str, Any]
        Dictionary containing primary/fallback search URLs, HTTP method,
        JSON POST ``payload``, ``band_aliases``, and collection metadata.
    """
    bbox_list = [float(v) for v in bbox]
    if len(bbox_list) != 4:
        raise ValueError("bbox must contain exactly 4 coordinates: [west, south, east, north].")
    if bbox_list[0] >= bbox_list[2] or bbox_list[1] >= bbox_list[3]:
        raise ValueError("bbox must satisfy west < east and south < north.")

    if isinstance(date_range, str):
        datetime_str = date_range.strip()
    else:
        if len(date_range) != 2:
            raise ValueError("date_range tuple must contain (start_date, end_date).")
        datetime_str = f"{str(date_range[0]).strip()}/{str(date_range[1]).strip()}"

    meta = _COLLECTION_SPECS.get(
        collection,
        {
            "planetary_computer_url": "https://planetarycomputer.microsoft.com/api/stac/v1/search",
            "earth_search_url": "https://earth-search.aws.element84.com/v1/search",
            "is_optical": "optical" in collection.lower() or "sentinel-2" in collection.lower(),
            "band_aliases": {},
            "notes": "Custom STAC collection specification.",
        },
    )

    payload: dict[str, Any] = {
        "collections": [collection],
        "bbox": bbox_list,
        "datetime": datetime_str,
        "limit": 25,
    }
    if meta["is_optical"]:
        payload["query"] = {
            "eo:cloud_cover": {"lte": float(np.clip(max_cloud_pct, 0.0, 100.0))}
        }

    return {
        "endpoint_url": meta["planetary_computer_url"],
        "fallback_endpoint_url": meta["earth_search_url"],
        "method": "POST",
        "headers": {"Content-Type": "application/json", "Accept": "application/geo+json"},
        "collection": collection,
        "payload": payload,
        "band_aliases": dict(meta["band_aliases"]),
        "is_optical": bool(meta["is_optical"]),
        "collection_notes": meta["notes"],
    }


def simulate_cog_vs_legacy_io(
    aoi_fractions: list[float] | np.ndarray | None = None,
    scene_size_mb: float = 480.0,
    tile_overhead_kb: float = 180.0,
) -> pd.DataFrame:
    """Model HTTP range-request I/O savings of a COG vs. legacy full-scene GeoTIFF.

    Assumes a 512x512 internal tiling scheme (484 nominal tiles for a standard
    10980x10980 Sentinel-2 10 m granule), a 64 KB IFD/header read, 50 Mbps
    sustained throughput (6.25 MB/s), and 45 ms RTT per HTTP range request.

    Parameters
    ----------
    aoi_fractions : sequence of float, optional
        Fractions of the full scene footprint requested (each in ``(0, 1]``).
        Defaults to ``[0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0]``.
    scene_size_mb : float, default=480.0
        Unclipped full-scene GeoTIFF size in MiB.
    tile_overhead_kb : float, default=180.0
        Average HTTP framing / partial-tile boundary overhang per fetched COG tile (KiB).

    Returns
    -------
    pd.DataFrame
        Comparison table across AOI fractions with bytes transferred, latency,
        savings percentage, and speedup factor.
    """
    if aoi_fractions is None:
        fracs = np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0], dtype=float)
    else:
        fracs = np.asarray(list(aoi_fractions), dtype=float)

    total_tiles = 22 * 22  # 484 tiles (512 px grid over ~10,980 px scene)
    header_mb = 0.064
    mb_per_sec = 6.25  # 50 Mbps effective throughput
    rtt_s = 0.045
    avg_tile_mb = float(scene_size_mb) / total_tiles
    overhead_mb_per_tile = float(tile_overhead_kb) / 1024.0

    rows = []
    for f in fracs:
        f_clip = float(np.clip(f, 1e-4, 1.0))
        # Boundary tile overhang adds partial tiles along AOI perimeter
        tiles_fetched = min(
            total_tiles,
            max(1, int(math.ceil(f_clip * total_tiles + (0.0 if f_clip >= 0.99 else 2.0 * math.sqrt(f_clip * total_tiles))))),
        )
        raw_cog_mb = header_mb + tiles_fetched * (avg_tile_mb + overhead_mb_per_tile)
        # Full-scene COG still cannot exceed scene + header + modest range overhead
        cog_mb = min(raw_cog_mb, float(scene_size_mb) * 1.06 + header_mb)
        legacy_mb = float(scene_size_mb)

        cog_latency_s = cog_mb / mb_per_sec + (tiles_fetched + 1) * rtt_s * 0.35  # multiplexed HTTP/2
        legacy_latency_s = legacy_mb / mb_per_sec + rtt_s
        bytes_saved_pct = 100.0 * (1.0 - cog_mb / legacy_mb)
        speedup = legacy_latency_s / max(cog_latency_s, 1e-6)

        rows.append(
            {
                "aoi_fraction": round(f_clip, 4),
                "aoi_pct": round(f_clip * 100.0, 2),
                "cog_tiles_fetched": int(tiles_fetched),
                "cog_mb": round(cog_mb, 2),
                "legacy_mb": round(legacy_mb, 2),
                "bytes_saved_pct": round(bytes_saved_pct, 1),
                "cog_latency_s": round(cog_latency_s, 2),
                "legacy_latency_s": round(legacy_latency_s, 2),
                "speedup_factor": round(speedup, 2),
            }
        )
    return pd.DataFrame(rows)


def convert_raster_to_cog(
    array: np.ndarray,
    out_path: str | Path,
    crs: str = "EPSG:5070",
    transform: Affine | None = None,
    nodata: float = -32768.0,
) -> dict[str, Any]:
    """Write a NumPy raster array to a tiled, DEFLATE-compressed GeoTIFF with overviews.

    Parameters
    ----------
    array : np.ndarray
        2D ``(height, width)`` or 3D ``(count, height, width)`` raster array.
    out_path : str or Path
        Destination GeoTIFF file path.
    crs : str, default="EPSG:5070"
        Coordinate reference system string.
    transform : rasterio.transform.Affine, optional
        Affine geotransform. If omitted, a default 30 m grid origin is used.
    nodata : float, default=-32768.0
        NoData sentinel value written to file metadata.

    Returns
    -------
    dict[str, Any]
        Metadata dictionary containing ``path``, ``size_bytes``, ``size_kb``,
        ``blocksize``, ``overviews``, ``crs``, ``shape``, ``dtype``, ``nodata``,
        and ``compression``.
    """
    arr = np.asarray(array)
    if arr.ndim == 2:
        data = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        data = arr
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}.")

    if data.dtype == np.float64:
        data = data.astype(np.float32)

    count, height, width = data.shape
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if transform is None:
        transform = from_origin(500_000.0, 1_750_000.0, 30.0, 30.0)

    # GeoTIFF tile block sizes must be multiples of 16 and <= raster dims when tiled
    use_tiled = height >= 16 and width >= 16
    block_y = min(256, max(16, (height // 16) * 16)) if use_tiled else height
    block_x = min(256, max(16, (width // 16) * 16)) if use_tiled else width
    predictor = 3 if np.issubdtype(data.dtype, np.floating) else 2

    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": str(data.dtype),
        "crs": crs,
        "transform": transform,
        "nodata": float(nodata) if np.issubdtype(data.dtype, np.floating) else int(nodata),
        "compress": "deflate",
        "predictor": predictor,
        "zlevel": 6,
        "tiled": use_tiled,
        "interleave": "band",
    }
    if use_tiled:
        profile["blockxsize"] = block_x
        profile["blockysize"] = block_y

    min_dim = min(height, width)
    overview_factors = [f for f in (2, 4, 8, 16) if min_dim // f >= 8]

    with rasterio.open(out_p, "w", **profile) as dst:
        dst.write(data)
        if overview_factors:
            dst.build_overviews(overview_factors, Resampling.average)
            dst.update_tags(ns="rio_overview", resampling="average")
        dst.update_tags(COG_PROFILE="TILED_DEFLATE_OVERVIEWS")

    with rasterio.open(out_p, "r") as src:
        blocksize = tuple(src.block_shapes[0])
        overviews = list(src.overviews(1))
        crs_out = str(src.crs)
        compression = src.compression.name if src.compression else None

    size_bytes = int(out_p.stat().st_size)
    return {
        "path": str(out_p.resolve()),
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 2),
        "blocksize": blocksize,
        "overviews": overviews,
        "crs": crs_out,
        "shape": tuple(data.shape),
        "dtype": str(data.dtype),
        "nodata": nodata,
        "compression": compression,
        "is_cog_like": bool(use_tiled and len(overviews) > 0),
    }


def export_geoparquet_with_metadata(
    gdf: gpd.GeoDataFrame,
    out_path: str | Path,
    layer_name: str = "rrwwa_layer",
) -> dict[str, Any]:
    """Export a GeoDataFrame to GeoParquet and return auditable file metadata.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Vector layer to serialize.
    out_path : str or Path
        Output ``.parquet`` file path.
    layer_name : str, default="rrwwa_layer"
        Logical layer name recorded in the returned metadata dictionary.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``path``, ``layer_name``, ``size_bytes``, ``size_kb``,
        ``row_count``, ``columns``, ``crs``, ``bounds``, and ``geometry_types``.
    """
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(out_p, index=False)

    size_bytes = int(out_p.stat().st_size)
    bounds = [round(float(v), 6) for v in gdf.total_bounds] if len(gdf) > 0 else [0.0, 0.0, 0.0, 0.0]
    geom_types = sorted({str(t) for t in gdf.geometry.geom_type.dropna().unique()}) if len(gdf) > 0 else []

    return {
        "path": str(out_p.resolve()),
        "layer_name": layer_name,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 2),
        "row_count": int(len(gdf)),
        "columns": [str(c) for c in gdf.columns],
        "crs": str(gdf.crs) if gdf.crs is not None else None,
        "bounds": bounds,
        "geometry_types": geom_types,
    }


def generate_repro_manifest(packages: list[str] | None = None) -> dict[str, Any]:
    """Capture live runtime and package versions for GeoAI audit reproducibility.

    Parameters
    ----------
    packages : list[str], optional
        Distribution package names to inspect via ``importlib.metadata``.
        Defaults to the core GeoWater / OpenGeos stack.

    Returns
    -------
    dict[str, Any]
        Manifest dict with Python version, OS platform, installed package
        versions, missing optional packages, UTC timestamp, and SHA-256 digest.
    """
    pkg_list = list(_DEFAULT_REPRO_PACKAGES if packages is None else packages)
    versions: dict[str, str] = {}
    missing: list[str] = []

    for pkg in pkg_list:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            missing.append(pkg)

    core_fingerprint = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": dict(sorted(versions.items())),
    }
    canonical = json.dumps(core_fingerprint, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": core_fingerprint["python_version"],
        "python_full": sys.version,
        "platform": core_fingerprint["platform"],
        "machine": core_fingerprint["machine"],
        "packages": versions,
        "optional_missing": missing,
        "manifest_sha256": digest,
    }


__all__ = [
    "build_stac_search_spec",
    "simulate_cog_vs_legacy_io",
    "convert_raster_to_cog",
    "export_geoparquet_with_metadata",
    "generate_repro_manifest",
]
