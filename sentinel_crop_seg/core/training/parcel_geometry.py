"""Physical-parcel erosion and rasterized ownership."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd

from pyproj import CRS
from rasterio.features import rasterize
from rasterio.transform import from_origin

from sentinel_crop_seg.core.training.boundary_ignore import (
    validate_boundary_ignore_px,
)
from sentinel_crop_seg.core.utils.class_palette import IGNORE_LABEL

PIXEL_SIZE_M = 10.0
DEPTHS = (0, 1, 2, 3)
FID_RASTER_DTYPE = "int32"
FID_RASTER_MAX = np.iinfo(np.int32).max

def erosion_depths(max_depth_px: int = 3) -> tuple[int, ...]:
    """Contiguous cumulative depths, bounded by the public integer validator."""
    maximum = validate_boundary_ignore_px(max_depth_px)
    if maximum < 3:
        raise ValueError("A parcel-boundary cache must cover at least depths 0,1,2,3")
    return tuple(range(maximum + 1))


def _is_metre_projected(epsg: int) -> None:
    crs = CRS.from_epsg(int(epsg))
    if not crs.is_projected:
        raise ValueError(f"Patch EPSG:{epsg} is not a projected CRS")
    units = {str(axis.unit_name).lower() for axis in crs.axis_info if axis.unit_name}
    if not any(unit in {"metre", "meter", "metres", "meters"} for unit in units):
        raise ValueError(f"Patch EPSG:{epsg} does not have metre units: {sorted(units)}")


def _patch_transform(row: pd.Series, shape: tuple[int, int]):
    height, width = shape
    minx, miny, maxx, maxy = (float(row[name]) for name in ("bbox_minx", "bbox_miny", "bbox_maxx", "bbox_maxy"))
    pixel_x = (maxx - minx) / width
    pixel_y = (maxy - miny) / height
    if not (np.isclose(pixel_x, PIXEL_SIZE_M) and np.isclose(pixel_y, PIXEL_SIZE_M)):
        raise ValueError(
            f"{row.dataset}/{row.sample_id}: expected {PIXEL_SIZE_M:g} m pixels, "
            f"got {pixel_x:g} x {pixel_y:g}"
        )
    return from_origin(minx, maxy, pixel_x, pixel_y)


def attach_eroded_geometry(
    frame: gpd.GeoDataFrame, *, depths: tuple[int, ...] = DEPTHS,
) -> gpd.GeoDataFrame:
    """Buffer every parcel inward by 10/20/30 m, independently, once per group.

    Each physical polygon is eroded on its own, before any rasterization: this
    is parcel-geometry erosion, never semantic-class raster erosion, so two
    adjacent parcels of the same class keep an erosion gap at their shared
    boundary.
    """
    result = frame.copy()
    for depth in depths[1:]:
        field = f"_eroded_{depth}px"
        if result.empty:
            result[field] = gpd.GeoSeries([], crs=result.crs)
        else:
            result[field] = result.geometry.buffer(-float(depth) * PIXEL_SIZE_M)
    return result


def _burn_fids(
    geometries: Sequence[Any], fids: Sequence[int], *, transform, shape: tuple[int, int],
) -> tuple[np.ndarray, dict[int, bool]]:
    """Burn ``fid + 1`` in source order; zero stays reserved for background."""
    shapes: list[tuple[Any, int]] = []
    nonempty: dict[int, bool] = {}
    for fid, geom in zip(fids, geometries, strict=True):
        fid = int(fid)
        if fid + 1 > FID_RASTER_MAX:  # pragma: no cover - fails closed, never wraps
            raise ValueError(f"Source FID {fid} exceeds the {FID_RASTER_DTYPE} FID raster range")
        survives = bool(geom is not None and not geom.is_empty)
        nonempty[fid] = survives
        if survives:
            shapes.append((geom, fid + 1))
    if not shapes:
        return np.zeros(shape, dtype=FID_RASTER_DTYPE), nonempty
    raster = rasterize(
        shapes,
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype=FID_RASTER_DTYPE,
        all_touched=False,
    )
    return raster, nonempty


def rasterize_parcel_fids(
    frame: gpd.GeoDataFrame, *, transform, shape: tuple[int, int], depth_px: int,
) -> tuple[np.ndarray, dict[int, bool]]:
    """Rasterize independently buffered parcels, retaining source-order overwrite.

    ``depth_px == 0`` burns the original polygons.  A positive depth uses the
    precomputed eroded geometry column when present and otherwise buffers on
    the fly, so unit tests can call this directly on a plain frame.
    """
    depth_px = int(depth_px)
    if depth_px == 0:
        geometries = frame.geometry.to_numpy() if len(frame) else np.empty(0, dtype=object)
    elif f"_eroded_{depth_px}px" in frame.columns:
        geometries = frame[f"_eroded_{depth_px}px"].to_numpy()
    elif len(frame):
        geometries = frame.geometry.buffer(-float(depth_px) * PIXEL_SIZE_M).to_numpy()
    else:
        geometries = np.empty(0, dtype=object)
    fids = frame.index.to_numpy() if len(frame) else np.empty(0, dtype=np.int64)
    return _burn_fids(geometries, fids, transform=transform, shape=shape)


def survival_depth_from_parcels(
    frame: gpd.GeoDataFrame, *, transform, shape: tuple[int, int],
    max_depth_px: int = 3,
) -> tuple[np.ndarray, np.ndarray, dict[int, dict[int, bool]]]:
    """Return one 0..3 survival-depth raster and the unbuffered FID raster.

    A pixel survives depth ``k`` only when the SAME FID that produced it before
    erosion still produces it after independent ``k * 10`` m buffering.  That
    same-parcel identity test is what stops an overlapping lower parcel,
    exposed by an eroded neighbour, from inheriting supervision that belonged
    to the original top parcel.

    Because inward buffering can only shrink a polygon and the burn order is
    fixed, the per-depth "still the same FID" sets must be nested.  That is an
    invariant of the construction, so it is checked rather than assumed.
    """
    depths = erosion_depths(max_depth_px)
    baseline, states = rasterize_parcel_fids(frame, transform=transform, shape=shape, depth_px=0)
    labelled = baseline != 0
    nonempty_by_depth: dict[int, dict[int, bool]] = {0: states}
    retained: dict[int, np.ndarray] = {}
    for depth in depths[1:]:
        eroded, states = rasterize_parcel_fids(frame, transform=transform, shape=shape, depth_px=depth)
        retained[depth] = labelled & (baseline == eroded)
        nonempty_by_depth[depth] = states
    for depth in depths[2:]:
        escaped = int(np.count_nonzero(retained[depth] & ~retained[depth - 1]))
        if escaped:
            raise ValueError(
                "Parcel survival is not nested across erosion depths: "
                f"{escaped} pixel(s) survive {depth * 10:g} m but not {(depth - 1) * 10:g} m"
            )
    depth_raster = np.zeros(shape, dtype=np.uint8)
    for depth in depths[1:]:
        depth_raster += retained[depth].astype(np.uint8)
    return depth_raster, baseline, nonempty_by_depth


def _supervised_pixels(
    fid_raster: np.ndarray, resolved_mask: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Return the supervised-label mask and how much of it no parcel explains."""
    if fid_raster.shape != resolved_mask.shape:
        raise ValueError("FID raster and resolved mask shapes differ")
    valid_label = (resolved_mask > 0) & (resolved_mask != IGNORE_LABEL)
    return valid_label, int(np.count_nonzero(valid_label & (fid_raster == 0)))


@dataclass(frozen=True)
class UnrecoverableOwnership:
    """Labelled pixels that no source parcel covers, in one patch.

    These have no physical parcel, so they have no core-versus-boundary status
    at ANY erosion depth.  They are therefore accounted for separately from the
    pixels the 10/20/30 m erosion removes, and never attributed to a parcel.
    """

    rows: np.ndarray
    cols: np.ndarray
    class_counts: dict[int, int]

    @property
    def pixels(self) -> int:
        return int(self.rows.size)

    def indices(self) -> np.ndarray:
        return np.stack((self.rows, self.cols), axis=1).astype(np.int32, copy=False)


def unrecoverable_ownership(
    fid_raster: np.ndarray, resolved_mask: np.ndarray,
) -> UnrecoverableOwnership:
    """Locate and classify the labelled pixels with no owning source parcel."""
    valid_label, unexplained = _supervised_pixels(fid_raster, resolved_mask)
    selected = valid_label & (fid_raster == 0)
    rows, cols = np.nonzero(selected)
    classes, counts = (
        np.unique(resolved_mask[selected], return_counts=True)
        if unexplained else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    )
    return UnrecoverableOwnership(
        rows=rows.astype(np.int32, copy=False),
        cols=cols.astype(np.int32, copy=False),
        class_counts={int(class_id): int(count) for class_id, count in zip(classes, counts, strict=True)},
    )
