import geopandas as gpd
import numpy as np

from rasterio.transform import from_origin
from shapely.geometry import box

from sentinel_crop_seg.core.training.parcel_geometry import (
    survival_depth_from_parcels,
)


def test_physical_parcels_are_buffered_independently_before_rasterization():
    # Same-class neighbours still have an erosion gap at their shared parcel edge.
    parcels = gpd.GeoDataFrame({"EC_trans_n": ["maize", "maize"]},
        geometry=[box(0, 0, 30, 30), box(30, 0, 60, 30)], crs="EPSG:32633", index=[100, 101])
    survival, fid_raster, nonempty = survival_depth_from_parcels(
        parcels, transform=from_origin(0, 60, 10, 10), shape=(6, 6))
    assert np.any(fid_raster > 0)
    assert nonempty[1][100] and nonempty[1][101]
    assert np.all(survival[3:6, 2:4] == 0)


def test_patch_edge_is_not_artificial_but_a_real_polygon_edge_is_eroded():
    # The physical polygon extends outside the patch, so the left image edge is
    # not a polygon boundary and still retains supervised pixels after 10 m.
    parcel = gpd.GeoDataFrame({"EC_trans_n": ["maize"]}, geometry=[box(-20, -20, 80, 80)],
                               crs="EPSG:32633", index=[7])
    survival, _, _ = survival_depth_from_parcels(parcel, transform=from_origin(0, 60, 10, 10), shape=(6, 6))
    assert survival[2, 0] >= 1
