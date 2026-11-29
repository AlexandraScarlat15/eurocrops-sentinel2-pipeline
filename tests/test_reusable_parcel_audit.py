"""Tests for the public parcel audit contract; no EuroCrops files required."""
from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

from sentinel_crop_seg.core.auditing.parcel_audit import (
    attach_geometry, parcel_observations, write_parcel_audit,
)


def inputs():
    manifest = pd.DataFrame([
        {"dataset": "custom", "sample_id": "a", "cohort": "region1",
         "split": "train", "acquisition_date": "2023-05-01"},
        {"dataset": "custom", "sample_id": "b", "cohort": "region1",
         "split": "val", "acquisition_date": "2023-05-01"},
        {"dataset": "custom", "sample_id": "c", "cohort": "region1",
         "split": "train", "acquisition_date": "2023-06-15"},
        {"dataset": "custom", "sample_id": "d", "cohort": "region1",
         "split": "test", "acquisition_date": "2023-07-01"},
    ])
    links = pd.DataFrame([
        {"cohort": "region1", "parcel_key": "p1", "dataset": "custom",
         "sample_id": "a", "class_id": 1,
         "pixels_0px": 12, "pixels_1px": 4, "pixels_2px": 0},
        {"cohort": "region1", "parcel_key": "p1", "dataset": "custom",
         "sample_id": "b", "class_id": 1,
         "pixels_0px": 12, "pixels_1px": 3, "pixels_2px": 0},
        {"cohort": "region1", "parcel_key": "p1", "dataset": "custom",
         "sample_id": "c", "class_id": 2,
         "pixels_0px": 12, "pixels_1px": 2, "pixels_2px": 0},
        {"cohort": "region1", "parcel_key": "p2", "dataset": "custom",
         "sample_id": "a", "class_id": 3,
         "pixels_0px": 7, "pixels_1px": 0, "pixels_2px": 0},
    ])
    return manifest, links


def test_temporal_eligibility_counts_dates_not_repeated_patches():
    manifest, links = inputs()
    original = manifest.copy(deep=True)
    parcels, observations = parcel_observations(
        manifest, links, min_acquisitions=2,
    )
    p1 = parcels.set_index("parcel_key").loc["p1"]
    p2 = parcels.set_index("parcel_key").loc["p2"]
    assert p1["n_patch_observations"] == 3
    assert p1["n_acquisitions"] == 2
    assert bool(p1["eligible_for_temporal_review"])
    assert not bool(p2["eligible_for_temporal_review"])
    assert p1["n_observed_classes"] == 2
    assert p1["pixels_0px"] == 36 and p1["pixels_1px"] == 9
    assert bool(p1["survives_1px"]) and not bool(p1["survives_2px"])
    assert not bool(p2["survives_1px"])
    assert len(observations) == 4
    assert manifest.equals(original)


def test_bad_links_and_dates_fail_closed():
    manifest, links = inputs()
    missing = links.copy()
    missing.loc[1, "sample_id"] = "missing"
    with pytest.raises(ValueError, match="absent"):
        parcel_observations(manifest, missing)
    with pytest.raises(ValueError, match="Duplicate sample-to-parcel"):
        parcel_observations(manifest, pd.concat([links, links.iloc[[0]]]))
    with pytest.raises(ValueError, match="invalid calendar dates"):
        invalid = manifest.copy()
        invalid.loc[0, "acquisition_date"] = "2023-02-30"
        parcel_observations(invalid, links)
    with pytest.raises(ValueError, match="cannot exceed"):
        bad = links.copy()
        bad.loc[0, "pixels_1px"] = 100
        parcel_observations(manifest, bad)


def test_geometry_is_keyed_measured_and_does_not_repair_invalid():
    manifest, links = inputs()
    parcels, _ = parcel_observations(manifest, links)
    geometry = gpd.GeoDataFrame(
        [
            {"cohort": "region1", "parcel_key": "p1",
             "geometry": box(0, 0, 40, 20)},
            {"cohort": "region1", "parcel_key": "p2",
             "geometry": Polygon([(0, 0), (10, 10), (0, 10), (10, 0)])},
        ], crs="EPSG:3035",
    )
    result = attach_geometry(parcels, geometry, metric_crs="EPSG:3035")
    indexed = result.set_index("parcel_key")
    assert indexed.loc["p1", "area_ha"] == pytest.approx(0.08)
    assert indexed.loc["p1", "elongation_R"] == pytest.approx(2)
    assert 0 < indexed.loc["p1", "compactness_C"] < 1
    assert not bool(indexed.loc["p2", "geometry_measured"])
    with pytest.raises(ValueError, match="projected"):
        attach_geometry(parcels, geometry, metric_crs="EPSG:4326")
    with pytest.raises(ValueError, match="unique"):
        attach_geometry(
            parcels, pd.concat([geometry, geometry.iloc[[0]]]),
            metric_crs="EPSG:3035",
        )


def test_cli_core_is_read_only_and_never_overwrites(tmp_path):
    manifest, links = inputs()
    source = tmp_path / "manifest.csv"
    link_file = tmp_path / "links.csv"
    manifest.to_csv(source, index=False)
    links.to_csv(link_file, index=False)
    original_bytes = source.read_bytes()
    dest = tmp_path / "audit"
    report = write_parcel_audit(
        source, link_file, dest, min_acquisitions=2
    )
    assert report["n_parcels"] == 2
    assert report["n_temporally_eligible_parcels"] == 1
    assert report["n_linked_patch_observations"] == 4
    assert (dest / "parcel_summary.csv").is_file()
    summary = pd.read_csv(dest / "parcel_class_summary.csv")
    assert summary.set_index("class_id")["n_parcel_class_associations"].to_dict() == {
        1: 1, 2: 1, 3: 1,
    }
    assert json.loads((dest / "audit.json").read_text())["min_acquisitions"] == 2
    assert source.read_bytes() == original_bytes
    with pytest.raises(FileExistsError, match="overwrite"):
        write_parcel_audit(source, link_file, dest)


def test_geometry_requires_explicit_metric_projection_before_writing(tmp_path):
    manifest, links = inputs()
    source = tmp_path / "manifest.csv"
    link_file = tmp_path / "links.csv"
    manifest.to_csv(source, index=False)
    links.to_csv(link_file, index=False)
    out = tmp_path / "result"
    with pytest.raises(ValueError, match="metric-crs"):
        write_parcel_audit(
            source, link_file, out, geometry_path=tmp_path / "example.gpkg"
        )
    assert not out.exists()
