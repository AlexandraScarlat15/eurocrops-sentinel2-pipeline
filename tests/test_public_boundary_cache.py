import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from shapely.geometry import box

from sentinel_crop_seg.cli.build_parcel_boundary_cache import (
    build_cache,
)
from sentinel_crop_seg.core.training.parcel_boundary import (
    ParcelBoundaryCache,
)


@pytest.mark.parametrize(
    "crop, class_id, taxonomy_cohort",
    [
        ("winter wheat", 3, ""),
        ("FORAGE GRASS", 10, "AT_2021"),
    ],
)
def test_public_boundary_cache(
    tmp_path, crop, class_id, taxonomy_cohort
):
    vectors = tmp_path / "parcels.gpkg"

    gpd.GeoDataFrame(
        {"EC_trans_n": [crop]},
        geometry=[box(500000, 5000000, 500080, 5000080)],
        crs="EPSG:32632",
    ).to_file(vectors, driver="GPKG")

    registry = tmp_path / "sources.csv"

    pd.DataFrame([{
        "cohort": "example",
        "vector_path": vectors.name,
        "taxonomy_cohort": taxonomy_cohort,
    }]).to_csv(registry, index=False)

    mask = np.full((8, 8), class_id, dtype=np.uint8)
    np.save(tmp_path / "mask.npy", mask)

    manifest = tmp_path / "manifest.csv"

    pd.DataFrame([{
        "dataset": "example",
        "sample_id": "sample",
        "split": "train",
        "cohort": "example",
        "mask_path": "mask.npy",
        "epsg": 32632,
        "bbox_minx": 500000,
        "bbox_miny": 5000000,
        "bbox_maxx": 500080,
        "bbox_maxy": 5000080,
    }]).to_csv(manifest, index=False)

    output = tmp_path / "boundaries"

    result = build_cache(manifest, registry, output)

    assert len(result["records"]) == 1
    assert result["unrecoverable_ownership"]["pixels"] == 0

    cache = ParcelBoundaryCache.load(
        output / "cache_manifest.json",
        expected_training_manifest=manifest,
        expected_label_version="direct",
        required_depth_px=3,
    )

    depth = cache.load_survival_depth(
        dataset="example",
        sample_id="sample",
        shape=mask.shape,
    )

    assert np.count_nonzero(depth >= 1) == 36
    assert np.count_nonzero(depth >= 2) == 16
    assert np.count_nonzero(depth >= 3) == 4

    audit = pd.read_csv(output / "erosion_retention.csv")

    assert audit["erosion_px"].tolist() == [0, 1, 2, 3]
    assert audit["retained_pixels"].tolist() == [64, 36, 16, 4]
    assert audit["pixels_removed_by_erosion"].tolist() == [0, 28, 48, 60]
    assert audit["retained_parcels"].tolist() == [1, 1, 1, 1]
    assert audit["unowned_pixels"].sum() == 0


    assert np.array_equal(np.load(tmp_path / "mask.npy"), mask)

    with pytest.raises(FileExistsError):
        build_cache(manifest, registry, output)

    rows = pd.read_csv(manifest)
    duplicate = rows.copy()
    duplicate["sample_id"] = "other"
    duplicate["split"] = "test"

    pd.concat([rows, duplicate]).to_csv(manifest, index=False)

    invalid_output = tmp_path / "invalid"

    with pytest.raises(ValueError, match="crosses splits"):
        build_cache(manifest, registry, invalid_output)

    assert not invalid_output.exists()


    # Shift the patch by one pixel to expose unowned labels.
    rows["bbox_minx"] += 10
    rows["bbox_maxx"] += 10
    rows.to_csv(manifest, index=False)

    unowned_output = tmp_path / "unowned"

    with pytest.raises(ValueError, match="ownership exceeds"):
        build_cache(manifest, registry, unowned_output)

    assert not unowned_output.exists()

    result = build_cache(
        manifest, registry, unowned_output,
        max_unowned_pixels=8,
        max_unowned_observations=1,
    )

    assert result["unrecoverable_ownership"]["pixels"] == 8
    assert result["unrecoverable_ownership"]["observations"] == 1

    cache = ParcelBoundaryCache.load(
        unowned_output / "cache_manifest.json",
        expected_training_manifest=manifest,
        expected_label_version="direct",
    )

    missing = cache.load_ownership_unrecoverable(
        dataset="example",
        sample_id="sample",
        shape=mask.shape,
    )

    assert missing.sum() == 8
    assert missing[:, -1].all()


def test_public_extended_erosion(tmp_path):
    import json
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import pytest
    from shapely.geometry import box

    from sentinel_crop_seg.cli.build_parcel_boundary_cache import build_cache

    vectors = tmp_path / "parcels.gpkg"

    gpd.GeoDataFrame(
        {"EC_trans_n": ["winter wheat"]},
        geometry=[box(500000, 5000000, 500120, 5000120)],
        crs="EPSG:32632",
    ).to_file(vectors, driver="GPKG")

    mask = tmp_path / "mask.npy"
    np.save(mask, np.full((12, 12), 3, dtype=np.uint8))

    manifest = tmp_path / "manifest.csv"

    pd.DataFrame([{
        "dataset": "AT_2021",
        "sample_id": "sample",
        "split": "train",
        "cohort": "AT_2021",
        "mask_path": mask.name,
        "epsg": 32632,
        "bbox_minx": 500000,
        "bbox_miny": 5000000,
        "bbox_maxx": 500120,
        "bbox_maxy": 5000120,
    }]).to_csv(manifest, index=False)

    registry = tmp_path / "vectors.csv"

    pd.DataFrame([{
        "cohort": "AT_2021",
        "vector_path": vectors.name,
        "crop_column": "EC_trans_n",
    }]).to_csv(registry, index=False)

    output = tmp_path / "cache"

    # Extended erosion requires explicit limits.
    with pytest.raises(ValueError):
        build_cache(
            manifest, registry, output,
            max_erosion_px=6,
        )

    # Reject complete parcel disappearance.
    with pytest.raises(ValueError):
        build_cache(
            manifest, registry, output,
            max_erosion_px=6,
            max_effective_vanished_percent=0,
            max_newly_zero_crop_percent=0,
        )

    assert not output.exists()

    # Permissive limits for this synthetic test only.
    build_cache(
        manifest, registry, output,
        max_erosion_px=6,
        max_effective_vanished_percent=100,
        max_newly_zero_crop_percent=100,
        save_parcel_owners=True,
    )

    report = json.loads(
        (output / "cache_manifest.json").read_text()
    )

    assert report["erosion_depths_px"] == list(range(7))

    record = report["records"][0]

    with np.load(
        output / record["parcel_owners_path"],
        allow_pickle=False,
    ) as saved:
        owners = saved["owners"]

    assert owners.shape == (12, 12)
    assert np.all(owners > 0)
    assert len(np.unique(owners)) == 1
    assert record["parcel_source_id"] == "parcels"


    audit = pd.read_csv(output / "erosion_retention.csv")

    assert audit["retained_pixels"].tolist() == [
        144, 100, 64, 36, 16, 4, 0
    ]

    assert np.all(np.load(mask) == 3)
