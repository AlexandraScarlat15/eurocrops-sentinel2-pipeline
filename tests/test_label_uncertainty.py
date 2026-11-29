import pandas as pd
import pytest

from sentinel_crop_seg.core.quality.label_uncertainty import (
    analyze_oof_observations,
    ReportThresholds,
)


def observations():
    rows = []

    for fold, predictions in enumerate([
        [2, 2, 2],
        [1, 2, 3],
    ]):
        for day, prediction in enumerate(predictions, 1):
            rows.append({
                "dataset": "DEMO_2021",
                "sample_id": f"s{fold}_{day}",
                "cohort": "DEMO_2021",
                "country": "DE",
                "parcel_key": f"parcel_{fold}",
                "physical_parcel_id": f"physical_{fold}",
                "partition": "train",
                "run_id": f"r0f{fold}",
                "spatial_cell": str(fold),
                "window_id": f"window_{fold}",
                "acquisition_date": f"2021-07-0{day}",
                "product_id": f"product_{day}",
                "true_class_id": 1,
                "true_class_name": "crop",
                "predicted_class_id": prediction,
                "calendar_region": "CORE_INSIDE",
                "parcel_pixels_reconstructed": 100,
            })

    return pd.DataFrame(rows)


def test_temporal_behavior():
    data = observations()

    levels, links = analyze_oof_observations(data, folds=2)

    result = levels.set_index("parcel_key")

    assert result.loc["parcel_0", "same_alternative_every_date"]
    assert (
        result.loc["parcel_1", "behavior_category"]
        == "TEMPORALLY_UNSTABLE"
    )
    assert len(links) == 6
    assert not levels["requires_human_review"].any()


def test_configurable_temporal_depth():
    levels, _ = analyze_oof_observations(
        observations(),
        folds=2,
        report=ReportThresholds(min_dates=4),
    )

    assert not levels["deep_enough"].any()


def test_test_partition_rejected():
    data = observations()
    data.loc[0, "partition"] = "test"

    with pytest.raises(ValueError, match="development"):
        analyze_oof_observations(data, folds=2)


def test_duplicate_acquisition_not_counted_twice():
    data = observations()

    duplicate = data.iloc[[0]].copy()
    duplicate["sample_id"] = "overlapping_patch"

    data = pd.concat([data, duplicate], ignore_index=True)

    levels, links = analyze_oof_observations(data, folds=2)

    assert levels["n_dates"].tolist() == [3, 3]
    assert len(links) == 7


def test_parcel_prediction_aggregation():
    import numpy as np

    from sentinel_crop_seg.core.quality.label_uncertainty import (
        prediction_summary,
    )

    probabilities = np.array([
        [[0.01, 0.01, 0.01]],
        [[0.51, 0.51, 0.01]],
        [[0.48, 0.48, 0.98]],
    ])

    interior = np.ones((1, 3), dtype=bool)

    hard = probabilities.argmax(axis=0)

    result = prediction_summary(
        None,
        interior,
        probabilities=probabilities,
        hard=hard,
    )

    assert result["majority_prediction_id"] == 1
    assert result["meanprob_prediction_id"] == 2
    assert not result["aggregation_rules_agree"]


def test_parcel_inference_sample_selection(tmp_path):
    from sentinel_crop_seg.cli.predict_parcels import select_samples

    source = pd.DataFrame({
        "dataset": ["demo"] * 3,
        "sample_id": ["a", "b", "c"],
        "split": ["train", "val", "test"],
        "window_id": ["w1", "w2", "w3"],
    })

    held = pd.DataFrame({
        "dataset": ["demo"],
        "sample_id": ["a"],
        "split": ["held_out_fold"],
        "cell_id": ["cell1"],
        "outer_fold_id": [0],
    })

    train = pd.DataFrame({
        "dataset": ["demo"],
        "sample_id": ["b"],
        "split": ["train"],
        "outer_fold_id": [0],
    })

    held.to_csv(
        tmp_path / "fold_00_held_out_manifest.csv",
        index=False,
    )

    train.to_csv(
        tmp_path / "fold_00_training_manifest.csv",
        index=False,
    )

    selected = select_samples(source, tmp_path, 0)
    assert selected["sample_id"].tolist() == ["a"]

    selected = select_samples(source, None, 0, test=True)
    assert selected["sample_id"].tolist() == ["c"]

    train["sample_id"] = "a"
    train.to_csv(
        tmp_path / "fold_00_training_manifest.csv",
        index=False,
    )

    with pytest.raises(ValueError, match="leakage"):
        select_samples(source, tmp_path, 0)

    train["sample_id"] = "c"
    train.to_csv(
        tmp_path / "fold_00_training_manifest.csv",
        index=False,
    )

    with pytest.raises(ValueError, match="Nondevelopment"):
        select_samples(source, tmp_path, 0)


def test_parcel_inference_end_to_end(tmp_path, monkeypatch):
    import sys
    import geopandas as gpd
    import numpy as np
    import torch

    from pathlib import Path
    from shapely.geometry import box

    from sentinel_crop_seg.cli import predict_parcels
    from sentinel_crop_seg.cli.build_parcel_boundary_cache import build_cache
    from sentinel_crop_seg.core.training.model_unet_4levels import UNet4LevelsGN

    rows = []
    geometries = []

    for i, split in enumerate(["train", "val", "test"]):
        x = 500000 + i * 10000
        y = 5000000

        image = tmp_path / f"image_{i}.npy"
        mask = tmp_path / f"mask_{i}.npy"

        np.save(image, np.full((3, 32, 32), 1000, dtype=np.float32))
        np.save(mask, np.full((32, 32), 3, dtype=np.uint8))

        geometries.append(box(x, y, x + 320, y + 320))

        rows.append({
            "dataset": "AT_2021",
            "cohort": "AT_2021",
            "country": "AT",
            "sample_id": f"s{i}",
            "split": split,
            "img_path": image.name,
            "mask_path": mask.name,
            "epsg": 32632,
            "bbox_minx": x,
            "bbox_miny": y,
            "bbox_maxx": x + 320,
            "bbox_maxy": y + 320,
            "window_id": f"w{i}",
            "acquisition_date": "2021-07-01",
            "product_id": "synthetic_product",
        })

    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    vectors = tmp_path / "parcels.gpkg"

    gpd.GeoDataFrame(
        {"EC_trans_n": ["winter wheat"] * 3},
        geometry=geometries,
        crs="EPSG:32632",
    ).to_file(vectors, driver="GPKG")

    registry = tmp_path / "vectors.csv"

    pd.DataFrame([{
        "cohort": "AT_2021",
        "vector_path": vectors.name,
        "crop_column": "EC_trans_n",
    }]).to_csv(registry, index=False)

    cache = tmp_path / "cache"

    build_cache(
        manifest,
        registry,
        cache,
        save_parcel_owners=True,
    )

    calendar = tmp_path / "calendar.csv"

    calendar.write_text(
        "country,crop,start,end\n"
        "AT,Wheat,04-01,08-31\n"
    )

    model = UNet4LevelsGN(
        in_channels=3,
        num_classes=11,
        base=4,
        dropout_bottleneck=0.0,
    )

    checkpoint = tmp_path / "model.pt"

    torch.save({
        "config": {
            "in_channels": 3,
            "num_classes": 11,
            "base": 4,
            "dropout_bottleneck": 0.0,
            "normalize_mode": "scale_10000",
            "scale_divisor": 10000.0,
            "band_indices": [0, 1, 2],
        },
        "model_state": model.state_dict(),
    }, checkpoint)

    held = pd.DataFrame([{
        "dataset": "AT_2021",
        "sample_id": "s0",
        "split": "held_out_fold",
        "cell_id": "cell0",
        "outer_fold_id": 0,
    }])

    held.to_csv(
        tmp_path / "fold_00_held_out_manifest.csv",
        index=False,
    )

    pd.DataFrame([{
        "dataset": "AT_2021",
        "sample_id": "s1",
        "split": "train",
        "outer_fold_id": 0,
    }]).to_csv(
        tmp_path / "fold_00_training_manifest.csv",
        index=False,
    )

    label_config = (
        Path(__file__).resolve().parents[1]
        / "config/experiments/unet_reference.yaml"
    )

    for mode, expected_sample, expected_split in [
        ("oof", "s0", "train"),
        ("test", "s2", "test"),
    ]:
        output = tmp_path / mode

        args = [
            "predict-parcels",
            "--manifest", str(manifest),
            "--checkpoint", str(checkpoint),
            "--cache", str(cache / "cache_manifest.json"),
            "--calendar", str(calendar),
            "--label-config", str(label_config),
            "--output-dir", str(output),
            "--fold", "0",
            "--device", "cpu",
            "--boundary-ignore-px", "1",
        ]

        if mode == "test":
            args.append("--test")
        else:
            args.extend(["--fold-dir", str(tmp_path)])

        monkeypatch.setattr(sys, "argv", args)

        predict_parcels.main()

        result = pd.read_csv(output / "parcel_observations.csv")

        assert len(result) == 1
        assert result.iloc[0]["sample_id"] == expected_sample
        assert result.iloc[0]["partition"] == expected_split
        assert result.iloc[0]["true_class_id"] == 3
        assert result.iloc[0]["parcel_pixels_reconstructed"] == 900
        assert result.iloc[0]["calendar_region"] == "CORE_INSIDE"
        assert result.iloc[0]["predicted_class_id"] in range(11)


def test_independent_test_consensus():
    from sentinel_crop_seg.core.quality.label_uncertainty import (
        analyze_test_consensus,
    )

    data = observations()
    data["partition"] = "test"

    frames = []

    for fold in range(6):
        frame = data.copy()
        frame["run_id"] = f"r0f{fold}"
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)

    result = analyze_test_consensus(data)

    result = result.set_index("physical_parcel_id")

    assert result.loc["physical_0", "behavior"] == (
        "SAME_UNANIMOUS_NONREFERENCE_ALL_DATES"
    )

    assert result.loc["physical_1", "behavior"] == (
        "ALL_OTHER_PATTERNS"
    )

    assert result.loc["physical_0", "consistent_alternative_id"] == 2

    assert analyze_test_consensus(data, min_dates=4).empty

    with pytest.raises(ValueError, match="identical"):
        analyze_test_consensus(data.iloc[1:].copy())


@pytest.mark.parametrize("mode", ["oof", "test"])
def test_label_uncertainty_cli(tmp_path, monkeypatch, mode):
    import sys
    import json

    from sentinel_crop_seg.cli import analyze_label_uncertainty
    from sentinel_crop_seg.cli._unet_runtime import file_sha256

    data = observations()
    folders = []

    for fold in range(2):
        folder = tmp_path / f"fold_{fold}"
        folder.mkdir()
        folders.append(folder)

        if mode == "test":
            frame = data.copy()
            frame["partition"] = "test"
            frame["run_id"] = f"r0f{fold}"
        else:
            frame = data.loc[
                data["run_id"].eq(f"r0f{fold}")
            ].copy()

        path = folder / "parcel_observations.csv"
        frame.to_csv(path, index=False)

        metadata = {
            "fold": fold,
            "test": mode == "test",
            "observations_sha256": file_sha256(path),
            "checkpoint_sha256": str(fold) * 64,
            "manifest_sha256": "a" * 64,
            "cache_sha256": "b" * 64,
            "calendar_sha256": "c" * 64,
            "label_config_sha256": "d" * 64,
            "boundary_ignore_px": 1,
            "min_parcel_pixels": 30,
            "aggregation_rule": "majority",
            "calendar_boundary_days": 14,
            "mixed_label_parcel_ids": [],
        }

        (folder / "prediction_provenance.json").write_text(
            json.dumps(metadata)
        )

    output = tmp_path / "result"

    monkeypatch.setattr(sys, "argv", [
        "analyze-label-uncertainty",
        "--inputs", *map(str, folders),
        "--mode", mode,
        "--folds", "2",
        "--output-dir", str(output),
    ])

    analyze_label_uncertainty.main()

    if mode == "oof":
        assert len(pd.read_csv(
            output / "parcel_review_levels.csv"
        )) == 2

        assert len(pd.read_csv(
            output / "admissible_parcel_links.csv"
        )) == 6
    else:
        assert len(pd.read_csv(
            output / "parcel_consensus.csv"
        )) == 2
