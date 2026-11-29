from pathlib import Path

import yaml

from sentinel_crop_seg.core.data.eurocrops_mask_loader import EuroCropsMaskLoader


def make_loader_from_config_classes():
    config_path = Path(__file__).resolve().parents[1] / "config" / "classes.yaml"

    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    loader = EuroCropsMaskLoader.__new__(EuroCropsMaskLoader)
    loader.config = config

    return loader


def test_eurocrops_class_mapping_matches_expected_project_taxonomy():
    loader = make_loader_from_config_classes()

    cases = {
        "grain maize": 1,
        "corn": 1,
        "oilseed rape": 2,
        "winter wheat": 3,
        "triticale": 3,
        "barley": 4,
        "oats": 5,
        "sunflower": 6,
        "sugar beet": 7,
        "soybean": 8,
        "potato": 9,
        "pasture": 10,
        "grassland": 10,
        "lucerne": 10,
        "alfalfa": 10,
    }

    for crop_name, expected_class_id in cases.items():
        assert loader.map_crop_to_class_id(crop_name) == expected_class_id


def test_eurocrops_class_mapping_respects_exclusions():
    loader = make_loader_from_config_classes()

    cases = {
        "buckwheat": 0,
        "fodder beet": 0,
        "beetroot": 0,
        "unknown crop": 0,
    }

    for crop_name, expected_class_id in cases.items():
        assert loader.map_crop_to_class_id(crop_name) == expected_class_id


def test_eurocrops_class_mapping_is_case_insensitive_and_handles_non_strings():
    loader = make_loader_from_config_classes()

    assert loader.map_crop_to_class_id("SUNFLOWER") == 6
    assert loader.map_crop_to_class_id("Winter Wheat") == 3
    assert loader.map_crop_to_class_id(None) == 0
    assert loader.map_crop_to_class_id(123) == 0


def test_cohort_specific_taxonomy_corrections():
    import json

    from sentinel_crop_seg.core.pipeline.generation_config import (
        load_generation_config,
    )

    root = Path(__file__).resolve().parents[1]
    source = root / "config/taxonomy_mask_corrections_v1.json"

    rules = json.loads(source.read_text())["overrides"]

    assert len(rules) == 56

    for rule in rules:
        loader = make_loader_from_config_classes()
        loader.config = load_generation_config(
            root / "config",
            mode="isolated",
            overrides=[
                f"eurocrops.taxonomy_cohort={rule['cohort']}",
                f"eurocrops.taxonomy_corrections={source}",
            ],
        )

        assert loader.map_crop_to_class_id(
            rule["source_label"]
        ) == rule["to_class"]

        assert loader.map_crop_to_class_id("winter wheat") == 3
        assert loader.map_crop_to_class_id("maize") == 1


def test_taxonomy_corrections_are_cohort_specific():
    from sentinel_crop_seg.core.pipeline.generation_config import (
        load_generation_config,
    )

    root = Path(__file__).resolve().parents[1]
    source = root / "config/taxonomy_mask_corrections_v1.json"

    loader = make_loader_from_config_classes()
    loader.config = load_generation_config(
        root / "config",
        mode="isolated",
        overrides=[
            "eurocrops.taxonomy_cohort=AT_2021",
            f"eurocrops.taxonomy_corrections={source}",
        ],
    )

    assert loader.map_crop_to_class_id("FORAGE GRASS") == 10
    assert loader.map_crop_to_class_id("ryegrass") == 10

    loader = make_loader_from_config_classes()

    assert loader.map_crop_to_class_id("FORAGE GRASS") == 0
    assert loader.map_crop_to_class_id("ryegrass") == 10


def test_taxonomy_correction_fingerprint(tmp_path):
    from sentinel_crop_seg.core.pipeline.generation_config import (
        generation_config_report,
    )

    root = Path(__file__).resolve().parents[1]

    original = root / "config/taxonomy_mask_corrections_v1.json"
    source = tmp_path / original.name

    source.write_bytes(original.read_bytes())

    overrides = [
        "eurocrops.taxonomy_cohort=AT_2021",
        f"eurocrops.taxonomy_corrections={source}",
    ]

    def fingerprint():
        return generation_config_report(
            root / "config",
            mode="isolated",
            overrides=overrides,
        )["resolved_config_sha256"]

    before = fingerprint()
    assert before == fingerprint()

    source.write_bytes(source.read_bytes() + b"\n")

    assert before != fingerprint()


def test_historical_taxonomy_is_preserved():
    root = Path(__file__).resolve().parents[1]

    source = (
        root / "config/taxonomies/classes_historical.yaml"
    )

    loader = make_loader_from_config_classes()
    loader.config = yaml.safe_load(source.read_text())

    assert loader.map_crop_to_class_id("ryegrass") == 3
    assert loader.map_crop_to_class_id("FORAGE GRASS") == 0
    assert loader.map_crop_to_class_id("winter wheat") == 3
