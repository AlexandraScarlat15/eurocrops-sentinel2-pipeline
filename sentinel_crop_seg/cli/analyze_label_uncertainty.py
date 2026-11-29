"""Analyze parcel-level OOF predictions or independent test consensus."""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from sentinel_crop_seg.cli._unet_runtime import file_sha256
from sentinel_crop_seg.core.quality.label_uncertainty import (
    analyze_oof_observations,
    analyze_test_consensus,
    PhenotypeThresholds,
    ReportThresholds,
    ReviewThresholds,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--inputs", nargs="+", type=Path, required=True
    )
    parser.add_argument(
        "--mode", choices=["oof", "test"], default="oof"
    )
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--min-dates", type=int, default=3)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    if not 2 <= args.folds <= 32 or args.min_dates < 1:
        raise ValueError("Invalid fold count or temporal depth")

    frames = []
    records = []
    mixed_ids = set()

    for folder in args.inputs:
        meta = json.loads(
            (folder / "prediction_provenance.json").read_text()
        )

        path = folder / "parcel_observations.csv"

        if file_sha256(path) != meta["observations_sha256"]:
            raise ValueError("Observation checksum mismatch")

        if meta["test"] != (args.mode == "test"):
            raise ValueError("OOF and test inputs cannot be mixed")

        frame = pd.read_csv(path)

        if not frame["run_id"].eq(f"r0f{meta['fold']}").all():
            raise ValueError("Observation fold identity mismatch")

        frames.append(frame)
        records.append(meta)
        mixed_ids.update(meta["mixed_label_parcel_ids"])

    if sorted(r["fold"] for r in records) != list(range(args.folds)):
        raise ValueError("Incomplete or duplicate folds")

    if len({r["checkpoint_sha256"] for r in records}) != args.folds:
        raise ValueError("Distinct model checkpoints required")

    for field in (
        "manifest_sha256",
        "cache_sha256",
        "calendar_sha256",
        "label_config_sha256",
        "boundary_ignore_px",
        "min_parcel_pixels",
        "aggregation_rule",
        "calendar_boundary_days",
    ):
        if len({r[field] for r in records}) != 1:
            raise ValueError(f"Inconsistent prediction protocol: {field}")

    data = pd.concat(frames, ignore_index=True)

    data = data.loc[
        ~data["physical_parcel_id"].isin(mixed_ids)
    ].copy()

    config = (
        yaml.safe_load(args.config.read_text()) or {}
        if args.config else {}
    )

    if set(config) - {"phenotype", "report", "review"}:
        raise ValueError("Unknown threshold configuration")

    if args.mode == "oof":
        phenotype = {
            "min_dates": args.min_dates,
            **config.get("phenotype", {}),
        }

        report = {
            "min_dates": args.min_dates,
            **config.get("report", {}),
        }

        levels, links = analyze_oof_observations(
            data,
            folds=args.folds,
            min_parcel_pixels=records[0]["min_parcel_pixels"],
            phenotype=PhenotypeThresholds(**phenotype),
            report=ReportThresholds(**report),
            review=ReviewThresholds(**config.get("review", {})),
        )

        outputs = {
            "parcel_review_levels.csv": levels,
            "admissible_parcel_links.csv": links,
        }

    else:
        if config:
            raise ValueError("OOF thresholds do not apply to test consensus")

        result = analyze_test_consensus(
            data,
            folds=args.folds,
            min_dates=args.min_dates,
        )

        outputs = {"parcel_consensus.csv": result}

    args.output_dir.mkdir(parents=True, exist_ok=False)

    for filename, frame in outputs.items():
        frame.to_csv(args.output_dir / filename, index=False)
        print(filename, "| rows:", len(frame))


if __name__ == "__main__":
    main()
