"""Parcel-level inference for spatial OOF and independent test analysis."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sentinel_crop_seg.cli._unet_runtime import (
    prepare_runtime,
    file_sha256,
)
from sentinel_crop_seg.core.training.parcel_boundary import (
    ParcelBoundaryCache,
)
from sentinel_crop_seg.core.training.boundary_ignore import (
    apply_boundary_ignore,
)
from sentinel_crop_seg.core.training.mask_resolver import (
    load_mask_resolver_settings,
)
from sentinel_crop_seg.core.quality.label_uncertainty import (
    parcel_prediction_rows,
    load_calendar,
    build_calendar_lookup,
)


KEYS = ["dataset", "sample_id"]


def select_samples(source, fold_dir, fold, test=False):
    if source.duplicated(KEYS).any():
        raise ValueError("Duplicate source sample identities")

    if test:
        selected = source[source["split"].eq("test")].copy()
        selected["cell_id"] = selected["window_id"]
        return selected

    if fold_dir is None:
        raise ValueError("OOF inference requires --fold-dir")

    stem = f"fold_{fold:02d}"

    held = pd.read_csv(
        fold_dir / f"{stem}_held_out_manifest.csv",
        dtype=str,
    )
    train = pd.read_csv(
        fold_dir / f"{stem}_training_manifest.csv",
        dtype=str,
    )

    if held.duplicated(KEYS).any():
        raise ValueError("Duplicate held-out samples")

    if train.duplicated(KEYS).any():
        raise ValueError("Duplicate training samples")

    if not held["split"].eq("held_out_fold").all():
        raise ValueError("Invalid held-out manifest")

    if not held["outer_fold_id"].astype(int).eq(fold).all():
        raise ValueError("Incorrect fold identity")

    if not train["outer_fold_id"].astype(int).eq(fold).all():
        raise ValueError("Incorrect training fold identity")

    held_keys = set(map(tuple, held[KEYS].to_numpy()))
    train_keys = set(map(tuple, train[KEYS].to_numpy()))

    if held_keys & train_keys:
        raise ValueError("OOF sample leakage")

    development = set(map(tuple, source.loc[
        source["split"].isin(["train", "val"]), KEYS
    ].to_numpy()))

    if not (held_keys | train_keys) <= development:
        raise ValueError("Nondevelopment sample in OOF")

    return source.merge(
        held[KEYS + ["cell_id"]],
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    for name in (
        "manifest", "checkpoint", "cache", "calendar",
        "label-config", "output-dir",
    ):
        parser.add_argument(
            f"--{name}", type=Path, required=True
        )

    parser.add_argument("--fold-dir", type=Path)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--boundary-ignore-px", type=int, default=1)
    parser.add_argument("--min-parcel-pixels", type=int, default=30)
    parser.add_argument("--calendar-boundary-days", type=int, default=14)
    parser.add_argument(
        "--aggregation-rule",
        choices=["majority", "meanprob"],
        default="majority",
    )
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto"
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--allow-unsafe-checkpoint", action="store_true")

    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    if args.fold < 0 or args.min_parcel_pixels < 1:
        raise ValueError("Invalid fold or minimum parcel size")

    source = pd.read_csv(args.manifest, dtype=str)

    selected = select_samples(
        source, args.fold_dir, args.fold, args.test
    )

    if selected.empty:
        raise ValueError("No samples selected")

    selected["source_partition"] = selected["split"]
    selected["outer_fold_id"] = args.fold

    settings = load_mask_resolver_settings(args.label_config)

    cache = ParcelBoundaryCache.load(
        args.cache,
        expected_training_manifest=args.manifest,
        expected_label_version=settings.version,
        required_depth_px=args.boundary_ignore_px,
    )

    payload = json.loads(args.cache.read_text())

    records = {
        (r["dataset"], r["sample_id"]): r
        for r in payload["records"]
    }

    for key in selected[KEYS].itertuples(index=False, name=None):
        record = records[key]

        if not record.get("parcel_owners_path"):
            raise ValueError(
                "Rebuild cache with --save-parcel-owners"
            )

    calendar = build_calendar_lookup(load_calendar(args.calendar))

    cfg = {
        "min_parcel_pixels": args.min_parcel_pixels,
        "calendar_boundary_days": args.calendar_boundary_days,
        "aggregation_rule": args.aggregation_rule,
    }

    rows = []
    mixed_ids = set()

    with tempfile.TemporaryDirectory() as temp:
        manifest = selected.copy()

        for col in ["img_path", "mask_path"]:
            manifest[col] = manifest[col].map(
                lambda p: str((args.manifest.parent / p).resolve())
            )

        manifest["split"] = "val"

        if "partition" in manifest:
            manifest["partition"] = "val"

        path = Path(temp) / "inference.csv"
        manifest.to_csv(path, index=False)

        runtime = prepare_runtime(argparse.Namespace(
            checkpoint=args.checkpoint,
            manifest_csv=path,
            label_config=args.label_config,
            output_dir=args.output_dir,
            data_source="manifest",
            dataset_root=None,
            sample_format="npy",
            split="val",
            device=args.device,
            batch_size=args.batch_size,
            num_workers=0,
            limit=0,
            band_indices=None,
            normalize_mode_override=None,
            scale_divisor_override=None,
            allow_unsafe_checkpoint=args.allow_unsafe_checkpoint,
        ))

        if runtime.checkpoint.config.num_classes != 11:
            raise ValueError("Expected the 11-class crop taxonomy")

        lookup = selected.set_index(KEYS).to_dict("index")
        processed = 0

        runtime.model.eval()

        with torch.inference_mode():
            for images, masks in runtime.dataloader:

                logits = runtime.model(images.to(runtime.device))
                hard = logits.argmax(dim=1).cpu().numpy()
                probabilities = torch.softmax(
                    logits, dim=1
                ).cpu().numpy()

                for j in range(len(images)):

                    sample = runtime.dataset.samples[processed]
                    key = (sample.dataset, sample.sample_id)

                    row = dict(lookup[key])
                    row.update(dataset=key[0], sample_id=key[1])

                    record = records[key]
                    row["vector_subset"] = record["parcel_source_id"]

                    with np.load(
                        args.cache.parent / record["parcel_owners_path"],
                        allow_pickle=False,
                    ) as saved:
                        owners = saved["owners"]

                    mask = masks[j].numpy()

                    if owners.shape != mask.shape:
                        raise ValueError("Parcel raster shape mismatch")

                    depth = cache.load_survival_depth(
                        dataset=key[0],
                        sample_id=key[1],
                        shape=mask.shape,
                    )

                    labels = apply_boundary_ignore(
                        mask,
                        boundary_ignore_px=args.boundary_ignore_px,
                        ignore_index=255,
                        parcel_survival_depth=depth,
                    )

                    included = (
                        (owners > 0)
                        & (labels > 0)
                        & (labels < 11)
                    )

                    for code in np.unique(owners[included]):
                        core = included & (owners == code)

                        if (
                            core.sum() >= args.min_parcel_pixels
                            and len(np.unique(labels[core])) > 1
                        ):
                            mixed_ids.add(
                                f"{row['vector_subset']}|fid={int(code)-1}"
                            )

                    rows.extend(parcel_prediction_rows(
                        row, owners, labels, logits[j],
                        probabilities=probabilities[j],
                        hard=hard[j],
                        cfg=cfg,
                        calendar=calendar,
                    ))

                    processed += 1

        assert processed == len(selected)

    if not rows:
        raise ValueError("No eligible parcel predictions")

    args.output_dir.mkdir(parents=True, exist_ok=False)

    pd.DataFrame(rows).to_csv(
        args.output_dir / "parcel_observations.csv",
        index=False,
    )

    provenance = {
        "fold": args.fold,
        "test": args.test,
        "processed_samples": processed,
        "parcel_observations": len(rows),
        "mixed_label_parcel_ids": sorted(mixed_ids),
        "observations_sha256": file_sha256(
            args.output_dir / "parcel_observations.csv"
        ),
        "calendar_sha256": file_sha256(args.calendar),
        "label_config_sha256": file_sha256(args.label_config),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "manifest_sha256": file_sha256(args.manifest),
        "cache_sha256": file_sha256(args.cache),
        "boundary_ignore_px": args.boundary_ignore_px,
        **cfg,
    }

    (args.output_dir / "prediction_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )

    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
