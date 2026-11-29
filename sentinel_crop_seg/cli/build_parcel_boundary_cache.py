"""Build parcel-wise erosion caches for georeferenced datasets."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import yaml
from pyproj import Transformer

from sentinel_crop_seg.core.data.eurocrops_mask_loader import (
    EuroCropsMaskLoader,
)
from sentinel_crop_seg.core.pipeline.generation_config import (
    _resolve_taxonomy,
)
from sentinel_crop_seg.core.training.parcel_geometry import (
    erosion_depths,
    _is_metre_projected,
    _patch_transform,
    survival_depth_from_parcels,
    unrecoverable_ownership,
)
from sentinel_crop_seg.core.training.parcel_boundary import (
    PARCEL_BOUNDARY_MODE,
    sha256_file,
)


def build_cache(
    manifest,
    vector_sources,
    out_dir,
    taxonomy="config/classes.yaml",
    corrections="config/taxonomy_mask_corrections_v1.json",
    max_unowned_pixels=0,
    max_unowned_observations=0,
    max_erosion_px=3,
    save_parcel_owners=False,
    max_effective_vanished_percent=None,
    max_newly_zero_crop_percent=None,
):
    depths = erosion_depths(max_erosion_px)

    if max_erosion_px > 3:
        for budget in (
            max_effective_vanished_percent,
            max_newly_zero_crop_percent,
        ):
            if budget is None or not 0 <= budget <= 100:
                raise ValueError(
                    "Deep erosion requires explicit percentage budgets"
                )

    manifest = Path(manifest)
    vector_sources = Path(vector_sources)
    dest = Path(out_dir)

    if dest.exists():
        raise FileExistsError(dest)

    if min(max_unowned_pixels, max_unowned_observations) < 0:
        raise ValueError("Ownership bounds must be nonnegative")

    rows = pd.read_csv(manifest, keep_default_na=False)
    sources = pd.read_csv(vector_sources, keep_default_na=False)

    required = {
        "dataset", "sample_id", "split", "cohort", "mask_path",
        "epsg", "bbox_minx", "bbox_miny",
        "bbox_maxx", "bbox_maxy",
    }

    if required - set(rows.columns):
        raise ValueError("Missing manifest columns")

    if rows.empty or rows[list(required)].eq("").any().any():
        raise ValueError("Missing sample metadata")

    if rows[["dataset", "sample_id"]].duplicated().any():
        raise ValueError("Duplicate sample identity")

    if not rows["split"].isin(["train", "val", "test"]).all():
        raise ValueError("Unexpected split")

    if sources["cohort"].duplicated().any():
        raise ValueError("Duplicate vector source cohort")

    registry = {}

    for source in sources.to_dict("records"):
        path = (
            vector_sources.parent / source["vector_path"]
        ).resolve(strict=True)

        config = yaml.safe_load(Path(taxonomy).read_text())

        if source.get("taxonomy_cohort"):
            config["eurocrops"] = {
                "taxonomy_cohort": source["taxonomy_cohort"],
                "taxonomy_corrections": str(corrections),
            }
            config = _resolve_taxonomy(config)

        mapper = EuroCropsMaskLoader.__new__(EuroCropsMaskLoader)
        mapper.config = config

        registry[source["cohort"]] = (
            path,
            source.get("crop_column") or "EC_trans_n",
            pyogrio.read_info(path)["crs"],
            mapper,
        )

    records = []
    pixel_counts = {}
    parcel_depths = {}
    source_ids = {}
    patch_counts = {}
    parcel_splits = {}
    unowned_pixels = 0
    unowned_observations = 0

    dest.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "cache"
        stage.mkdir()

        for i, (_, row) in enumerate(rows.iterrows()):
            path, column, crs, mapper = registry[row["cohort"]]

            epsg = int(row["epsg"])
            _is_metre_projected(epsg)

            mask = np.load(
                manifest.parent / row["mask_path"],
                allow_pickle=False,
            )

            if (
                mask.ndim != 2
                or mask.dtype.kind not in "iu"
                or not np.isin(mask, [*range(11), 255]).all()
            ):
                raise ValueError("Invalid semantic mask")

            transform = _patch_transform(row, mask.shape)

            bounds = Transformer.from_crs(
                f"EPSG:{epsg}", crs, always_xy=True
            ).transform_bounds(
                float(row.bbox_minx) - 50,
                float(row.bbox_miny) - 50,
                float(row.bbox_maxx) + 50,
                float(row.bbox_maxy) + 50,
                densify_pts=21,
                errcheck=True,
            )

            frame = pyogrio.read_dataframe(
                path,
                columns=[column],
                bbox=bounds,
                fid_as_index=True,
            ).sort_index(kind="stable")

            if frame.index.has_duplicates:
                raise ValueError("Duplicate source FID")

            frame = frame.loc[
                frame.geometry.notna() & ~frame.geometry.is_empty
            ].copy()

            frame = frame.loc[
                frame[column].map(mapper.map_crop_to_class_id) > 0
            ].to_crs(epsg)

            survival, owners, _ = survival_depth_from_parcels(
                frame,
                transform=transform,
                shape=mask.shape,
                max_depth_px=max_erosion_px,
            )

            unknown = unrecoverable_ownership(owners, mask)

            unowned_pixels += unknown.pixels
            unowned_observations += int(unknown.pixels > 0)

            if (
                unowned_pixels > max_unowned_pixels
                or unowned_observations > max_unowned_observations
            ):
                raise ValueError("Unrecoverable ownership exceeds bounds")

            valid = (mask > 0) & (mask != 255)

            for fid in np.unique(owners[valid & (owners > 0)]):
                key = (str(path), int(fid) - 1)
                previous = parcel_splits.setdefault(key, row["split"])

                if previous != row["split"]:
                    raise ValueError("Physical parcel crosses splits")

            owned_pixels = valid & (owners > 0)
            patches = patch_counts.setdefault(
                row["split"], [0] * (len(depths) + 1)
            )

            patches[0] += 1

            for depth in depths:
                if owned_pixels.any() and not (
                    owned_pixels & (survival >= depth)
                ).any():
                    patches[depth + 1] += 1

            # Retention relative to the original supervised pixels.
            for class_id in np.unique(mask[valid]):
                class_id = int(class_id)
                key = (row["split"], class_id)

                counts = pixel_counts.setdefault(key, [0] * (len(depths) + 1))

                labelled = valid & (mask == class_id)
                owned = labelled & (owners > 0)

                counts[0] += int(labelled.sum())

                for depth in depths:
                    retained = owned & (survival >= depth)
                    counts[depth + 1] += int(retained.sum())

                    for fid in np.unique(owners[retained]):
                        parcel_key = (
                            row["split"], class_id,
                            str(path), int(fid) - 1,
                        )

                        parcel_depths[parcel_key] = max(
                            parcel_depths.get(parcel_key, 0),
                            depth,
                        )

            filename = f"survival_{i:08d}.npy"
            np.save(stage / filename, survival)

            owner_metadata = {}

            if save_parcel_owners:
                source_id = path.stem

                previous = source_ids.setdefault(
                    source_id, path.resolve()
                )

                if previous != path.resolve():
                    raise ValueError("Conflicting vector source identities")

                owner_filename = f"parcel_owners_{i:08d}.npz"

                np.savez_compressed(
                    stage / owner_filename,
                    owners=owners,
                )

                owner_metadata = {
                    "parcel_owners_path": owner_filename,
                    "parcel_source_id": source_id,
                }

            record = {
                "dataset": row["dataset"],
                "sample_id": str(row["sample_id"]),
                "survival_depth_path": filename,
                **owner_metadata,
            }

            if unknown.pixels:
                filename = f"ownership_{i:08d}.npy"
                np.save(stage / filename, unknown.indices())
                record["ownership_unrecoverable_path"] = filename

            records.append(record)

        parcel_counts = {}

        for key, max_depth in parcel_depths.items():
            counts = parcel_counts.setdefault(key[:2], [0] * len(depths))

            for depth in range(max_depth + 1):
                counts[depth] += 1

        audit = []

        for (split, class_id), counts in sorted(pixel_counts.items()):
            parcels = parcel_counts.get((split, class_id), [0] * len(depths))

            for depth in depths:
                audit.append({
                    "split": split,
                    "class_id": class_id,
                    "erosion_px": depth,
                    "original_labelled_pixels": counts[0],
                    "unowned_pixels": counts[0] - counts[1],
                    "baseline_owned_pixels": counts[1],
                    "retained_pixels": counts[depth + 1],
                    "pixels_removed_by_erosion":
                        counts[1] - counts[depth + 1],
                    "baseline_parcels": parcels[0],
                    "retained_parcels": parcels[depth],
                    "vanished_parcels": parcels[0] - parcels[depth],
                })

        pd.DataFrame(audit, columns=[
            "split", "class_id", "erosion_px",
            "original_labelled_pixels", "unowned_pixels",
            "baseline_owned_pixels", "retained_pixels",
            "pixels_removed_by_erosion", "baseline_parcels",
            "retained_parcels", "vanished_parcels",
        ]).to_csv(stage / "erosion_retention.csv", index=False)

        physical_depths = {}

        for (split, cls, path, fid), depth in parcel_depths.items():
            key = (split, path, fid)
            physical_depths[key] = max(
                physical_depths.get(key, 0), depth
            )

        deep_audit = []

        for depth in depths[4:]:
            for split in [*sorted(patch_counts), "ALL"]:
                parcels = [
                    value for key, value in physical_depths.items()
                    if split == "ALL" or key[0] == split
                ]

                patches = [
                    value for key, value in patch_counts.items()
                    if split == "ALL" or key == split
                ]

                vanished = (
                    100 * sum(v < depth for v in parcels)
                    / max(1, len(parcels))
                )

                zero_crop = (
                    100 * sum(v[depth + 1] for v in patches)
                    / max(1, sum(v[0] for v in patches))
                )

                if (
                    vanished > max_effective_vanished_percent
                    or zero_crop > max_newly_zero_crop_percent
                ):
                    raise ValueError(
                        "Deep erosion exceeds approved disappearance budgets"
                    )

                deep_audit.append({
                    "split": split,
                    "depth_px": depth,
                    "effective_vanished_percent": vanished,
                    "newly_zero_crop_patches_percent": zero_crop,
                })

        report = {
            "mode": PARCEL_BOUNDARY_MODE,
            "label_version": "direct",
            "erosion_depths_px": list(depths),
            "deep_erosion_safety": {
                "max_effective_vanished_percent":
                    max_effective_vanished_percent,
                "max_newly_zero_crop_percent":
                    max_newly_zero_crop_percent,
                "observed": deep_audit,
            },
            "limited": False,
            "training_manifest": {
                "sha256": sha256_file(manifest),
            },
            "vector_registry_sha256": sha256_file(vector_sources),
            "taxonomy_sha256": sha256_file(Path(taxonomy)),
            "unrecoverable_ownership": {
                "pixels": unowned_pixels,
                "observations": unowned_observations,
                "max_pixels": max_unowned_pixels,
                "max_observations": max_unowned_observations,
            },
            "retention_audit": "erosion_retention.csv",
            "corrections_sha256": (
                sha256_file(Path(corrections))
                if Path(corrections).is_file() else None
            ),
            "records": records,
        }

        (stage / "cache_manifest.json").write_text(
            json.dumps(report, indent=2)
        )

        stage.rename(dest)

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--manifest", required=True)
    parser.add_argument("--vector-sources", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--taxonomy", default="config/classes.yaml")
    parser.add_argument(
        "--corrections",
        default="config/taxonomy_mask_corrections_v1.json",
    )
    parser.add_argument("--max-unowned-pixels", type=int, default=0)
    parser.add_argument("--max-unowned-observations", type=int, default=0)

    parser.add_argument("--max-erosion-px", type=int, default=3)
    parser.add_argument("--max-effective-vanished-percent", type=float)
    parser.add_argument("--max-newly-zero-crop-percent", type=float)

    parser.add_argument(
        "--save-parcel-owners",
        action="store_true",
        help="Store physical parcel identities for label uncertainty analysis.",
    )

    report = build_cache(**vars(parser.parse_args()))

    print("Cache records:", len(report["records"]))


if __name__ == "__main__":
    main()
