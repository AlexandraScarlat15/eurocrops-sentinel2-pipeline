"""Dataset-agnostic parcel audit over explicit patch-to-parcel links.

One row per (cohort, parcel_key) is produced. The caller chooses its
development population; this module never invents parcel membership.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS

SAMPLE = ("dataset", "sample_id")
PARCEL = ("cohort", "parcel_key")
PIXEL_DEPTHS = (0, 1, 2, 3)


def parcel_observations(
    manifest: pd.DataFrame,
    links: pd.DataFrame,
    *,
    date_column: str = "acquisition_date",
    min_acquisitions: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (unique parcel summary, linked observations) without mutating inputs.

    Links identify one physical parcel in one patch. Optional `class_id` and
    `pixels_{0,1,2,3}px` columns enable class and erosion summaries.
    """
    if type(min_acquisitions) is not int or min_acquisitions < 1:
        raise ValueError("min_acquisitions must be a positive integer")
    required_manifest = set(SAMPLE + ("cohort", date_column))
    required_links = set(SAMPLE + PARCEL)
    if required_manifest - set(manifest):
        raise ValueError(f"Manifest missing {sorted(required_manifest - set(manifest))}")
    if required_links - set(links):
        raise ValueError(f"Parcel links missing {sorted(required_links - set(links))}")
    if manifest[list(SAMPLE)].duplicated().any():
        raise ValueError("Duplicate (dataset, sample_id) in manifest")
    if manifest[list(required_manifest)].isna().any().any():
        raise ValueError("Null sample/cohort/date identity in manifest")
    if links.empty:
        raise ValueError("No patch-to-parcel links available for audit")
    if links[list(required_links)].isna().any().any():
        raise ValueError("Null sample/parcel identity in links")
    if links[list(SAMPLE + PARCEL)].duplicated().any():
        raise ValueError("Duplicate sample-to-parcel link")

    extras = [c for c in ("unit_id", "split") if c in manifest]
    matched = links.merge(
        manifest[list(SAMPLE + ("cohort", date_column)) + extras],
        on=list(SAMPLE), how="left", suffixes=("_link", "_manifest"),
        validate="many_to_one", indicator=True,
    )
    if not matched["_merge"].eq("both").all():
        raise ValueError("Parcel links refer to samples absent from the selected manifest")
    matched = matched.drop(columns="_merge")
    if not matched["cohort_link"].astype(str).eq(matched["cohort_manifest"].astype(str)).all():
        raise ValueError("Parcel cohort disagrees with sample cohort")
    matched = matched.rename(columns={"cohort_link": "cohort"}).drop(columns="cohort_manifest")

    dates = matched[date_column].astype(str).str.slice(0, 10)
    if not dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError(f"{date_column} must contain ISO-8601 dates")
    if pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce").isna().any():
        raise ValueError(f"{date_column} contains invalid calendar dates")
    matched["_acquisition_day"] = dates

    groups = matched.groupby(list(PARCEL), sort=True, dropna=False)
    parcels = groups.agg(
        n_patch_observations=("sample_id", "size"),
        n_acquisitions=("_acquisition_day", "nunique"),
    ).reset_index()
    parcels["eligible_for_temporal_review"] = (
        parcels["n_acquisitions"] >= min_acquisitions
    )
    if "class_id" in matched:
        parcels["n_observed_classes"] = (
            groups["class_id"].nunique(dropna=True).to_numpy()
        )

    present_depths = [d for d in PIXEL_DEPTHS if f"pixels_{d}px" in matched]
    if present_depths:
        if 0 not in present_depths:
            raise ValueError("Erosion pixel counts require pixels_0px")
        for depth in present_depths:
            column = f"pixels_{depth}px"
            numeric = pd.to_numeric(matched[column], errors="coerce")
            if numeric.isna().any() or (numeric < 0).any() or (numeric % 1 != 0).any():
                raise ValueError(f"{column} must contain nonnegative integers")
            matched[column] = numeric.astype("int64")
            total = groups[column].sum()
            parcels = parcels.merge(
                total.rename(column).reset_index(), on=list(PARCEL),
                validate="one_to_one",
            )
            parcels[f"survives_{depth}px"] = parcels[column].gt(0)
        for previous, current in zip(present_depths, present_depths[1:]):
            if (parcels[f"pixels_{current}px"] > parcels[f"pixels_{previous}px"]).any():
                raise ValueError("Eroded pixel counts cannot exceed a shallower depth")

    return parcels, matched


def attach_geometry(
    parcels: pd.DataFrame,
    features: gpd.GeoDataFrame,
    *,
    id_column: str = "parcel_key",
    cohort_column: str = "cohort",
    metric_crs: str,
) -> pd.DataFrame:
    """Attach projected metric measurements from keyed source polygons.

    An invalid/empty geometry is reported, never repaired silently.
    The caller must supply a suitable projected CRS with metre units.
    """
    required = {id_column, cohort_column, "geometry"}
    if required - set(features):
        raise ValueError(f"Geometry layer missing {sorted(required - set(features))}")
    if features.crs is None:
        raise ValueError("Geometry layer has no CRS")
    crs = CRS.from_user_input(metric_crs)
    if not crs.is_projected or not all(
        axis.unit_conversion_factor is not None
        and abs(axis.unit_conversion_factor - 1.0) < 1e-6
        for axis in crs.axis_info[:2]
    ):
        raise ValueError("metric_crs must be a projected CRS with metre units")
    keys = features[[cohort_column, id_column]].copy()
    keys.columns = list(PARCEL)
    if keys.isna().any().any() or keys.duplicated().any():
        raise ValueError("Geometry requires unique non-null parcel keys")
    projected = features.to_crs(crs)
    records = []
    for (cohort, parcel_key), geometry in zip(
        keys.itertuples(index=False, name=None), projected.geometry
    ):
        area, ratio, compactness = np.nan, np.nan, np.nan
        if (
            geometry is not None and not geometry.is_empty
            and geometry.is_valid and geometry.area > 0 and geometry.length > 0
        ):
            rectangle = geometry.minimum_rotated_rectangle
            if rectangle.geom_type == "Polygon":
                coords = list(rectangle.exterior.coords)
                edges = [
                    float(np.hypot(coords[i + 1][0] - coords[i][0],
                                   coords[i + 1][1] - coords[i][1]))
                    for i in range(4)
                ]
                if min(edges) > 0:
                    area = geometry.area / 10000.0
                    ratio = max(edges) / min(edges)
                    compactness = 4.0 * np.pi * geometry.area / geometry.length**2
        records.append((cohort, parcel_key, area, ratio, compactness))
    metrics = pd.DataFrame(
        records, columns=[*PARCEL, "area_ha", "elongation_R", "compactness_C"]
    )
    result = parcels.merge(
        metrics, on=list(PARCEL), how="left", validate="one_to_one", indicator=True
    )
    if len(result) and result["_merge"].eq("left_only").all():
        raise ValueError("No parcel keys match between the audit and geometry layer")
    result = result.drop(columns="_merge")
    result["geometry_measured"] = result["elongation_R"].notna()
    return result


def write_parcel_audit(
    manifest_path: str | Path,
    links_path: str | Path,
    out_dir: str | Path,
    *,
    min_acquisitions: int = 3,
    date_column: str = "acquisition_date",
    splits: tuple[str, ...] = ("train", "val"),
    geometry_path: str | Path | None = None,
    geometry_id: str = "parcel_key",
    geometry_cohort: str = "cohort",
    metric_crs: str | None = None,
) -> dict:
    """Read inputs, write a small reproducible parcel audit to a fresh directory."""
    import hashlib
    import json

    dest = Path(out_dir)
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite parcel audit: {dest}")
    source = pd.read_csv(manifest_path, low_memory=False)
    if "split" in source:
        source = source.loc[source["split"].isin(splits)].copy()
    links = pd.read_csv(links_path, low_memory=False)
    if "partition" in links:
        links = links.loc[links["partition"].isin(splits)].copy()
    identifiers = source[list(SAMPLE)].drop_duplicates()
    links = links.merge(identifiers, on=list(SAMPLE), how="inner")
    parcels, observations = parcel_observations(
        source, links, date_column=date_column, min_acquisitions=min_acquisitions
    )
    if geometry_path is not None:
        if metric_crs is None:
            raise ValueError("--metric-crs is required when supplying geometry")
        parcels = attach_geometry(
            parcels, gpd.read_file(geometry_path),
            id_column=geometry_id, cohort_column=geometry_cohort,
            metric_crs=metric_crs,
        )
    def digest(path: str | Path) -> str:
        hasher = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
        return hasher.hexdigest()

    summary = {
        "n_parcels": len(parcels),
        "n_manifest_samples": len(source),
        "n_samples_with_parcel_link": int(
            links[list(SAMPLE)].drop_duplicates().shape[0]
        ),
        "n_temporally_eligible_parcels": int(parcels["eligible_for_temporal_review"].sum()),
        "n_linked_patch_observations": len(observations),
        "min_acquisitions": min_acquisitions,
        "date_column": date_column,
        "splits": list(splits),
        "geometry_measured": int(parcels["geometry_measured"].sum())
        if "geometry_measured" in parcels else None,
        "input_sha256": {
            name: digest(path)
            for name, path in (
                ("manifest", manifest_path), ("parcel_links", links_path),
                *((("geometry", geometry_path),) if geometry_path else ()),
            )
        },
        "notes": [
            "Only explicitly linked parcels are counted; missing links are not inferred.",
            "Temporal eligibility is based on distinct acquisition dates, not repeated patches.",
            "Optional pixel totals sum linked patch observations, not unique physical pixels.",
        ],
    }
    stage = dest.with_name(dest.name + ".tmp")
    if stage.exists():
        raise FileExistsError(f"Temporary output already exists: {stage}")
    stage.mkdir(parents=True, exist_ok=False)
    parcels.to_csv(stage / "parcel_summary.csv", index=False)
    if "class_id" in observations:
        associations = observations[
            ["cohort", "parcel_key", "class_id"]
        ].dropna().drop_duplicates()
        class_parcels = associations.merge(
            parcels, on=list(PARCEL), how="left", validate="many_to_one"
        )
        metrics = {
            "n_parcel_class_associations": ("parcel_key", "size"),
        }
        for column in ("area_ha", "elongation_R", "compactness_C"):
            if column in class_parcels:
                metrics[f"median_{column}"] = (column, "median")
        class_parcels.groupby("class_id", dropna=False).agg(**metrics).reset_index().to_csv(
            stage / "parcel_class_summary.csv", index=False
        )
    (stage / "audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    stage.rename(dest)
    return summary
