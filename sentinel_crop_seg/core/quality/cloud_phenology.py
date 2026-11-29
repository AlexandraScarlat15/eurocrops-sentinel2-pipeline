"""Parcel-level cloud and phenology robustness analysis."""

from __future__ import annotations
from typing import Any
import json
import numpy as np
import pandas as pd

SCL_CLASSES = tuple(range(12))

VALID_SCL_CLASSES = tuple(range(1, 12))

CLOUD_SCL_CLASSES = (8, 9, 10)

CLOUD_GROUPS = ("exact_0_pct", "intermediate", "over_90_to_100_pct")

CALENDAR_ORDER = ("BEFORE", "INSIDE", "AFTER")

def parse_bool(value: Any) -> bool:
    return str(value).strip().casefold() in {"true", "1", "yes"}

def field(frame: pd.DataFrame, *names: str, required: bool = True) -> str | None:
    for name in names:
        if name in frame.columns:
            return name
    if required:
        raise ValueError(f"missing required column; expected one of {names}")
    return None

def ledger_parcel_column(frame: pd.DataFrame) -> str:
    return str(field(frame, "parcel_uid", "parcel_id"))

def cloud_group(value: float) -> str:
    if value == 0:
        return "exact_0_pct"
    if value > 90:
        return "over_90_to_100_pct"
    return "intermediate"

def cloud_bin(value: float) -> str:
    if value == 0:
        return "0%"
    left = int((value - 1e-12) // 10) * 10
    return f"({left}%, {left + 10}%]"

def parse_histogram(raw: Any, interior_count: Any, out_of_range: Any) -> dict[str, Any]:
    """Reconcile the persisted SCL 0--11 histogram to parcel-interior pixels."""
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
        interior = int(interior_count)
        outside = int(0 if pd.isna(out_of_range) else out_of_range)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("invalid SCL histogram or interior count") from exc
    if not isinstance(payload, dict) or interior <= 0 or outside < 0:
        raise ValueError("SCL histogram must be an object with positive interior count")
    counts: dict[int, int] = {}
    for label in SCL_CLASSES:
        if str(label) not in payload and label not in payload:
            raise ValueError(f"SCL histogram misses class {label}")
        value = payload.get(str(label), payload.get(label))
        if isinstance(value, bool) or int(value) != value or int(value) < 0:
            raise ValueError("SCL histogram contains an invalid count")
        counts[label] = int(value)
    if set(map(str, payload)) - set(map(str, SCL_CLASSES)):
        raise ValueError("SCL histogram contains an out-of-schema class")
    if sum(counts.values()) + outside != interior:
        raise ValueError("SCL histogram plus out-of-range pixels does not equal interior count")
    valid = sum(counts[label] for label in VALID_SCL_CLASSES)
    if valid <= 0:
        raise ValueError("parcel has no valid SCL 1--11 pixels")
    cloud = sum(counts[label] for label in CLOUD_SCL_CLASSES)
    dominant = max(SCL_CLASSES, key=lambda label: counts[label])
    return {
        "scl_cloud_pct": 100.0 * cloud / valid,
        "valid_scl_pixels": valid,
        "scl_cloud_pixels": cloud,
        "scl_out_of_range_pixels": outside,
        "scl_dominant_class_recomputed": dominant,
        **{f"scl_{label}_pixels": counts[label] for label in SCL_CLASSES},
    }

def prepare_analysis_rows(observations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep usable, reconciled rows for analysis and audit every excluded row."""
    parcel = ledger_parcel_column(observations)
    required = ["product_id", "status", "observation_usable", "interior_pixel_count", "scl_class_counts_parcel_interior_json", "meanprob_matches_declared"]
    absent = [name for name in required if name not in observations]
    if absent:
        raise ValueError(f"observation ledger lacks {absent}")
    out_column = field(observations, "scl_out_of_range_count_parcel_interior", required=False)
    rows: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    for index, row in observations.iterrows():
        identity = {"row_index": int(index), "parcel_uid": str(row[parcel]), "product_id": str(row["product_id"]), "status": str(row["status"])}
        if str(row["status"]) != "success":
            audit.append(identity | {"disposition": "not_success", "reason": "status is not success"})
            continue
        if not parse_bool(row["observation_usable"]):
            audit.append(identity | {"disposition": "not_usable", "reason": "observation_usable is false"})
            continue
        try:
            summary = parse_histogram(row["scl_class_counts_parcel_interior_json"], row["interior_pixel_count"], row[out_column] if out_column else 0)
        except ValueError as exc:
            audit.append(identity | {"disposition": "invalid_scl_histogram", "reason": str(exc)})
            continue
        record = row.to_dict()
        record["parcel_uid"] = str(row[parcel])
        record.update(summary)
        record["scl_cloud_group"] = cloud_group(float(summary["scl_cloud_pct"]))
        record["scl_cloud_bin"] = cloud_bin(float(summary["scl_cloud_pct"]))
        record["meanprob_concordance"] = float(parse_bool(row["meanprob_matches_declared"]))
        record["majority_concordance"] = float(parse_bool(row.get("majority_matches_declared", False)))
        record["month"] = int(pd.to_datetime(row["acquisition_date"], errors="raise").month) if "acquisition_date" in row else np.nan
        rows.append(record)
        audit.append(identity | {"disposition": "included", "reason": "success, usable, reconciled histogram"})
    return pd.DataFrame(rows), pd.DataFrame(audit)

def parcel_balanced(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    columns = groups + ["n_observations", "n_parcels", "n_products", "n_units", "parcel_balanced_concordance_pct", "raw_concordance_pct"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    work = frame.copy()
    unit = field(work, "country_year_tile_id", required=False)
    if unit is None:
        work["_unit"] = "not_recorded"; unit = "_unit"
    per_parcel = work.groupby(groups + ["parcel_uid"], dropna=False)["meanprob_concordance"].mean().rename("parcel_mean").reset_index()
    primary = per_parcel.groupby(groups, dropna=False).agg(n_parcels=("parcel_uid", "nunique"), parcel_balanced_concordance_pct=("parcel_mean", lambda x: 100 * x.mean())).reset_index()
    raw = work.groupby(groups, dropna=False).agg(n_observations=("product_id", "size"), n_products=("product_id", "nunique"), n_units=(unit, "nunique"), raw_concordance_pct=("meanprob_concordance", lambda x: 100 * x.mean())).reset_index()
    return raw.merge(primary, on=groups, how="inner")[columns]

def bootstrap_difference(frame: pd.DataFrame, group_column: str, left: str, right: str, seed: int, repetitions: int) -> dict[str, float]:
    """Parcel-cluster bootstrap of right minus left concordance in percentage points."""
    rng = np.random.default_rng(seed)
    values: dict[str, np.ndarray] = {}
    for group in (left, right):
        block = frame[frame[group_column] == group]
        values[group] = block.groupby("parcel_uid")["meanprob_concordance"].mean().to_numpy(float)
    if not len(values[left]) or not len(values[right]) or repetitions <= 0:
        return {"difference_pct_points": np.nan, "ci_low_pct_points": np.nan, "ci_high_pct_points": np.nan, "bootstrap_repetitions": repetitions}
    samples = rng.choice(values[right], (repetitions, len(values[right])), replace=True).mean(axis=1) - rng.choice(values[left], (repetitions, len(values[left])), replace=True).mean(axis=1)
    return {"difference_pct_points": float(100 * (values[right].mean() - values[left].mean())), "ci_low_pct_points": float(100 * np.quantile(samples, .025)), "ci_high_pct_points": float(100 * np.quantile(samples, .975)), "bootstrap_repetitions": repetitions}

def paired_extreme_difference(frame: pd.DataFrame, seed: int, repetitions: int) -> pd.DataFrame:
    per_parcel = frame[frame["scl_cloud_group"].isin(["exact_0_pct", "over_90_to_100_pct"])].groupby(["parcel_uid", "scl_cloud_group"])["meanprob_concordance"].mean().unstack("scl_cloud_group")
    if not {"exact_0_pct", "over_90_to_100_pct"}.issubset(per_parcel.columns):
        delta = np.array([], dtype=float)
    else:
        delta = ((per_parcel["over_90_to_100_pct"] - per_parcel["exact_0_pct"]).dropna() * 100).to_numpy(float)
    payload: dict[str, Any] = {"comparison": "over_90_to_100_pct_minus_exact_0_pct", "n_paired_parcels": int(len(delta)), "mean_paired_difference_pct_points": float(delta.mean()) if len(delta) else np.nan, "median_paired_difference_pct_points": float(np.median(delta)) if len(delta) else np.nan, "bootstrap_repetitions": repetitions}
    if len(delta) and repetitions:
        rng = np.random.default_rng(seed)
        samples = rng.choice(delta, (repetitions, len(delta)), replace=True).mean(axis=1)
        payload |= {"ci_low_pct_points": float(np.quantile(samples, .025)), "ci_high_pct_points": float(np.quantile(samples, .975))}
    else:
        payload |= {"ci_low_pct_points": np.nan, "ci_high_pct_points": np.nan}
    return pd.DataFrame([payload])

def temporal_summary(frame: pd.DataFrame, seed: int, repetitions: int) -> pd.DataFrame:
    populations = {"all_usable": frame, "exact_0_pct": frame[frame["scl_cloud_group"] == "exact_0_pct"], "low_scl_cloud_le_10_pct": frame[frame["scl_cloud_pct"] <= 10]}
    unit = field(frame, "country_year_tile_id", required=False)
    groups = ["declared_class_name", "month", "calendar_position"] + ([unit] if unit else [])
    pieces = []
    for name, subset in populations.items():
        table = parcel_balanced(subset, groups)
        if table.empty:
            continue
        table["population"] = name
        ci = bootstrap_by_groups(subset, groups, seed, repetitions)
        table = table.merge(ci, on=groups, how="left")
        pieces.append(table)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()

def bootstrap_by_groups(frame: pd.DataFrame, groups: list[str], seed: int, repetitions: int) -> pd.DataFrame:
    columns = groups + ["bootstrap_ci_low_pct", "bootstrap_ci_high_pct", "bootstrap_repetitions"]
    if frame.empty or repetitions <= 0:
        return pd.DataFrame(columns=columns)
    rng = np.random.default_rng(seed); rows = []
    for key, block in frame.groupby(groups, dropna=False, sort=True):
        values = block.groupby("parcel_uid")["meanprob_concordance"].mean().to_numpy(float)
        if not len(values):
            continue
        draws = rng.choice(values, (repetitions, len(values)), replace=True).mean(axis=1) * 100
        keys = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(groups, keys)) | {"bootstrap_ci_low_pct": float(np.quantile(draws, .025)), "bootstrap_ci_high_pct": float(np.quantile(draws, .975)), "bootstrap_repetitions": repetitions})
    return pd.DataFrame(rows, columns=columns)

def overlap_audit(analysis: pd.DataFrame) -> pd.DataFrame:
    unit = field(analysis, "country_year_tile_id", required=False)
    if analysis.empty or unit is None or "calendar_position" not in analysis:
        return pd.DataFrame(columns=["declared_class_name", "month", "calendar_position", "n_strata", "n_strata_with_zero_and_high"])
    groups = ["declared_class_name", unit, "month", "calendar_position"]
    table = analysis[analysis["scl_cloud_group"].isin(["exact_0_pct", "over_90_to_100_pct"])].groupby(groups + ["scl_cloud_group"]).agg(n_observations=("product_id", "size"), n_parcels=("parcel_uid", "nunique"), n_products=("product_id", "nunique")).reset_index()
    pivot = table.pivot(index=groups, columns="scl_cloud_group", values="n_observations").fillna(0).reset_index()
    for group in ("exact_0_pct", "over_90_to_100_pct"):
        if group not in pivot:
            pivot[group] = 0
    pivot["has_zero_and_high_support"] = (pivot["exact_0_pct"] > 0) & (pivot["over_90_to_100_pct"] > 0)
    return pivot
