import json
import pandas as pd
import pytest
from sentinel_crop_seg.core.quality import cloud_phenology as audit

def histogram(**updates: int) -> str:
    counts = {str(label): 0 for label in range(12)}
    counts.update({str(label): value for label, value in updates.items()})
    return json.dumps(counts)

def observation(parcel: str, product: str, *, scl: str, correct: bool, status: str = "success", usable: bool = True, month: int = 4) -> dict[str, object]:
    return {
        "parcel_uid": parcel, "product_id": product, "status": status,
        "observation_usable": usable, "interior_pixel_count": 10,
        "scl_out_of_range_count_parcel_interior": 0,
        "scl_class_counts_parcel_interior_json": scl,
        "meanprob_matches_declared": correct, "majority_matches_declared": correct,
        "acquisition_date": f"2021-{month:02d}-15", "calendar_position": "INSIDE",
        "declared_class_name": "maize", "country": "DE", "country_year_tile_id": "DE_2021_32UMC",
        "stac_cloud_cover": 42.0, "meanprob_prediction_probability": 0.8,
        "mean_prediction_entropy": 0.4,
    }

def test_scl_histogram_reconciles_and_preserves_noncloud_classes():
    parsed = audit.parse_histogram(histogram(**{"0": 2, "3": 1, "7": 1, "8": 3, "9": 2, "10": 1}), 10, 0)
    assert parsed["scl_cloud_pct"] == pytest.approx(100 * 6 / 8)
    assert parsed["scl_3_pixels"] == 1
    assert parsed["scl_7_pixels"] == 1
    with pytest.raises(ValueError, match="does not equal"):
        audit.parse_histogram(histogram(**{"4": 9}), 10, 0)

def test_preparation_accounts_for_skipped_rows_and_scl_extremes():
    frame = pd.DataFrame([
        observation("p1", "a", scl=histogram(**{"4": 10}), correct=True),
        observation("p1", "b", scl=histogram(**{"8": 10}), correct=False),
        observation("p2", "a", scl=histogram(**{"4": 9}), correct=False, status="no_interior_pixels", usable=False),
    ])
    analysis, row_audit = audit.prepare_analysis_rows(frame)
    assert analysis["scl_cloud_group"].tolist() == ["exact_0_pct", "over_90_to_100_pct"]
    assert row_audit["disposition"].value_counts().to_dict() == {"included": 2, "not_success": 1}

def test_paired_extreme_difference_uses_only_repeated_parcels():
    frame = pd.DataFrame({
        "parcel_uid": ["p1", "p1", "p2", "p2", "unpaired"],
        "scl_cloud_group": ["exact_0_pct", "over_90_to_100_pct", "exact_0_pct", "over_90_to_100_pct", "over_90_to_100_pct"],
        "meanprob_concordance": [1., 0., 0., 1., 1.],
    })
    result = audit.paired_extreme_difference(frame, seed=7, repetitions=100).iloc[0]
    assert result.n_paired_parcels == 2
    assert result.mean_paired_difference_pct_points == pytest.approx(0)

def test_overlap_marks_missing_common_extreme_support():
    frame = pd.DataFrame({
        "parcel_uid": ["p1", "p2"], "product_id": ["a", "b"],
        "declared_class_name": ["maize", "maize"], "country_year_tile_id": ["unit_a", "unit_b"],
        "month": [4, 4], "calendar_position": ["INSIDE", "INSIDE"],
        "scl_cloud_group": ["exact_0_pct", "over_90_to_100_pct"],
    })
    result = audit.overlap_audit(frame)
    assert not result["has_zero_and_high_support"].any()
