"""Configurable temporal parcel-level label uncertainty analysis."""

from __future__ import annotations

import json

from dataclasses import dataclass

from typing import Any

import numpy as np

import pandas as pd

REGION_CORE = 'CORE_INSIDE'

REGION_NEAR_START = 'NEAR_START'

REGION_NEAR_END = 'NEAR_END'

REGION_BEFORE = 'BEFORE_WINDOW'

REGION_AFTER = 'AFTER_WINDOW'

REGION_NO_CALENDAR = 'NO_CALENDAR'

INSIDE_REGIONS = (REGION_CORE, REGION_NEAR_START, REGION_NEAR_END)

BOUNDARY_REGIONS = (REGION_NEAR_START, REGION_NEAR_END)

OUTSIDE_REGIONS = (REGION_BEFORE, REGION_AFTER)

@dataclass(frozen=True)
class PhenotypeThresholds:
    """Precommitted, explicit, configurable.  Reported as a sensitivity axis, not tuned.

    No threshold here was chosen by looking at an outcome; they are round, defensible
    defaults declared before measurement, and every one is a CLI option.
    """
    min_dates: int = 3
    inside_accuracy_high: float = 0.8
    outside_accuracy_low: float = 0.5
    core_accuracy_high: float = 0.8
    boundary_accuracy_low: float = 0.5
    min_boundary_observations: int = 2
    min_inside_observations: int = 3
    alternative_inside_accuracy_max: float = 0.2
    alternative_dominance_min: float = 0.8
    unstable_switch_rate_min: float = 0.5
    unstable_distinct_classes_min: int = 3
    difficult_accuracy_max: float = 0.5

PHENOTYPE_MISMATCH = 'TEMPORAL_MISMATCH_LIKE'

PHENOTYPE_BOUNDARY = 'BOUNDARY_SENSITIVE'

PHENOTYPE_ALTERNATIVE = 'CONSISTENT_ALTERNATIVE_CLASS'

PHENOTYPE_UNSTABLE = 'TEMPORALLY_UNSTABLE'

PHENOTYPE_DIFFICULT = 'GENERALLY_DIFFICULT'

PHENOTYPE_SHALLOW = 'INSUFFICIENT_TEMPORAL_DEPTH'

PHENOTYPE_NONE = 'NO_PHENOTYPE'

PHENOTYPE_PRIORITY = (PHENOTYPE_ALTERNATIVE, PHENOTYPE_MISMATCH, PHENOTYPE_BOUNDARY, PHENOTYPE_UNSTABLE, PHENOTYPE_DIFFICULT)

def _safe_fraction(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator

def summarize_parcel(group: pd.DataFrame, thresholds: PhenotypeThresholds) -> dict[str, Any]:
    """Collapse one parcel's observation sequence into a summary vector.

    Ordering is by ``acquisition_date`` then ``product_id`` so the prediction sequence and
    the switch count are deterministic rather than dependent on input row order.
    """
    ordered = group.sort_values(['acquisition_date', 'product_id'], kind='mergesort')
    n = len(ordered)
    true_class = int(ordered['true_class_id'].iloc[0])
    predicted = ordered['predicted_class_id'].astype(int).to_numpy()
    correct = predicted == true_class
    region = ordered['calendar_region'].to_numpy()
    in_inside = np.isin(region, INSIDE_REGIONS)
    in_boundary = np.isin(region, BOUNDARY_REGIONS)
    in_core = region == REGION_CORE
    in_outside = np.isin(region, OUTSIDE_REGIONS)
    wrong_inside = predicted[in_inside & ~correct]
    wrong_all = predicted[~correct]
    dominant_wrong = int(pd.Series(wrong_all).mode().iloc[0]) if wrong_all.size else None
    dominant_wrong_fraction = float(np.count_nonzero(wrong_all == dominant_wrong) / n) if dominant_wrong is not None else 0.0
    dominant_wrong_inside_fraction = float(np.count_nonzero(wrong_inside == int(pd.Series(wrong_inside).mode().iloc[0])) / max(1, int(in_inside.sum()))) if wrong_inside.size else 0.0
    dominant_predicted = int(pd.Series(predicted).mode().iloc[0])
    switches = int(np.count_nonzero(predicted[1:] != predicted[:-1]))
    switch_rate = _safe_fraction(switches, n - 1)
    accuracy_total = _safe_fraction(int(correct.sum()), n)
    accuracy_inside = _safe_fraction(int((correct & in_inside).sum()), int(in_inside.sum()))
    accuracy_core = _safe_fraction(int((correct & in_core).sum()), int(in_core.sum()))
    accuracy_boundary = _safe_fraction(int((correct & in_boundary).sum()), int(in_boundary.sum()))
    accuracy_outside = _safe_fraction(int((correct & in_outside).sum()), int(in_outside.sum()))

    def _num(value: Any, default: float=0.0) -> float:
        return default if value is None else float(value)
    matched: list[str] = []
    if n < thresholds.min_dates:
        matched.append(PHENOTYPE_SHALLOW)
    else:
        if int(in_inside.sum()) >= thresholds.min_inside_observations and accuracy_inside is not None and (accuracy_inside <= thresholds.alternative_inside_accuracy_max) and (dominant_wrong_inside_fraction >= thresholds.alternative_dominance_min):
            matched.append(PHENOTYPE_ALTERNATIVE)
        if accuracy_inside is not None and accuracy_inside >= thresholds.inside_accuracy_high and (int(in_outside.sum()) >= 1) and (accuracy_outside is not None) and (accuracy_outside <= thresholds.outside_accuracy_low):
            matched.append(PHENOTYPE_MISMATCH)
        if accuracy_core is not None and accuracy_core >= thresholds.core_accuracy_high and (int(in_boundary.sum()) >= thresholds.min_boundary_observations) and (accuracy_boundary is not None) and (accuracy_boundary <= thresholds.boundary_accuracy_low):
            matched.append(PHENOTYPE_BOUNDARY)
        if switch_rate is not None and switch_rate >= thresholds.unstable_switch_rate_min and (len(set(predicted.tolist())) >= thresholds.unstable_distinct_classes_min):
            matched.append(PHENOTYPE_UNSTABLE)
        if accuracy_total is not None and accuracy_total <= thresholds.difficult_accuracy_max and (not matched):
            matched.append(PHENOTYPE_DIFFICULT)
    primary = next((p for p in PHENOTYPE_PRIORITY if p in matched), None)
    if primary is None:
        primary = PHENOTYPE_SHALLOW if PHENOTYPE_SHALLOW in matched else PHENOTYPE_NONE
    summary = {'parcel_key': ordered['parcel_key'].iloc[0], 'cohort': ordered['cohort'].iloc[0], 'country': ordered['country'].iloc[0], 'partition': ordered['partition'].iloc[0], 'spatial_cell': ordered['spatial_cell'].iloc[0], 'true_class_id': true_class, 'true_class_name': ordered['true_class_name'].iloc[0], 'n_dates': n, 'n_inside': int(in_inside.sum()), 'n_core': int(in_core.sum()), 'n_boundary': int(in_boundary.sum()), 'n_outside': int(in_outside.sum()), 'n_correct': int(correct.sum()), 'accuracy_total': accuracy_total, 'accuracy_inside': accuracy_inside, 'accuracy_core': accuracy_core, 'accuracy_boundary': accuracy_boundary, 'accuracy_outside': accuracy_outside, 'dominant_predicted_class': dominant_predicted, 'dominant_wrong_class': dominant_wrong, 'dominant_wrong_fraction': dominant_wrong_fraction, 'dominant_wrong_inside_fraction': dominant_wrong_inside_fraction, 'n_prediction_switches': switches, 'prediction_switch_rate': switch_rate, 'temporal_consistency': _safe_fraction(int(np.count_nonzero(predicted == dominant_predicted)), n), 'n_distinct_predicted_classes': len(set(predicted.tolist())), 'consistently_wrong_inside': bool(int(in_inside.sum()) > 0 and (not correct[in_inside].any())), 'wrong_only_outside': bool(int(in_outside.sum()) > 0 and (not correct[in_outside].any()) and (int(in_inside.sum()) > 0) and correct[in_inside].all()), 'wrong_only_near_boundaries': bool(int(in_boundary.sum()) > 0 and (not correct[in_boundary].any()) and (int(in_core.sum()) > 0) and correct[in_core].all()), 'temporal_prediction_sequence': ','.join((str(int(v)) for v in predicted)), 'acquisition_date_sequence': ','.join((str(v) for v in ordered['acquisition_date'].tolist())), 'phenotype_primary': primary, 'phenotype_all_json': json.dumps(sorted(matched)), 'label_review_candidate': bool(PHENOTYPE_ALTERNATIVE in matched)}
    for optional in ('probability_true', 'probability_max', 'prediction_margin', 'entropy'):
        if optional in ordered.columns:
            summary[f'mean_{optional}'] = float(pd.to_numeric(ordered[optional], errors='coerce').mean())
    return summary

def summarize_parcels(long_table: pd.DataFrame, thresholds: PhenotypeThresholds) -> pd.DataFrame:
    if long_table.empty:
        return pd.DataFrame()
    rows = [summarize_parcel(group, thresholds) for _, group in long_table.groupby(['cohort', 'parcel_key'], sort=True)]
    return pd.DataFrame(rows)

REVIEW_NO_FLAG = 'NO_FLAG'

REVIEW_TEMPORAL_EXPLANATION = 'TEMPORAL_EXPLANATION'

REVIEW_UNSTABLE = 'TEMPORALLY_UNSTABLE'

REVIEW_ALTERNATIVE = 'CONSISTENT_ALTERNATIVE_CLASS'

REVIEW_HIGH_PRIORITY = 'HIGH_PRIORITY_REVIEW_CANDIDATE'

REVIEW_INSUFFICIENT = 'INSUFFICIENT_TEMPORAL_DEPTH'

REVIEW_LEVELS = (REVIEW_NO_FLAG, REVIEW_INSUFFICIENT, REVIEW_TEMPORAL_EXPLANATION, REVIEW_UNSTABLE, REVIEW_ALTERNATIVE, REVIEW_HIGH_PRIORITY)

@dataclass(frozen=True)
class ReviewThresholds:
    """Precommitted and configurable.  No threshold may be set to maximise flag count.

    ``min_dates_high_priority`` is deliberately higher than ``PhenotypeThresholds.min_dates``:
    promoting a parcel to the top level is a request for scarce human attention, and the
    measured depth distribution (median 4 dates overall but median 1 in oats) means a low
    bar would fill the queue with the cohort that can support the claim least.
    """
    min_dates_high_priority: int = 4
    min_inside_dates_high_priority: int = 3
    inside_accuracy_max: float = 0.2
    dominant_alternative_min: float = 0.8
    min_mean_margin: float = 0.2
    base_rate_ratio_min: float = 2.0
    unstable_switch_rate_min: float = 0.5
    unstable_distinct_classes_min: int = 3

    def provenance(self) -> dict[str, Any]:
        return {field: getattr(self, field) for field in self.__dataclass_fields__}

def confusion_base_rate(long_table: pd.DataFrame, *, inside_only: bool=True) -> pd.DataFrame:
    """P(predicted = B | true = A) over out-of-fold observations, per (A, B).

    This is the control that stops a model's systematic confusion being read as a property
    of an individual parcel.  If the model calls 30% of all true barley inside the barley
    window wheat, then a barley parcel called wheat is at the base rate and carries no
    parcel-specific information; only a parcel whose alternative class is far ABOVE the base
    rate is evidence about that parcel.

    Restricted to in-calendar observations by default, because out-of-window confusion has
    its own explanation and pooling the two would raise every base rate and mask real cases.
    """
    for column in ('true_class_id', 'predicted_class_id', 'calendar_region'):
        if column not in long_table.columns:
            raise ValueError(f'long_table missing column {column!r}')
    frame = long_table
    if inside_only:
        frame = frame[frame['calendar_region'].isin(INSIDE_REGIONS)]
    if frame.empty:
        return pd.DataFrame(columns=['true_class_id', 'predicted_class_id', 'n', 'n_true', 'base_rate'])
    counts = frame.groupby(['true_class_id', 'predicted_class_id']).size().rename('n').reset_index()
    totals = counts.groupby('true_class_id')['n'].sum().rename('n_true').reset_index()
    out = counts.merge(totals, on='true_class_id', how='left')
    out['base_rate'] = out['n'] / out['n_true']
    return out

def classify_review_levels(summaries: pd.DataFrame, *, thresholds: ReviewThresholds, base_rates: pd.DataFrame | None=None) -> pd.DataFrame:
    """Assign one warning level per parcel from its OWN out-of-fold temporal sequence.

    Under K=6 / R=1 each parcel has exactly one out-of-fold model, so "consistent" can only
    mean consistent ACROSS DATES.  The ladder is therefore built from the per-parcel date
    sequence, never from agreement between models.

    Order of adjudication, and the reason for it:

    1. depth veto -- below ``min_dates_high_priority`` a parcel cannot support a consistency
       claim, so it is ``INSUFFICIENT_TEMPORAL_DEPTH`` and goes no further;
    2. temporal veto -- if the parcel is right inside its calendar and wrong only outside it
       (or only near the window edges), the error is explained by acquisition timing and the
       level is ``TEMPORAL_EXPLANATION``.  This runs BEFORE any label-level so a
       calendar-explained parcel can never reach the review queue;
    3. instability -- predictions switching repeatedly inside the calendar mean an ambiguous
       or mixed parcel, which is NOT a label error and is reported as its own level;
    4. a single alternative class dominating inside the calendar is
       ``CONSISTENT_ALTERNATIVE_CLASS``;
    5. only that, plus adequate depth, adequate confidence margin and a dominance at least
       ``base_rate_ratio_min`` times the model's own confusion base rate, is
       ``HIGH_PRIORITY_REVIEW_CANDIDATE``.

    The returned ``review_level`` is a request for human inspection.  Nothing in this module
    relabels, deletes or down-weights a parcel, and no level asserts the declared label is
    wrong.
    """
    if summaries.empty:
        return summaries.assign(review_level=pd.Series(dtype=object))
    frame = summaries.copy()
    rate_lookup: dict[tuple[int, int], float] = {}
    if base_rates is not None and (not base_rates.empty):
        rate_lookup = {(int(r.true_class_id), int(r.predicted_class_id)): float(r.base_rate) for r in base_rates.itertuples()}
    levels: list[str] = []
    ratios: list[float | None] = []
    reasons: list[str] = []
    for row in frame.itertuples():
        n_dates = int(getattr(row, 'n_dates', 0))
        inside = int(getattr(row, 'n_inside', 0))
        accuracy_inside = getattr(row, 'accuracy_inside', None)
        dominance = float(getattr(row, 'dominant_wrong_inside_fraction', 0.0) or 0.0)
        margin = getattr(row, 'mean_prediction_margin', None)
        alternative = getattr(row, 'dominant_wrong_class', None)
        true_class = int(getattr(row, 'true_class_id'))
        base = rate_lookup.get((true_class, int(alternative)) if alternative is not None and (not pd.isna(alternative)) else (true_class, -1))
        ratio = dominance / base if base not in (None, 0.0) else None
        ratios.append(ratio)
        if n_dates < thresholds.min_dates_high_priority:
            levels.append(REVIEW_INSUFFICIENT)
            reasons.append(f'n_dates={n_dates} < {thresholds.min_dates_high_priority}')
            continue
        if bool(getattr(row, 'wrong_only_outside', False)) or bool(getattr(row, 'wrong_only_near_boundaries', False)):
            levels.append(REVIEW_TEMPORAL_EXPLANATION)
            reasons.append('errors confined to out-of-calendar or near-boundary dates')
            continue
        switch_rate = getattr(row, 'prediction_switch_rate', None)
        distinct = int(getattr(row, 'n_distinct_predicted_classes', 1))
        if switch_rate is not None and (not pd.isna(switch_rate)) and (float(switch_rate) >= thresholds.unstable_switch_rate_min) and (distinct >= thresholds.unstable_distinct_classes_min):
            levels.append(REVIEW_UNSTABLE)
            reasons.append(f'switch_rate={float(switch_rate):.2f}, {distinct} distinct classes')
            continue
        consistent = inside >= thresholds.min_inside_dates_high_priority and accuracy_inside is not None and (not pd.isna(accuracy_inside)) and (float(accuracy_inside) <= thresholds.inside_accuracy_max) and (dominance >= thresholds.dominant_alternative_min)
        if not consistent:
            levels.append(REVIEW_NO_FLAG)
            reasons.append('no single alternative class dominates inside the calendar')
            continue
        enough_margin = margin is None or pd.isna(margin) or float(margin) >= thresholds.min_mean_margin
        above_base_rate = ratio is None or ratio >= thresholds.base_rate_ratio_min
        if enough_margin and above_base_rate:
            levels.append(REVIEW_HIGH_PRIORITY)
            reasons.append(f'dominance={dominance:.2f}' + (f', {ratio:.1f}x base rate' if ratio is not None else ', base rate unmeasured'))
        else:
            levels.append(REVIEW_ALTERNATIVE)
            reasons.append('consistent alternative but ' + ('margin below threshold' if not enough_margin else "at the model's base rate"))
    frame['review_level'] = levels
    frame['base_rate_ratio'] = ratios
    frame['review_reason'] = reasons
    frame['requires_human_review'] = frame['review_level'] == REVIEW_HIGH_PRIORITY
    return frame

def deduplicate_observations(long_table: pd.DataFrame, *, rule: str='max_pixels') -> pd.DataFrame:
    """One observation per (parcel, acquisition_date).

    A parcel can fall inside several overlapping 256x256 windows (stride 128), so the same
    physical fact can appear more than once on one date.  ``max_pixels`` keeps the window
    that sees the most of the parcel -- the most complete footprint -- with the window id
    as a deterministic tie-break.  ``first_window`` keeps the lexicographically first.
    """
    keys = ['cohort', 'parcel_key', 'acquisition_date']
    if rule == 'first_window':
        ordered = long_table.sort_values(keys + ['window_id'], kind='mergesort')
    elif rule == 'max_pixels':
        ordered = long_table.sort_values(keys + ['parcel_pixels_reconstructed', 'window_id'], ascending=[True, True, True, False, True], kind='mergesort')
    else:
        raise ValueError(f'Unknown duplicate rule {rule!r}')
    counts = ordered.groupby(keys, as_index=False).size().rename(columns={'size': 'n_duplicate_window_views'})
    kept = ordered.drop_duplicates(subset=keys, keep='first')
    return kept.merge(counts, on=keys, how='left')

BEHAVIOR_SHALLOW = 'INSUFFICIENT_TEMPORAL_DEPTH'

BEHAVIOR_CONSISTENT_CONTRADICTION = 'CONSISTENT_CONTRADICTION'

BEHAVIOR_UNSTABLE = 'TEMPORALLY_UNSTABLE'

BEHAVIOR_STABLE_CORRECT = 'STABLE_CORRECT'

BEHAVIOR_MIXED = 'MIXED_PARTIALLY_CORRECT'

BEHAVIOR_PRIORITY = (BEHAVIOR_SHALLOW, BEHAVIOR_CONSISTENT_CONTRADICTION, BEHAVIOR_UNSTABLE, BEHAVIOR_STABLE_CORRECT, BEHAVIOR_MIXED)

@dataclass(frozen=True)
class ReportThresholds:
    """Every number the report categorises on, declared in one place.

    ``min_dates`` and the two instability thresholds are inherited verbatim from
    ``parcel_temporal.PhenotypeThresholds`` so the report cannot drift from the pipeline
    that produced its inputs.  The two confidence levels are the 0.90 / 0.95 pair already
    used in the measured results these tables reproduce; both are reported side by side
    precisely so neither is presented as the threshold.  None of these may be moved to
    change how a result reads -- they are inputs to the measurement, not outputs of it.
    """
    min_dates: int = 3
    unstable_switch_rate_min: float = 0.5
    unstable_distinct_classes_min: int = 3
    confidence_high: float = 0.9
    confidence_very_high: float = 0.95
    depth_ladder: tuple[int, ...] = (1, 2, 3, 5, 8)

    def provenance(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

def _mean_probabilities(value: Any, num_classes: int) -> np.ndarray | None:
    """Parse one ``mean_class_probabilities_json`` cell into a dense vector."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        parsed = json.loads(value) if isinstance(value, str) else dict(value)
    except (TypeError, ValueError):
        return None
    out = np.zeros(num_classes, dtype=np.float64)
    for key, probability in parsed.items():
        index = int(key)
        if 0 <= index < num_classes:
            out[index] = float(probability)
    return out

def derive_confidence_columns(frame: pd.DataFrame, *, num_classes: int=11) -> pd.DataFrame:
    """Add the four observation-level score columns from the stored probability vector.

    The names are exactly the optional columns ``parcel_temporal.summarize_parcel``
    already averages -- ``probability_true``, ``probability_max``, ``prediction_margin``,
    ``entropy`` -- so deriving them here makes the existing summariser emit the
    corresponding ``mean_*`` fields with no change to that function.

    ``probability_max`` is the interior-mean probability of the model's top class.  It is
    a measured score, NOT a calibrated probability: no calibration was fitted or
    evaluated anywhere in this protocol, so it must never be reported as one.
    """
    work = frame.copy()
    source = 'mean_class_probabilities_json'
    if source not in work.columns:
        return work
    vectors = [_mean_probabilities(v, num_classes) for v in work[source]]
    true_ids = pd.to_numeric(work['true_class_id'], errors='coerce').to_numpy()
    probability_true: list[float | None] = []
    probability_max: list[float | None] = []
    margin: list[float | None] = []
    entropy: list[float | None] = []
    for vector, true_id in zip(vectors, true_ids):
        if vector is None or not np.isfinite(true_id):
            probability_true.append(None)
            probability_max.append(None)
            margin.append(None)
            entropy.append(None)
            continue
        ordered = np.sort(vector)[::-1]
        index = int(true_id)
        probability_true.append(float(vector[index]) if 0 <= index < vector.size else None)
        probability_max.append(float(ordered[0]))
        margin.append(float(ordered[0] - ordered[1]) if ordered.size > 1 else float(ordered[0]))
        positive = np.clip(vector, 1e-12, 1.0)
        entropy.append(float(-np.sum(positive * np.log(positive))))
    work['probability_true'] = probability_true
    work['probability_max'] = probability_max
    work['prediction_margin'] = margin
    work['entropy'] = entropy
    return work

def assign_behavior(summaries: pd.DataFrame, thresholds: ReportThresholds) -> pd.DataFrame:
    """One mutually exclusive ``behavior_category`` plus orthogonal boolean flags.

    The category is a partition of the parcel-fold vectors, so its counts sum to the
    total.  The flags are deliberately NOT a partition: they answer the specific questions
    the supervisors asked ("all dates disagree at >= 0.90", "same alternative at every
    date at >= 0.95") and those populations legitimately overlap categories.  Reporting
    both shapes avoids the usual error of forcing overlapping questions into one column.
    """
    if summaries.empty:
        return summaries
    frame = summaries.copy()
    n_dates = frame['n_dates'].astype(int)
    distinct = frame['n_distinct_predicted_classes'].astype(int)
    switch = pd.to_numeric(frame['prediction_switch_rate'], errors='coerce')
    correct = frame['n_correct'].astype(int)
    shallow = n_dates < thresholds.min_dates
    all_wrong = correct == 0
    same_alternative = all_wrong & (distinct == 1)
    unstable = (distinct >= thresholds.unstable_distinct_classes_min) | (switch.fillna(0.0) >= thresholds.unstable_switch_rate_min)
    all_correct = correct == n_dates
    category = np.where(shallow, BEHAVIOR_SHALLOW, np.where(same_alternative, BEHAVIOR_CONSISTENT_CONTRADICTION, np.where(unstable, BEHAVIOR_UNSTABLE, np.where(all_correct, BEHAVIOR_STABLE_CORRECT, BEHAVIOR_MIXED))))
    frame['behavior_category'] = category
    deep = ~shallow
    frame['deep_enough'] = deep
    frame['all_dates_disagree'] = deep & all_wrong
    frame['same_alternative_every_date'] = deep & same_alternative
    frame['temporally_mixed'] = deep & (distinct >= 2)
    frame['ge3_predicted_classes'] = deep & (distinct >= 3)
    frame['ge4_predicted_classes'] = deep & (distinct >= 4)
    frame['switch_fraction_ge_half'] = deep & (switch.fillna(0.0) >= 0.5)
    if 'mean_probability_max' in frame.columns:
        confidence = pd.to_numeric(frame['mean_probability_max'], errors='coerce')
    else:
        confidence = pd.Series(np.nan, index=frame.index, dtype=float)
    for label, level in (('090', thresholds.confidence_high), ('095', thresholds.confidence_very_high)):
        high = (confidence >= level).fillna(False)
        frame[f'confident_{label}'] = high
        frame[f'all_dates_disagree_conf{label}'] = frame['all_dates_disagree'] & high
        frame[f'same_alternative_conf{label}'] = frame['same_alternative_every_date'] & high
        frame[f'ge3_classes_conf{label}'] = frame['ge3_predicted_classes'] & high
        frame[f'confident_temporally_mixed_{label}'] = frame['temporally_mixed'] & high
    return frame


def analyze_oof_observations(
    observations,
    *,
    folds=6,
    min_parcel_pixels=30,
    phenotype=None,
    report=None,
    review=None,
):
    """Analyze held-out development parcel observations without changing labels."""

    phenotype = phenotype or PhenotypeThresholds()
    report = report or ReportThresholds()
    review = review or ReviewThresholds()

    required = {
        "dataset", "sample_id", "cohort", "parcel_key",
        "physical_parcel_id", "partition", "run_id",
        "country", "spatial_cell", "window_id",
        "acquisition_date", "product_id",
        "true_class_id", "true_class_name",
        "predicted_class_id", "calendar_region",
        "parcel_pixels_reconstructed",
    }

    missing = required - set(observations.columns)

    if missing:
        raise ValueError(f"Missing observation columns: {sorted(missing)}")

    data = observations.copy()

    if data[list(required)].isna().any().any():
        raise ValueError("Missing required observation metadata")

    if not data["partition"].isin(["train", "val"]).all():
        raise ValueError("OOF analysis accepts development data only")

    if set(data["run_id"]) != {f"r0f{i}" for i in range(folds)}:
        raise ValueError("Unexpected or incomplete OOF fold coverage")

    data["acquisition_date"] = pd.to_datetime(
        data["acquisition_date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")

    pixels = pd.to_numeric(
        data["parcel_pixels_reconstructed"], errors="raise"
    )

    data["parcel_pixels_reconstructed"] = pixels

    data = data.loc[pixels >= min_parcel_pixels].copy()

    if data.empty:
        raise ValueError("No eligible parcel observations")

    data = derive_confidence_columns(data)

    # A parcel must belong to a single OOF model and partition.
    keys = ["cohort", "parcel_key"]

    counts = data.groupby(keys)[[
        "run_id", "partition", "true_class_id", "physical_parcel_id"
    ]].nunique()

    ambiguous = set(counts[counts.gt(1).any(axis=1)].index)

    cross_cohort = data.groupby(
        "physical_parcel_id"
    )["cohort"].nunique()

    affected = data.loc[
        data["physical_parcel_id"].isin(
            cross_cohort[cross_cohort > 1].index
        ),
        keys,
    ]

    ambiguous.update(map(tuple, affected.to_numpy()))

    identities = pd.MultiIndex.from_frame(data[keys])

    accepted = data.loc[~identities.isin(ambiguous)].copy()

    if accepted.empty:
        raise ValueError("No unambiguous parcel observations")

    # Retain one observation per parcel and acquisition date.
    dedup = deduplicate_observations(
        accepted, rule="max_pixels"
    )

    summaries = summarize_parcels(dedup, phenotype)
    behavior = assign_behavior(summaries, report)

    rates = confusion_base_rate(dedup)

    levels = classify_review_levels(
        behavior,
        thresholds=review,
        base_rates=rates,
    )

    # Missing measured evidence cannot justify the highest review level.
    margin = pd.to_numeric(
        levels.get(
            "mean_prediction_margin",
            pd.Series(index=levels.index, dtype=float),
        ),
        errors="coerce",
    )

    veto = (
        levels["review_level"].eq(REVIEW_HIGH_PRIORITY)
        & (margin.isna() | levels["base_rate_ratio"].isna())
    )

    levels.loc[veto, "review_level"] = REVIEW_ALTERNATIVE
    levels.loc[veto, "requires_human_review"] = False
    levels.loc[veto, "review_reason"] = (
        "Insufficient measured margin or confusion base rate"
    )

    links = accepted[[
        "cohort", "parcel_key", "dataset", "sample_id", "partition"
    ]].drop_duplicates()

    links = links.assign(admissible_min_pixels=True)

    return levels, links


from datetime import date

from pathlib import Path

from typing import Mapping

NUM_CLASSES = 11

CLASS_NAMES = {0: 'background', 1: 'maize', 2: 'rapeseed', 3: 'wheat', 4: 'barley', 5: 'oats', 6: 'sunflower', 7: 'sugar_beet', 8: 'soybean', 9: 'potato', 10: 'pasture'}

def prediction_summary(logits: Any, interior: np.ndarray, *, probabilities: np.ndarray | None=None, hard: np.ndarray | None=None) -> dict[str, Any]:
    """Summarise parcel-core predictions, optionally reusing batch softmax arrays.

    Precomputed arrays must come from the same logits; this allows efficient
    multiple-parcel measurements without recomputing softmax for every polygon.
    The default behaviour remains backward-compatible with existing callers.
    """
    import torch
    if probabilities is None:
        probabilities = torch.softmax(logits, dim=0).detach().cpu().numpy()
    if hard is None:
        hard = np.argmax(probabilities, axis=0)
    if probabilities.ndim != 3 or probabilities.shape[1:] != interior.shape:
        raise ValueError('Parcel probabilities/interior shape mismatch')
    if hard.shape != interior.shape:
        raise ValueError('Parcel argmax/interior shape mismatch')
    if not interior.any():
        return {'status': 'no_interior_pixels'}
    values = hard[interior]
    counts = np.bincount(values, minlength=probabilities.shape[0])
    fractions = counts / counts.sum()
    mean_probabilities = probabilities[:, interior].mean(axis=1)
    entropy = -np.sum(probabilities[:, interior] * np.log(np.clip(probabilities[:, interior], 1e-12, 1.0)), axis=0).mean()
    majority = int(np.argmax(counts))
    meanprob = int(np.argmax(mean_probabilities))
    return {'status': 'success', 'prediction_class_counts_json': json.dumps({str(i): int(v) for i, v in enumerate(counts)}, sort_keys=True), 'prediction_class_fractions_json': json.dumps({str(i): float(v) for i, v in enumerate(fractions)}, sort_keys=True), 'mean_class_probabilities_json': json.dumps({str(i): float(v) for i, v in enumerate(mean_probabilities)}, sort_keys=True), 'majority_prediction_id': majority, 'majority_prediction_name': CLASS_NAMES.get(majority, str(majority)), 'majority_prediction_fraction': float(fractions[majority]), 'meanprob_prediction_id': meanprob, 'meanprob_prediction_name': CLASS_NAMES.get(meanprob, str(meanprob)), 'meanprob_prediction_probability': float(mean_probabilities[meanprob]), 'aggregation_rules_agree': bool(majority == meanprob), 'mean_prediction_entropy': float(entropy)}

CLASS_TO_CALENDAR_CROP = {'maize': 'Maize', 'rapeseed': 'Rapeseed', 'wheat': 'Wheat', 'barley': 'Barley', 'oats': 'Oats', 'sunflower': 'Sunflower', 'sugar_beet': 'Sugar beet', 'soybean': 'Soybean', 'potato': 'Potato'}

PASTURE_CALENDAR_COMPONENTS = ('Grassland / pasture', 'Arable grass', 'Clover', 'Lucerne / alfalfa')

def normalize_text(value: Any) -> str:
    return '' if value is None else str(value).strip().lower()

def load_calendar(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {'country', 'crop', 'start', 'end'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'Calendar {path} missing columns: {sorted(missing)}')
    return frame

def build_calendar_lookup(calendar: pd.DataFrame) -> dict[tuple[str, str], tuple[str, str]]:
    """Country x crop -> (MM-DD start, MM-DD end).  Duplicate rules are a hard error.

    Same contract as ``scripts/run_multicountry_temporal_quality_experiment.py``.
    """
    work = calendar.copy()
    work['_country'] = work['country'].map(normalize_text)
    work['_crop'] = work['crop'].map(normalize_text)
    duplicated = work.duplicated(['_country', '_crop'], keep=False)
    if duplicated.any():
        raise ValueError('Calendar contains duplicate country x crop rules:\n' + work.loc[duplicated, ['country', 'crop', 'start', 'end']].to_string(index=False))
    return {(r['_country'], r['_crop']): (str(r['start']), str(r['end'])) for _, r in work.iterrows()}

def date_from_year_and_mmdd(year: int, mmdd: str) -> date:
    parts = str(mmdd).strip().split('-')
    if len(parts) == 2:
        return date(int(year), int(parts[0]), int(parts[1]))
    if len(parts) == 3:
        return date(int(year), int(parts[1]), int(parts[2]))
    raise ValueError(f'Unsupported calendar date format: {mmdd!r}')

COUNTRY_CALENDAR_ALIASES: dict[str, tuple[str, ...]] = {'AT': ('AT', 'Austria'), 'CZ': ('CZ', 'Czechia', 'Czech Republic'), 'DE': ('DE', 'Germany'), 'FR': ('FR', 'France'), 'SK': ('SK', 'Slovakia')}

def _calendar_lookup(lookup: Mapping[tuple[str, str], tuple[str, str]], country_code: str, crop: str) -> tuple[str, str] | None:
    """Resolve one (country, crop) rule, trying every accepted spelling of the country."""
    for alias in COUNTRY_CALENDAR_ALIASES.get(str(country_code).upper(), ()):
        found = lookup.get((normalize_text(alias), normalize_text(crop)))
        if found is not None:
            return found
    return None

def calendar_window_for(lookup: Mapping[tuple[str, str], tuple[str, str]], *, country_code: str, class_name: str, year: int) -> tuple[date, date] | None:
    """Resolve a (start, end) window, applying the project's class-10 intersection rule."""
    if str(country_code).upper() not in COUNTRY_CALENDAR_ALIASES:
        return None
    if class_name == 'pasture':
        windows = []
        for component in PASTURE_CALENDAR_COMPONENTS:
            found = _calendar_lookup(lookup, country_code, component)
            if found is not None:
                windows.append((date_from_year_and_mmdd(year, found[0]), date_from_year_and_mmdd(year, found[1])))
        if not windows:
            return None
        return (max((w[0] for w in windows)), min((w[1] for w in windows)))
    crop = CLASS_TO_CALENDAR_CROP.get(class_name)
    if crop is None:
        return None
    found = _calendar_lookup(lookup, country_code, crop)
    if found is None:
        return None
    return (date_from_year_and_mmdd(year, found[0]), date_from_year_and_mmdd(year, found[1]))

def classify_calendar(acquisition: date, start: date | None, end: date | None, *, boundary_days: int) -> dict[str, Any]:
    """Classify one observation against a crop-calendar window.

    ``NEAR_START`` / ``NEAR_END`` are strictly INSIDE the window, within ``boundary_days``
    of the respective edge, so ``inside = core + near_start + near_end`` is a partition and
    ``before`` / ``after`` are unambiguously outside.  When the window is shorter than
    ``2 * boundary_days`` both edges can apply; the nearer edge wins and a start/end tie
    resolves to ``NEAR_START``.  ``boundary_days`` is never fixed silently -- it is a CLI
    option and a declared sensitivity axis.
    """
    if start is None or end is None:
        return {'calendar_start': None, 'calendar_end': None, 'inside_calendar': None, 'calendar_region': REGION_NO_CALENDAR, 'signed_days_to_window': None, 'abs_days_to_window': None, 'days_to_start': None, 'days_to_end': None}
    days_to_start = (acquisition - start).days
    days_to_end = (acquisition - end).days
    inside = days_to_start >= 0 and days_to_end <= 0
    if days_to_start < 0:
        region = REGION_BEFORE
        signed = days_to_start
    elif days_to_end > 0:
        region = REGION_AFTER
        signed = days_to_end
    else:
        signed = 0
        from_start = days_to_start
        from_end = -days_to_end
        near_start = from_start <= boundary_days
        near_end = from_end <= boundary_days
        if near_start and near_end:
            region = REGION_NEAR_START if from_start <= from_end else REGION_NEAR_END
        elif near_start:
            region = REGION_NEAR_START
        elif near_end:
            region = REGION_NEAR_END
        else:
            region = REGION_CORE
    return {'calendar_start': start.isoformat(), 'calendar_end': end.isoformat(), 'inside_calendar': bool(inside), 'calendar_region': region, 'signed_days_to_window': int(signed), 'abs_days_to_window': int(min(abs(days_to_start), abs(days_to_end))), 'days_to_start': int(days_to_start), 'days_to_end': int(days_to_end)}

def parcel_prediction_rows(row, fid_raster, labels, logits, *, probabilities, hard, cfg, calendar):
    """Return ONLY supervised pixels in the 1px physical parcel core."""
    included = (fid_raster > 0) & (labels > 0) & (labels < NUM_CLASSES)
    if not included.any():
        return
    for code in np.unique(fid_raster[included]):
        core = included & (fid_raster == code)
        pixels = int(core.sum())
        if pixels < cfg['min_parcel_pixels']:
            continue
        gt_classes, counts = np.unique(labels[core], return_counts=True)
        if len(gt_classes) != 1:
            continue
        truth = int(gt_classes[0])
        stats = prediction_summary(logits, core, probabilities=probabilities, hard=hard)
        pred = stats['majority_prediction_id'] if cfg['aggregation_rule'] == 'majority' else stats['meanprob_prediction_id']
        name = CLASS_NAMES[truth]
        acquired = date.fromisoformat(str(row['acquisition_date'])[:10])
        country = str(row['country']) if str(row['country']) in COUNTRY_CALENDAR_ALIASES else str(row['cohort'])[:2]
        window = calendar_window_for(calendar, country_code=country, class_name=name, year=acquired.year)
        start, end = window if window is not None else (None, None)
        subset = str(row['vector_subset'])
        identity = f'{subset}|fid={int(code) - 1}'
        yield {'run_id': f"r0f{int(row['outer_fold_id'])}", 'cohort': str(row['cohort']), 'source_cohort': str(row['cohort']), 'parcel_key': identity, 'physical_parcel_id': identity, 'country': country, 'partition': str(row['source_partition']), 'spatial_cell': str(row['cell_id']), 'window_id': str(row['window_id']), 'dataset': str(row['dataset']), 'sample_id': str(row['sample_id']), 'source_fid': int(code) - 1, 'product_id': str(row['product_id']), 'acquisition_date': acquired.isoformat(), 'true_class_id': truth, 'true_class_name': name, 'predicted_class_id': int(pred), 'predicted_class_name': CLASS_NAMES[int(pred)], 'parcel_pixels_reconstructed': pixels, 'parcel_interior_pixels': pixels, 'prediction_aggregation_rule': cfg['aggregation_rule'], **stats, 'calendar_crop': CLASS_TO_CALENDAR_CROP.get(name), 'calendar_boundary_days': cfg['calendar_boundary_days'], **classify_calendar(acquired, start, end, boundary_days=cfg['calendar_boundary_days'])}


def _require_consensus(condition, message):
    if not condition:
        raise ValueError(message)

def classify_test_sequence(predictions: pd.DataFrame, *, folds=6, min_dates=3) -> dict:
    """Pre-frozen, mutually exclusive parcel agreement categories.

    Input: exactly one row per *physical parcel and distinct acquisition date*.
    The six class IDs were obtained separately from the same parcel interior.
    """
    model_cols = [f'r0f{i}' for i in range(folds)]
    _require_consensus(not predictions.empty, 'Empty parcel sequence')
    _require_consensus(predictions['acquisition_date'].is_unique, 'Duplicate acquisitions: deduplicate BEFORE agreement classification')
    _require_consensus(len(predictions) >= min_dates, 'Insufficient temporal depth')
    _require_consensus(predictions['true_class_id'].nunique() == 1, 'Conflicting parcel labels')
    values = predictions[model_cols].to_numpy(dtype=np.int64)
    gt = int(predictions['true_class_id'].iloc[0])
    _require_consensus(np.all((values >= 0) & (values < NUM_CLASSES)), 'Invalid class prediction')
    unanimous_date = (values == values[:, :1]).all(axis=1)
    date_same_reference = unanimous_date & (values[:, 0] == gt)
    date_same_wrong = unanimous_date & (values[:, 0] != gt)
    if bool(date_same_reference.all()):
        behavior = 'UNANIMOUS_REFERENCE_ALL_DATES'
        alternative = None
    elif bool(date_same_wrong.all()) and len(set(map(int, values[:, 0]))) == 1:
        behavior = 'SAME_UNANIMOUS_NONREFERENCE_ALL_DATES'
        alternative = int(values[0, 0])
    else:
        behavior = 'ALL_OTHER_PATTERNS'
        alternative = None
    every_model_wrong_every_date = bool((values != gt).all())
    model_time = []
    for j, run_id in enumerate(model_cols):
        seq = values[:, j]
        model_time.append({'run_id': run_id, 'all_correct': bool((seq == gt).all()), 'all_wrong': bool((seq != gt).all()), 'all_same_wrong': bool((seq != gt).all() and len(set(seq)) == 1), 'n_distinct_predicted': int(len(set(seq)))})
    return {'behavior': behavior, 'consistent_alternative_id': alternative, 'n_dates': len(predictions), 'true_class_id': gt, 'n_dates_unanimous': int(unanimous_date.sum()), 'n_dates_unanimous_correct': int(date_same_reference.sum()), 'n_dates_unanimous_wrong': int(date_same_wrong.sum()), 'all_models_wrong_every_date': every_model_wrong_every_date, 'mean_modal_vote_share': float(np.mean([np.bincount(row, minlength=NUM_CLASSES).max() / folds for row in values])), 'model_time': model_time}


def analyze_test_consensus(
    observations, *, folds=6, min_dates=3, mixed_ids=()
):
    """Compare all models on identical independent test parcel views."""

    data = observations.copy()

    if not data["partition"].eq("test").all():
        raise ValueError("Consensus requires independent test observations")

    models = [f"r0f{i}" for i in range(folds)]

    if set(data["run_id"]) != set(models):
        raise ValueError("Incomplete model coverage")

    keys = [
        "physical_parcel_id", "cohort", "true_class_id",
        "acquisition_date", "dataset", "sample_id",
        "parcel_pixels_reconstructed",
    ]

    if data[keys + ["predicted_class_id"]].isna().any().any():
        raise ValueError("Incomplete parcel observations")

    if data.duplicated(keys + ["run_id"]).any():
        raise ValueError("Duplicate model predictions")

    data["acquisition_date"] = pd.to_datetime(
        data["acquisition_date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")

    conflicts = data.groupby("physical_parcel_id")[[
        "cohort", "true_class_id"
    ]].nunique()

    bad = set(conflicts.index[conflicts.gt(1).any(axis=1)])
    bad.update(mixed_ids)

    data = data.loc[
        ~data["physical_parcel_id"].isin(bad)
    ].copy()

    wide = data.pivot(
        index=keys,
        columns="run_id",
        values="predicted_class_id",
    ).reset_index()

    if wide[models].isna().any().any():
        raise ValueError("Models must predict identical parcel views")

    wide = wide.sort_values(
        [
            "physical_parcel_id", "acquisition_date",
            "parcel_pixels_reconstructed", "dataset", "sample_id",
        ],
        ascending=[True, True, False, True, True],
        kind="mergesort",
    ).drop_duplicates([
        "physical_parcel_id", "acquisition_date"
    ])

    rows = []

    for identity, group in wide.groupby("physical_parcel_id"):

        if len(group) < min_dates:
            continue

        result = classify_test_sequence(
            group, folds=folds, min_dates=min_dates
        )

        result.pop("model_time", None)

        rows.append({
            "physical_parcel_id": identity,
            "cohort": group["cohort"].iloc[0],
            **result,
        })

    return pd.DataFrame(rows)
