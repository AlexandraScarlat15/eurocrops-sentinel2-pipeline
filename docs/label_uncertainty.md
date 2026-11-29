# Spatial OOF, label uncertainty and filtering

## Parcel-level label uncertainty

The analysis identifies persistent disagreement and temporal instability between model predictions and reference crop labels. Disagreement does not establish that a reference label is incorrect.

### Protocol

1. Generate geographically independent OOF folds.
2. Train one U-Net per fold using its training manifest.
3. Build a geometric cache with --save-parcel-owners.
4. Predict held-out parcel observations using each corresponding model.
5. Analyze temporal behavior across distinct acquisition dates.

The study used six folds, 15 km spatial blocks, a 1280 m guard, one-pixel physical erosion, majority aggregation, at least 30 retained parcel pixels and three distinct acquisition dates.

### Parcel predictions

    sentinel-crop-predict-parcels \
      --manifest data/benchmark/manifest.csv \
      --checkpoint outputs/fold_00/model.pt \
      --cache data/boundaries/cache_manifest.json \
      --calendar config/calendars/crop_calendar.csv \
      --label-config config/experiments/unet_reference.yaml \
      --fold-dir outputs/spatial_oof \
      --fold 0 \
      --output-dir outputs/parcel_fold_00

Repeat for each fold using its corresponding checkpoint.

The geometric cache must correspond to the source manifest. Training with erosion requires a cache matching each training manifest. Checkpoints must be associated with their actual training manifests by the researcher.

### Development analysis

    sentinel-crop-analyze-label-uncertainty \
      --inputs outputs/parcel_fold_* \
      --folds 6 \
      --min-dates 3 \
      --mode oof \
      --output-dir outputs/parcel_review

Thresholds can be overridden using a YAML configuration with phenotype, report and review sections.

The generated review levels and admissible parcel links can be supplied to sentinel-crop-filter-post-training.

Exclusions require explicit human approval and affect only training patches. Source labels remain unchanged.

### Independent test consensus

Use --test when generating parcel predictions with each model. Analyze the resulting directories with --mode test.

All models must predict the same parcel views. Repeated same-day observations are deduplicated before temporal analysis.

Parcels with conflicting reference classes or mixed reference labels are excluded from consensus analysis.

The test partition must not guide model or threshold selection.

### Limitations

The released reference checkpoint is not the OOF ensemble. Reproducing the complete OOF analysis requires training the corresponding models.

New fold assignments need not reproduce historical membership. Persistent model disagreement identifies review candidates, not confirmed annotation errors.

## Spatial out-of-fold partitioning

The spatial OOF planner partitions the development population (training and validation) into K geographically separated folds. The independent test partition is excluded from fold construction.

### Configuration

    oof_folds:
      folds: 6
      seed: 42
      block_size_m: 30000
      guard_distance_m: 1280
      crs: EPSG:3035
      inner_val_fraction: 0.10
      preserve_inner_train_cohorts: false
      balance_by: patches
      min_parcel_acquisitions: 3
      acquisition_date_column: acquisition_date
      require_window_id: true

The number of folds is configurable from 2 to 32, subject to the availability of independent spatial units.

### Input

The manifest must provide sample identities, split membership, image and mask paths, CRS and geographic bounding boxes.

The optional Boolean column oof_eligible allows users to exclude observations unsuitable for spatial OOF analysis. When absent, all development samples with valid required metadata are considered eligible.

Use oof_eligible to control the population included in spatial OOF. Geographic metadata must be suitable for spatial partitioning. Exact reproduction of previous folds requires their original membership.

The original training, validation and test sets remain unchanged.

### Spatial separation

Repeated acquisitions of the same geographic footprint are grouped together. Spatial blocks are allocated to folds, with a configurable minimum separation between training and held-out footprints.

Optional parcel links connect spatial units sharing the same physical parcel. Complete parcel linkage is required to establish parcel-level independence.

Balancing can be based on patch counts or parcels with a configurable minimum number of distinct acquisition dates. Parcel-weighted balancing requires parcel links.

### Usage

    sentinel-crop-split-oof \
      --config examples/oof_folds/spatial_oof_folds.yaml \
      --manifest data/benchmark/manifest.csv \
      --out-dir outputs/spatial_oof \
      --validate-only

Remove --validate-only to generate fold manifests.

Use --parcel-links to provide parcel-to-sample associations.

### Outputs

For each fold, the planner generates independent training, inner-validation and held-out membership.

The held-out fold is not used for early stopping. Each eligible sample is held out exactly once.

The planner generates manifests, not trained models. New configurations generate new fold assignments and do not necessarily reproduce historical fold membership.

## Reusable parcel audit (dataset-independent)

This module inspects **explicit patch–parcel associations** before spatial cross-validation. It does not infer parcel ownership from masks, replace labels, modify training data or identify noisy labels automatically.

### Inputs

1. A patch manifest with `dataset,sample_id,cohort,split,acquisition_date`. The date column is configurable; dates must start with `YYYY-MM-DD`.
2. A **complete, where available** patch–parcel link CSV with `dataset,sample_id,cohort,parcel_key`. `parcel_key` is an identifier stable across dates and patch windows. The physical parcel key is **(`cohort`, `parcel_key`)**. No EuroCrops-specific FID is assumed.
3. Optionally, links also have `class_id` and nonnegative integer `pixels_0px,pixels_1px,pixels_2px,pixels_3px`, measured from masks using the same physical-parcel ownership rule for each depth. No erosion is performed by this tool.
4. Optionally, supply a keyed vector file (GeoPackage, GeoJSON or other GeoPandas-supported vector format) with `cohort,parcel_key,geometry`. Choose a **projected metre CRS** appropriate for the study region. The tool never silently repairs invalid polygons.

If the dataset originally uses shapefile feature IDs instead of an explicit `parcel_key` attribute, first export a vector layer with the stable IDs. This is a source-specific adapter task, **not** part of the generic audit.

Example manifest rows:

```csv
dataset,sample_id,cohort,split,acquisition_date
my_region,img_001,region_a,train,2023-05-01
my_region,img_002,region_a,val,2023-06-15
my_region,img_003,region_a,test,2023-07-01
```

Example links:

```csv
dataset,sample_id,cohort,parcel_key,class_id,pixels_0px,pixels_1px
my_region,img_001,region_a,parcel_17,1,120,81
my_region,img_002,region_a,parcel_17,1,116,80
```

### Run without geometry

```bash
python -m sentinel_crop_seg.cli.audit_parcels \
  --manifest data/manifest.csv \
  --parcel-links data/parcel_links.csv \
  --min-acquisitions 3 \
  --out-dir outputs/parcel_audit
```

Default audited split: `train val` (the development population). Pass `--splits train val test` only when an all-partition descriptive audit is explicitly intended; **test must never be used to choose fold allocation, label-review thresholds, or model hyperparameters**.

### Run with parcel geometry

```bash
python -m sentinel_crop_seg.cli.audit_parcels \
  --manifest data/manifest.csv \
  --parcel-links data/parcel_links.csv \
  --geometry data/parcel_polygons.gpkg \
  --metric-crs EPSG:3035 \
  --out-dir outputs/parcel_audit_geometry
```

The optional metric columns are `area_ha`, `elongation_R` (longer/shorter side of the minimum oriented bounding rectangle) and `compactness_C` (`4*pi*area/perimeter**2`). Every parcel is measured at most once. Unmeasurable/missing geometry remains `NaN` with `geometry_measured=false`.

### Outputs

- `parcel_summary.csv`: one row per physical parcel, number of patch observations, number of **distinct acquisition days**, eligibility for temporal review, optional observed-class and pixel-depth summaries.
- `parcel_class_summary.csv`: when `class_id` is supplied, counts of unique parcel–class associations and optional median geometric metrics.
- `audit.json`: input SHA-256 hashes, configuration and basic totals.

**Interpretation:** `eligible_for_temporal_review` means sufficient observations, **not** confirmed label noise. Summed pixel depths are repeated patch-date observations, not unique surface area. Incomplete parcel links mean incomplete coverage; the audit cannot create missing associations. No input file is overwritten; the output directory must be new.

For fold generation and optional parcel-based balancing, see [label_uncertainty.md](label_uncertainty.md). The same `parcel_links.csv` can be reused for both commands.

## Post-training filtering and calendar audit

The post-training filter uses parcel-level label uncertainty analysis to identify training patches for optional exclusion.

Generate parcel review levels and admissible parcel links following docs/label_uncertainty.md.

### Required inputs

| Input | Purpose |
|---|---|
| Original manifest | Sample identities and partitions |
| parcel_review_levels.csv | Parcel review candidates |
| parcel_admissibility.csv | Parcel-to-patch associations |
| Parcel review decisions CSV | Optional reviewed exclusions |

Model disagreement identifies review candidates rather than confirmed annotation errors.

### Step 1 — Generate review candidates

```bash
sentinel-crop-filter-post-training \
  --manifest path/to/frozen_training_manifest.csv \
  --parcel-review path/to/parcel_review_levels.csv \
  --parcel-links path/to/parcel_admissibility.csv \
  --output-dir outputs/label_review_queue
```

Writes `human_review_queue.csv`, `approved_patch_exclusions.csv` (empty until decisions are supplied) and `review_filter_audit.json`. The latter records SHA-256 hashes for every input and the number of review candidates. Nothing touches the source files or the `test` partition.

### Step 2 — After parcel review, optionally exclude TRAIN patches

An explicitly reviewed decision CSV has these columns:

```csv
cohort,parcel_key,decision
AT_2021,AT_2021|fid=42,exclude_patch
```

Only decisions `keep` or `exclude_patch` are permitted. The latter requires a `HIGH_PRIORITY_REVIEW_CANDIDATE` level, a valid admissible parcel-to-sample link and **only train samples**. Test and validation samples cannot be excluded, even when the same parcel touches another partition.

First inspect the audit without applying:

```bash
sentinel-crop-filter-post-training \
  --manifest path/to/frozen_training_manifest.csv \
  --parcel-review path/to/parcel_review_levels.csv \
  --parcel-links path/to/parcel_admissibility.csv \
  --decisions path/to/parcel_review_decisions.csv \
  --output-dir outputs/reviewed_dryrun
```

Then, only when approved for this experiment, choose a **new** output dir:

```bash
sentinel-crop-filter-post-training \
  --manifest path/to/frozen_training_manifest.csv \
  --parcel-review path/to/parcel_review_levels.csv \
  --parcel-links path/to/parcel_admissibility.csv \
  --decisions path/to/parcel_review_decisions.csv \
  --apply-approved-exclusions \
  --output-dir outputs/reviewed_train_manifest
```

`filtered_training_manifest.csv` contains original manifest columns with approved **whole train patch** rows excluded; `approved_patch_exclusions.csv` records the parcel reasons. Relative `img_path`/`mask_path` values are rebased to the **new manifest directory**, so the existing DataLoader still resolves the original NPY/GeoTIFF files without copying or editing them. This is deliberately **not pixel-level label repair**. Dropping an entire patch can remove correctly annotated neighbouring parcels too, so review the proposed exclusions before using a derived manifest in any downstream work.

The source dataset remains unchanged. Validation and test samples are preserved.

### Calendar coverage

The cohort audit checks country and crop-calendar coverage against a supplied manifest.

With a real manifest, run the read-only coverage check:

```bash
sentinel-crop-audit-cohorts \
  --manifest path/to/frozen_training_manifest.csv \
  --calendar config/calendars/crop_calendar.csv \
  --output-dir outputs/cohort_calendar_audit
```

It writes `manifest_cohort_partition_counts.csv`, `missing_calendar_pairs.csv` and `cohort_calendar_audit.json`, including cohort/year and per-partition counts and hashes of both inputs. If an experiment **requires complete calendar coverage**, use `--require-full-calendar` to reject missing pairs.
