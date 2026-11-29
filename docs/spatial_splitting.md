# Manifest preparation and spatial splitting

## Configurable spatial splitting

This is a **new, independent workflow**. It does not depend on or modify the original research-only splitting scripts or historical frozen manifests. The included example CSV is synthetic and contains no satellite images.

### Basic usage

From the repository root (after installing the project):

Try the **included synthetic demonstration dataset**, which requires no satellite images or historical files:

```bash
python -m sentinel_crop_seg.cli.split_spatial --config examples/spatial_split.yaml --manifest examples/spatial_split_demo_manifest.csv --out-dir outputs/spatial_demo --validate-only
python -m sentinel_crop_seg.cli.split_spatial --config examples/spatial_split.yaml --manifest examples/spatial_split_demo_manifest.csv --out-dir outputs/spatial_demo
```

Or supply your own georeferenced manifest:

```bash
python -m sentinel_crop_seg.cli.split_spatial --config examples/spatial_split.yaml --manifest path/to/manifest.csv --out-dir outputs/example_split --validate-only
python -m sentinel_crop_seg.cli.split_spatial --config examples/spatial_split.yaml --manifest path/to/manifest.csv --out-dir outputs/example_split
```

The installed command is `sentinel-crop-split-spatial`. All paths above are interpreted relative to your current working directory. The output directory **must not exist**; rerunning with the same directory fails rather than overwriting a published split.

To reuse metadata created by the Sentinel-2 / EuroCrops generator, first convert its `patches_log.csv` v3 using the [patch-log adapter](spatial_splitting.md). That conversion retains product IDs, SAFE IDs, dates, CRS, source coordinates, band order and original log fields, then generates the columns expected below.

#### Required input columns

- `sample_id` and optional `dataset` (defaults to `default`); their combination must be unique.
- `epsg`: integer EPSG code for the **source patch coordinate system**.
- `bbox_minx, bbox_miny, bbox_maxx, bbox_maxy`: source-CRS patch footprint.
- Optional `country`, `cohort` for stratification (otherwise `unspecified`).
- Optional `window_id`: if provided, a window ID must not refer to different bounding boxes.
- Optional configured `parcel_id_column`: globally unique, non-null parcel identity.
- Optional class histograms `p0..pN` or `c0..cN` to compute class-distribution CSV.

The source and splitting CRS must be **projected**, and the splitting CRS must use metres (default European LAEA EPSG:3035). The algorithm groups all observations of the same footprint across acquisition dates into one spatial window. For globally consistent parcel grouping across distinct windows, provide `grouping.parcel_id_column`; no unsupported parcel-identity guarantee is claimed when it is null.

#### How the separation works

1. Reproject the footprint boundary into the requested metric CRS using densified edges (21 intermediate samples per edge).
2. Conservatively enclose each reprojected patch with an axis-aligned rectangle.
3. Assign whole configurable blocks to `train`, `val`, or `test`. If a parcel ID column is configured, connected blocks sharing that parcel form one indivisible allocation unit.
4. Sample `candidate_seeds` deterministic allocations. For each, detect footprint intersections and every inter-partition pair with **gap strictly below** `guard_distance_m`. Touching/overlapping footprints always conflict.
5. Keep test intact, exclude validation conflicts against test, then exclude train conflicts against surviving validation or test. Choose the candidate that discards the fewest samples; break ties by realized ratio deviation and seed.
6. Audit the **minimum true gap between the conservative rectangles** for each retained partition pair (not merely the distance of the closest centres). Fail closed if any violation remains.

Because blocks and guard exclusions constrain the data, requested partition ratios are **targets rather than guarantees**. The report gives actual ratios, excluded samples and missing class statistics if no histograms were provided. The algorithm cannot always construct three nonempty partitions; in that case it raises an error instead of silently loosening the guard.

### Outputs

- `split_manifest.csv`: all input rows, including `excluded`; new `partition`, `split`, `cell_id`, and `exclusion_reason` (`guard_distance` for excluded windows). An existing input `partition` is preserved as `source_partition`; an existing `split` is preserved as `source_split`. If these provenance names already exist alongside their source columns, the command refuses to overwrite them.
- `split_assignments.csv`: lightweight sample-to-partition mapping.
- `split_summary.json`: counts, desired and achieved proportions, excluded observations, selected seed, SHA-256 hashes of input manifest and config.
- `leakage_audit.json`: guard settings, cross-partition minimum rectangle gaps, and a validation result.
- `class_distribution.csv`: emitted only when class histogram columns exist.
- `spatial_split_map.png`: optional scatter map of retained and excluded windows when `splitting.outputs.save_split_map: true` (requires matplotlib).

#### Image and mask path compatibility

When the source CSV includes `img_path` and/or `mask_path`, the command rebases **relative** paths from the original manifest directory to the new output directory. The loader can therefore resolve them from the generated `split_manifest.csv` without a manual `base_dir` override. Existing absolute paths are preserved unchanged. If source and destination are on different Windows drives, relative paths cannot span drives, so a resolved absolute path is emitted. Relative Windows-style separators are also recognized on POSIX. No image or mask file is moved, copied, deleted or edited.

Paths still refer to the original data files: a moved or unmounted dataset must be reconfigured separately. Empty path values are rejected (including in `--validate-only`) before an output directory is created. The command does not verify that the data files exist or are readable: that requires a DataLoader integration check. The in-memory `split_dataframe` API does not rebase paths because it has no source/output directory context.

For training, use only rows with `split` in `train,val,test`; excluded rows are retained for traceability, **not** training. Split generation does not move or alter source patches, masks, or annotations. The newly assigned `partition`/`split` columns are a **new experiment**, not a continuation of the original `source_partition` or `source_split` membership. Do not replace a frozen manuscript test partition without a separate approved and scientifically justified experimental protocol.

### Scientific scope and limitations

The method guarantees separation under its **conservative projected rectangle** model and the selected geographic grouping assumptions. It does not prove physical parcel separation without stable parcel identifiers, does not guarantee any particular crop balance, and has not been benchmarked against the exact historical paper split. It does not implement a spatial cross-validation K-fold workflow; it creates a single train/validation/test split.

Do not claim numerical equivalence with the manuscript experiments without a separate end-to-end comparison against their authoritative manifests.

## DataEngine patch-log v3 → spatial/training manifest

This adapter connects the **existing** Sentinel-2 / EuroCrops patch generator to the reusable Spatial Splitting CLI. It is a standalone, non-destructive conversion: no generator code, original patch file, mask, or historical split is changed. It never downloads Sentinel-2 data or reruns rasterization.

### The important distinction

DataEngine writes images/masks as NPY training caches and also writes georeferenced GeoTIFF images/masks. Its `patches_log.csv` (schema v3) retains per-patch source metadata separately from the NPY arrays:

- `product_id`, `safe_id`, `scene_date`, `tile_id`;
- `crs`, source-grid bounds (`min_x/min_y/max_x/max_y`), affine transform coefficients, WGS84 bounding values;
- image/mask paths for **both** NPY and GeoTIFF, band order, `class_pixel_counts`, SCL/cloud/nodata and selection quality statistics.

The adapter retains **every input column** and adds:

| New column | Derivation |
|---|---|
| `dataset` | Explicit `--dataset-id`; use a distinct value for each independently generated log |
| `epsg` | Resolved from the logged projected `crs`, without guessing |
| `bbox_minx/bbox_miny/bbox_maxx/bbox_maxy` | Directly from the logged native projected bounds |
| `img_path/mask_path` | NPY or GeoTIFF paths selected by `--format`, rewritten relative to the new manifest directory if needed |
| `acquisition_date` | The logged `scene_date` only if present and ISO-valid; missing dates stay blank |
| `p0, p1, ...` | Per-class mask pixel counts from the logged `class_pixel_counts` JSON; absent class IDs become zero |
| `country/cohort` | Included **only** if passed explicitly |
| `label_source/label_source_ref` | Included **only** if passed explicitly; not guessed from a product name or country |

Original `image_npy_path`, `mask_npy_path`, `image_tif_path`, and `mask_tif_path` columns are preserved verbatim as **original-log-relative provenance**. For training and splitting, use the newly generated `img_path` and `mask_path` columns.

The adapter does not reconstruct a missing EuroCrops source vector/version or infer missing Sentinel-2 product IDs or dates. Use `--label-source` and `--label-source-ref` if their actual identity is independently verified.

### Run without modifying any files

From the repository root:

```bash
python -m sentinel_crop_seg.cli.adapt_patch_log \
  --patch-log path/to/generated/patches_log.csv \
  --output path/to/manifests/AT_2021_v3_manifest.csv \
  --dataset-id AT_2021 \
  --country AT --cohort AT_2021 \
  --format npy \
  --verify-assets --validate-only
```

The `--validate-only` option performs all log, geometry, provenance, histogram and selected-file existence checks, but does not write an output. `--verify-assets` is optional and checks existence, not contents.

When ready, use the same command without `--validate-only`. It writes a **new** CSV and a matching `*.provenance.json` sidecar recording the original SHA-256, log schema, sample/class counts, missing metadata statistics and the declared provenance. Output collision is refused.

To select georeferenced GeoTIFF images/masks instead, use `--format geotiff`. Both formats use the **same** logged spatial bounding boxes; no CRS or coordinate information is inferred from a bare NPY array.

### Then create a spatial split

```bash
python -m sentinel_crop_seg.cli.split_spatial \
  --config examples/spatial_split.yaml \
  --manifest path/to/manifests/AT_2021_v3_manifest.csv \
  --out-dir outputs/at_2021_split \
  --validate-only
```

When validated, repeat without `--validate-only`. The split manifest retains the original provenance columns, plus spatial partition assignments. NPY or GeoTIFF loader paths are rebased **again** to remain valid relative to the final split manifest. Do not use a newly allocated split as a substitute for the paper's historical frozen split without separately validating the experimental protocol.

### Supported input and exclusions

- **Supported:** complete `patches_log.csv` schema **v3** produced by the current `sentinel_crop_seg/core/data_engine.py`, with one unique `sample_id` per log and a recognized projected EPSG CRS.
- **Rejected:** legacy metadata-free NPY folders, v1/v2 log layouts, contradictory/missing geometry, corrupt class-count JSON, missing paths for the selected image format, and attempts to overwrite existing outputs.
- **Missing optional provenance:** recorded as missing; it is never fabricated.
- **Mixed datasets:** adapt each v3 log separately with a distinct dataset ID, then use the independent `sentinel-crop-merge-cohorts` command to check identities, band order, histogram compatibility and rebased paths. This adapter itself does not concatenate multiple logs. See [cohort manifest merge](spatial_splitting.md).
- **Full provenance:** the source vector's exact revision, taxonomy mapping, and generator configuration are not reconstructed from the v3 log alone. Record them in separate experiment-level provenance metadata before release.

For generator output structure see [Dataset Generation](dataset_generation.md). For guards, geographic leakage checks, and split semantics see [Configurable Spatial Splitting](spatial_splitting.md).

## Merge multiple Sentinel-2/EuroCrops cohort manifests safely

Each independently generated country/year cohort has its own image/mask folder and version-3 `patches_log.csv`. **The generator does not assign train/val/test splits and the multi-cohort planner does not concatenate patch logs or manifests.** Use the steps below to combine cohorts before running one geographic split.

### 1. Adapt each cohort log independently

Use the documented `sentinel-crop-adapt-patch-log` command with a unique `--dataset-id`, an explicit `--country` and `--cohort`. Prefer `--verify-assets --validate-only` on the first attempt, then produce the manifest to a new path. Example:

```bash
sentinel-crop-adapt-patch-log --patch-log data/AT_2021/patches_log.csv \
  --output outputs/manifests/AT_2021.csv --dataset-id AT_2021 \
  --country AT --cohort AT_2021 --format npy --verify-assets

sentinel-crop-adapt-patch-log --patch-log data/FR_2018/patches_log.csv \
  --output outputs/manifests/FR_2018.csv --dataset-id FR_2018 \
  --country FR --cohort FR_2018 --format npy --verify-assets
```

These paths are **illustrative**: real input logs and assets are not shipped in the software package. The adapter does not infer provenance.

### 2. Merge the adapted manifests (preview first)

```bash
sentinel-crop-merge-cohorts --manifest outputs/manifests/AT_2021.csv \
  --manifest outputs/manifests/FR_2018.csv \
  --output-dir outputs/at_fr_combined --verify-assets
```

The default produces a **JSON preview only**. When it succeeds, repeat with `--apply` to write `combined_manifest.csv` and `merge_audit.json` to a **new** output directory. Existing outputs cannot be overwritten.

This tool validates the manifest schema, unique `dataset` and `cohort` identities, per-row `sample_id`, explicit country codes, compatible `band_order`, optional consistent label-source names, projected footprint fields, strict nonnegative class histograms and referenced assets if `--verify-assets` is specified. Histograms for crop classes absent from one cohort are padded with zero when another cohort contains that class. The source manifests and image/mask files stay untouched.

The audit records the source manifest names, SHA-256 digests, declared country/cohort, row counts, band order and observed class histogram IDs. **This does not prove that every EuroCrops edition uses the same exact class taxonomy**, that histograms were computed from corrected masks, or that declared country/year values match external source metadata. Inspect the original generator configuration and source label provenance independently. The source-log columns (e.g. `image_npy_path`) remain unchanged as historical provenance; the consumable `img_path` and `mask_path` references are rebased to the output manifest directory.

### 3. Make one shared geographic split

```bash
sentinel-crop-split-spatial \
  --config examples/spatial_split.yaml \
  --manifest outputs/at_fr_combined/combined_manifest.csv \
  --out-dir outputs/at_fr_spatial_split --validate-only
```

Repeat with a **fresh** output folder and without `--validate-only` to write `split_manifest.csv` and geographic leakage audit files. Desired 70/15/15 shares in the example are **targets**, not promises: overlapping windows and the geographic guard may exclude rows. A split is new experiment metadata and does **not** replace the original research partitions in the article.

The training CLI reads the resulting split manifest through `paths.manifest_csv`; provide an appropriate training YAML configuration. Prediction/evaluation and plotting remain separate checkpoint/report workflows. No automatic training or re-training is performed by merging.

### Scope and safety

- At least two **unsplit adapted** manifests are required. Inputs already containing train/test partition columns are rejected.
- Source patch assets are never copied or modified. `--verify-assets` checks existence only, not TIFF/NPY array contents.
- Repeating the command into the same destination fails rather than overwriting any scientific evidence.
- Mixed band order, incompatible label-source names, corrupt class counts, duplicate dataset/cohort IDs and conflicting schema are rejected.
- A new merged experiment is not an exact reproduction of the paper split, original temporal selection policy or six-fold OOF label review.

Run the synthetic regression suite:

```bash
python -m pytest tests/test_cohort_manifest_merge.py -q
```
