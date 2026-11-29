# EuroCrops–Sentinel-2 Pipeline

**Version:** 2.1.0

**DOI:** https://doi.org/10.5281/zenodo.23714448

**Repository:** https://github.com/AlexandraScarlat15/eurocrops-sentinel2-pipeline


The Zenodo record includes the software, benchmark dataset, reference U-Net checkpoint and supplementary metadata.

This selectively staged package demonstrates the **Sentinel-2 L2A + EuroCrops** dataset generation workflow and four-level U-Net training. It does **not** include the full historical research workspace or the Random Forest baseline.

## Where to start

| If you want to | Go to |
|---|---|
| **run anything at all** | [`docs/getting_started.md`](docs/getting_started.md) — prerequisites, a no-network install check, and a first small run |
| try the commands with no data of your own | [`examples/README.md`](examples/README.md) — every documented command, on synthetic inputs |
| understand a configuration key | [`docs/configuration_reference.md`](docs/configuration_reference.md) |
| know what the labels are worth | [`docs/taxonomy_and_label_quality.md`](docs/taxonomy_and_label_quality.md) — **read before interpreting any metric** |
| evaluate on another dataset | [`docs/external_dataset_conversion.md`](docs/external_dataset_conversion.md) — PASTIS and DACIA5 converters |

Each pipeline stage is a separate command, on purpose: you supply your own dataset and your own checkpoint, and nothing runs implicitly.

## Included core functionality

- EuroCrops label mapping into an 11-class segmentation taxonomy;
- Sentinel-2 scene discovery, SAFE loading, SCL/nodata/cloud filtering;
- grid/hotcell ROI selection, NPY and GeoTIFF image-mask generation;
- patch-level Sentinel product and geographic provenance (patch log v3);
- conversion to a georeferenced manifest, spatial splitting, leakage auditing;
- geographic OOF fold manifest planning with configurable K, optional temporally eligible parcel balancing, outer-guard and inner validation (no model training);
- dataset-independent parcel auditing (temporal acquisition depth, parcel geometry and optional erosion-retention counts);
- independent, versioned country/year recipe planning with opt-in per-cohort execution;
- optional validated crop-calendar windows applied to Sentinel-2 scene acquisition, not to individual parcel labels;
- pixel-weighted calendar selection with configurable threshold and split scope; training-only threshold sensitivity;
- U-Net training, inference, IoU-based evaluation, standalone training/evaluation plotting and selected synthetic tests;
- source configuration files, including a versioned five-country crop-calendar CSV;
- audited country/year coverage and a human-approved post-training review filter.
- PASTIS and DACIA5 label conversion for independent cross-dataset evaluation.

The five-country calendar CSV is a **versioned reference**. New, explicitly configured recipes can enforce crop-window UNION selection on the dates of Sentinel-2 scenes. This does **not** prove the frozen article dataset used that selection, or that each parcel passed a crop-specific temporal test.

## Install (fresh environment)

Use Python >=3.11, then:

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/test_generation_cloud_quality.py tests/test_roi_area_modes.py -q
```

Inspect available commands:

```bash
sentinel-crop-generate --help
sentinel-crop-generate-cohorts --help
sentinel-crop-select-weighted-calendar --help
sentinel-crop-audit-generation-config --help
sentinel-crop-adapt-patch-log --help
sentinel-crop-merge-cohorts --help
sentinel-crop-split-spatial --help
sentinel-crop-split-oof --help
sentinel-crop-audit-parcels --help
sentinel-crop-train-unet --help
sentinel-crop-evaluate-unet --help
sentinel-crop-predict-unet --help
sentinel-crop-plot-training --help
sentinel-crop-plot-evaluation --help
sentinel-crop-audit-cohorts --help
sentinel-crop-filter-post-training --help
```

For a trusted U-Net checkpoint and a versioned-label manifest (defaults to historical labels when `--label-config` is omitted):

```bash
sentinel-crop-evaluate-unet --checkpoint path/to/unet.pt \
  --manifest-csv path/to/split_manifest.csv --split test \
  --output-dir outputs/unet_evaluation --device cpu

sentinel-crop-predict-unet --checkpoint path/to/unet.pt \
  --manifest-csv path/to/split_manifest.csv --split test \
  --output-dir outputs/unet_predictions --save-color --device cpu
```

These commands use the checkpoint's exact band indices, normalization and optional calendar channels by default, and refuse to overwrite existing output directories. They do not include Random Forest.

Checkpoints are read with PyTorch's restricted reader, which accepts tensors, plain containers and primitives. A checkpoint that also stores custom pickled objects is **refused**, because loading one executes code from whoever wrote the file. If you can vouch for its origin, pass `--allow-unsafe-checkpoint`. Still load checkpoints **only from sources you trust**: the restricted reader narrows the risk, it does not establish provenance.

Existing training and evaluation reports can be plotted without a model or dataset: `sentinel-crop-plot-training --run-dir ... --out-dir ...` and `sentinel-crop-plot-evaluation --eval-dir ... --out-dir ...`. They produce PNG/PDF/SVG figures, class-level tables and percent-normalized confusion matrices as appropriate. For input contracts, custom class labels and non-destructive output handling see [`docs/model_training_evaluation.md`](docs/model_training_evaluation.md).

**Start here:** [`docs/getting_started.md`](docs/getting_started.md). It states what you need before the generator will run — a free Copernicus Data Space account and two environment variables, a EuroCrops shapefile this archive does not contain — how to verify the install with no external data at all, and a first small run. It also says plainly that this generator produces new datasets and does not reproduce the published benchmark.

For the full list of settings, see [`docs/configuration_reference.md`](docs/configuration_reference.md).

The EuroCrops taxonomy was refined following a source-vector audit. The pipeline supports general and cohort-specific label corrections before rasterization.

See [taxonomy and label quality](docs/taxonomy_and_label_quality.md) for the methodology, historical audit results and limitations.

For Python, Sentinel-2 and EuroCrops provenance requirements, see [`docs/reproducibility_environment.md`](docs/reproducibility_environment.md). Read [`docs/attribution_and_rights.md`](docs/attribution_and_rights.md) before proposing any public upload. It records unresolved software ownership, source-edition attribution and derived-data/weights redistribution conditions; the presence of `LICENSE.md` is not authorization for every included or externally supplied research asset. For new generation experiments, see `docs/dataset_generation.md`. The `--experiment` option uses an explicit versioned recipe, defaults to isolated configuration and strict resume, and preserves legacy defaults when omitted. The source EuroCrops dataset, Sentinel-2 SAFE products and output data must be supplied separately.

A no-download configuration check (run from this package root) is:

```bash
sentinel-crop-generate-cohorts --config-dir config \
  --plan examples/generation/multi_cohort_calendar.yaml
```

It reports `mode: validated_plan_only`. These example vector paths are illustrative. Do not add `--execute` without confirming the real local data, source rights, and output destinations.

**What happens after generation:** `sentinel-crop-generate` writes the original image/mask assets and a v3 `patches_log.csv`. Convert a completed cohort log with `sentinel-crop-adapt-patch-log` (specifying its unique `--dataset-id`, `--country` and `--cohort`) and create geographical train/validation/test partitions with the separate `sentinel-crop-split-spatial` command. Multi-cohort execution produces **separate** output directories; to merge compatible adapted manifests, use `sentinel-crop-merge-cohorts` with repeated `--manifest` arguments. It validates dataset/cohort identities, the band order, source labels, class counts, and asset references before writing `combined_manifest.csv` to a fresh directory. Then apply one audited `sentinel-crop-split-spatial` operation. See [cohort manifest aggregation](docs/spatial_splitting.md).

**Included fully offline split demonstration** (no satellite images required):

```bash
sentinel-crop-split-spatial --config examples/spatial_split.yaml \
  --manifest examples/spatial_split_demo_manifest.csv \
  --out-dir outputs/spatial_demo --validate-only
```

Remove `--validate-only` and use a fresh output directory to emit the synthetic split reports. These demonstration rows are not a research dataset.

The configurable OOF manifest planner documents new experiments in `docs/label_uncertainty.md`; it is **not** the historical article six-fold run and it does **not** train K models or calculate uncertainty scores.


## Quick start with the released benchmark

Download the software archive, train.zip, val.zip, test.zip and unet_reference.pt from the Zenodo record.

Extract the software archive and run all commands from its root.

### 1. Installation

Use Python 3.11 or newer.

    python -m venv .venv

Linux:

    source .venv/bin/activate

Windows PowerShell:

    .venv/Scripts/Activate.ps1

Install the package and its dependencies:

    python -m pip install -e ".[dev]"

The tested dependency versions are provided in requirements-tested.txt.

Verify the installation:

    python -m pytest tests/ -q

### 2. Dataset preparation

Create data/benchmark and place the three dataset archives there. Place unet_reference.pt in the software root directory.

Run the following Python commands from the software root to extract the archives and combine their manifests:

    from pathlib import Path
    from zipfile import ZipFile
    import pandas as pd

    root = Path("data/benchmark")
    frames = []

    for split in ("train", "val", "test"):
        target = root / split

        with ZipFile(root / f"{split}.zip") as archive:
            archive.extractall(target)

        df = pd.read_csv(target / f"{split}.csv")

        for col in ("img_path", "mask_path"):
            df[col] = df[col].map(
                lambda value: (Path(split) / value).as_posix()
            )

            assert all((root / value).is_file() for value in df[col])

        frames.append(df)

    manifest = pd.concat(frames, ignore_index=True)

    assert len(manifest) == 30777

    manifest.to_csv(root / "manifest.csv", index=False)

The original train, validation and test membership is preserved. Do not generate a new split when evaluating the reference model.

### 3. Evaluate the reference model

    sentinel-crop-evaluate-unet \
      --checkpoint unet_reference.pt \
      --manifest-csv data/benchmark/manifest.csv \
      --label-config config/experiments/unet_reference.yaml \
      --split test \
      --device auto \
      --output-dir outputs/reference_evaluation

### 4. Generate segmentation predictions

    sentinel-crop-predict-unet \
      --checkpoint unet_reference.pt \
      --manifest-csv data/benchmark/manifest.csv \
      --label-config config/experiments/unet_reference.yaml \
      --split test \
      --save-color \
      --device auto \
      --output-dir outputs/reference_predictions

### 5. Train a new U-Net

    sentinel-crop-train-unet \
      --config config/experiments/unet_reference.yaml

The configuration specifies the architecture, spectral bands, normalization, loss, optimizer settings and random seed.

CPU execution is supported. A CUDA-capable GPU is recommended for model training.

## Generate a new dataset

To generate a custom dataset, obtain the EuroCrops source vectors and configure the Sentinel-2 acquisition parameters.

Follow docs/getting_started.md for credentials, source paths and a complete generation example.

The workflow is:

1. Configure the source data, taxonomy and acquisition policy.
2. Generate images and segmentation masks.
3. Convert patch logs into a manifest.
4. Apply geographical splitting and optional calendar selection.
5. Train, evaluate and predict using the U-Net commands.
6. Optionally apply parcel erosion and label uncertainty analysis.

Each stage is independently configurable through YAML files and command-line arguments.

## Research configuration and reproducibility

The released benchmark dataset contains 30,777 image-mask pairs: 19,781 training, 5,474 validation and 5,522 test samples.

The released masks are non-eroded and incorporate the audited taxonomy corrections.

Main configurations:

- `config/experiments/unet_reference.yaml`
- `config/experiments/unet_spatial_oof.yaml`
- `config/experiments/erosion_parameters.yaml`
- `config/experiments/experimental_variants.yaml`

The experimental variants file records section replacements relative to the reference configuration. Some historical experiments require separately reconstructed populations.

Additional methods:

- Physical parcel erosion: `docs/configurable_parcel_erosion.md`.
- Spatial OOF partitioning: `docs/label_uncertainty.md`.
- Label uncertainty: `docs/label_uncertainty.md`.
- Cloud and phenology statistics: `sentinel_crop_seg/core/quality/cloud_phenology.py`.

Cloud analysis requires parcel-level observations with SCL histograms and model predictions supplied separately.

## Scope and limitations

The software, dataset and reference checkpoint are distributed as separate files within the same Zenodo record. The generator produces new datasets rather than reconstructing the released benchmark exactly.

Some geographic and product metadata were reconstructed. The corresponding limitations are documented with the dataset.

The reference checkpoint is not the OOF ensemble. Historical experimental populations and intermediate outputs are not included.

Model disagreement identifies review candidates, not verified annotation errors.

Numerical reproducibility depends on the source inputs, environment, hardware and experimental population.
