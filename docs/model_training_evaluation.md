# U-Net training, evaluation and prediction

## U-Net-only evaluation and prediction

These are **new curated release commands**, separate from the historical unified Random Forest / U-Net CLIs. The development repository retains old experiment paths; the software release includes a dedicated RF-free evaluation initializer.

### Reference training configuration

The reference U-Net configuration is provided in `config/experiments/unet_reference.yaml`.

It preserves the architecture, preprocessing, loss weights, optimization settings and random seed used for the released model.

After preparing the benchmark manifest, run:

    sentinel-crop-train-unet --config config/experiments/unet_reference.yaml

The `direct` label mode loads masks from the manifest without external substitutions. Their provenance is recorded separately in the benchmark metadata.

### Evaluation on an approved manifest

```bash
python -m sentinel_crop_seg.cli.evaluate_unet \
  --checkpoint path/to/approved_checkpoint.pt \
  --manifest-csv path/to/frozen_split_manifest.csv \
  --split test --output-dir outputs/eval_unet --device cpu
```

The command uses the checkpoint architecture, band indices, preprocessing (`normalize_mode`, `scale_divisor`) and optional DOY calendar features. It uses the manifest's test split by default, without shuffling. For corrected masks, supply the exact versioned `--label-config` used by the approved experiment. For the released benchmark, masks can be loaded directly from the manifest.

The evaluation writes `summary.json`, `summary.txt`, `confusion_matrix_counts.npy`, `confusion_matrix_row_norm.npy`, `metrics_per_class.csv` and `evaluated_samples.txt`. All-class and present-class mIoU are reported, alongside pixel accuracy. A fresh output directory is required: existing reports are never overwritten.

### Predict masks using the same model

```bash
python -m sentinel_crop_seg.cli.predict_unet \
  --checkpoint path/to/approved_checkpoint.pt \
  --manifest-csv path/to/frozen_split_manifest.csv \
  --split test --output-dir outputs/predict_unet --save-color
```

For each sample the command writes a predicted mask to `pred_masks_npy/`. With `--save-color` it also renders `pred_color/` PNGs using the 11-class project palette (only when checkpoint classes fit this palette). A `prediction_samples.csv` links output filenames to the original sample identifiers and source image paths; `prediction_summary.json` includes checkpoint and input-manifest hashes.

For a simple root-folder dataset instead of a manifest, pass `--data-source root --dataset-root ... --sample-format npy` (or `geotiff`). Root-folders cannot supply calendar acquisition dates or the identity-based versioned label resolver.

Both commands accept `--batch-size`, `--num-workers`, `--device`, `--limit`, `--band-indices`, `--normalize-mode-override` and `--scale-divisor-override`. Prefer checkpoint defaults; overrides can invalidate comparability with the published model. If the inferred number of channels does not match the checkpoint, evaluation/prediction fail before creating output files. Standardized checkpoints require matching normalization statistics, which are not reconstructed from an arbitrary manifest; verify the final approved checkpoint before attempting to reproduce the paper.

### Independent plotting of existing model results

The release includes two optional, checkpoint-free plotting commands: `sentinel-crop-plot-training` for existing `training_metrics.csv` and `training_summary.json`, and `sentinel-crop-plot-evaluation` for `confusion_matrix_counts.npy` and `summary.json`. These render PNG/PDF/SVG figures and per-class tables **without** training, inference or regenerating a dataset. Class labels can be supplied from a JSON file. See [independent plotting](model_training_evaluation.md).

### Scientific cautions

- The release does not **yet include** approved U-Net weights or the exact paper test manifest. The commands are functional software, not independently verified reproduced article scores.
- `torch.load` can execute unsafe deserialization for legacy checkpoints. Use checkpoint files **only from a trusted source**.
- The U-Net CLIs do not automatically select the manuscript-specific calendar, cohort subset, label-uncertainty review, or boundary erosion protocol. Reproducing those experiments requires explicitly frozen inputs.
- Predicted masks are class-ID arrays, not confidence maps or post-training label-uncertainty filtering results.
- No original sample file, mask, manifest, or checkpoint is changed.

Validate the included synthetic inference tests:

```bash
python -m pytest tests/test_unet_release_cli.py -v
```

## Independent U-Net plots from existing metrics (no training or inference)

The curated software has four separate workflows:

1. **Generate a dataset** with Sentinel-2/EuroCrops inputs, sampling settings and a manifest.
2. **Train a U-Net** only if desired, on an existing manifest; the trainer saves checkpoint files and training metrics.
3. **Evaluate or predict** using an existing trusted checkpoint, with no training.
4. **Plot prior results** from already saved CSV/JSON/NPY files, with no model loading, Copernicus access, or dataset generation.

The reference checkpoint is provided separately within the Zenodo record. The authors must approve the exact checkpoint and its model card before release. These plotting commands can work before that approval when valid old reports already exist.

### Training curves: standalone command

The training CLI writes `training_metrics.csv` and `training_summary.json`. Plots can be made later (or on another computer) without reopening training:

```bash
sentinel-crop-plot-training \
  --run-dir path/to/existing_training_run \
  --out-dir path/to/new_training_figures \
  --model-name "U-Net" --formats png pdf svg
```

The results are three figures in selected formats:

- `training_validation_loss`: train/validation loss per epoch;
- `validation_performance`: validation mIoU and pixel accuracy in percent;
- `learning_rate_schedule`: per-epoch learning rate.

The best checkpoint epoch is highlighted from the original training summary. Missing epochs, duplicates, invalid scores and a mismatch between saved best validation mIoU and CSV history are rejected. **No training is started.**

### Evaluation figures: standalone command

First perform evaluation with `sentinel-crop-evaluate-unet` and a **trusted** checkpoint, or use an existing complete evaluation directory. That directory must contain `confusion_matrix_counts.npy` and `summary.json`.

```bash
sentinel-crop-plot-evaluation \
  --eval-dir path/to/existing_evaluation \
  --out-dir path/to/new_evaluation_figures \
  --model-name "U-Net" --formats png pdf svg
```

This generates confusion-matrix counts, ground-truth-row-normalized percentages and per-class IoU bars in the selected formats. The plot directory also contains `metrics_per_class_pretty.csv`, `confusion_matrix_counts.csv`, `confusion_matrix_row_norm_percent.csv` and `plots_summary.json` recording the source report and class names.

For custom class taxonomies, create a JSON list **in class-ID order**:

```json
["background", "wheat", "barley"]
```

Then pass `--class-names-json path/to/classes.json`. If not specified, class names come from the original `metrics_per_class.csv` (preferred); otherwise the baseline 11-class taxonomy is used for exactly 11 classes, and generic `class_0`, etc. for other class counts. The matrix is **not limited to 11 classes**. Class IDs, count shape and optional labels are validated.

Rows mean **ground truth**; columns mean **predictions**. Normalization divides each row by its ground-truth support and displays **percent**. A class absent from the ground truth has zero row-normalized values and zero-valued undefined rates (these are not evidence of model quality). The per-class table computes precision, recall, Dice/F1 and IoU from the original pixel counts, not from rounded display values.

### Safety and provenance

- These commands only read existing metrics; they never load a checkpoint, make predictions, train a model, fetch imagery or change dataset splits.
- Plot output directories must **not already exist**; source metrics stay unchanged. Use different output folders for different experiments.
- Figures are diagnostic/presentation artifacts; they do not substitute for evaluating the actual approved model with its original preprocessing, source manifest, corrected-mask version and held-out test protocol.
- The original historical scripts under development `tools/` remain internal. These separate package commands are their portable user-facing counterparts and avoid manuscript-specific directory assumptions.

Validate from synthetic files only:

```bash
python -m pytest tests/test_training_plots.py tests/test_evaluation_plots.py -q
```
