# Taxonomy and label quality

The pipeline harmonizes EuroCrops crop labels into ten agricultural classes and one background class.

The class definitions are provided in `config/classes.yaml`.

## Taxonomy refinement

A systematic audit identified incorrect ryegrass assignments and omissions of certain pasture and forage categories.

The updated general taxonomy assigns ryegrass to pasture. A set of 56 audited cohort-specific correction rules are available in `config/taxonomy_mask_corrections_v1.json`.

These corrections are applied before parcel rasterization when enabled for the corresponding EuroCrops source.

## Configuration

Set the following parameters in `config/eurocrops.yaml`:

    taxonomy_cohort: AT_2021
    taxonomy_corrections: config/taxonomy_mask_corrections_v1.json

The selected cohort must correspond to the input vector dataset. The general taxonomy remains available independently of these cohort-specific corrections.

The correction file checksum is included in the resolved generation configuration for reproducibility. To use it, replace `classes.yaml` in a separate configuration directory and disable cohort-specific corrections.


## Historical taxonomy and audit

The original taxonomy is preserved in `config/taxonomies/classes_historical.yaml` for reproducibility.

The source-vector audit covered 15,654,725 parcels, including 12,073,602 with definitive class expectations. For the original mapping, pasture recall was 90.217% and wheat precision was 95.143%.

These parcel-level measurements describe the historical taxonomy, not the refined mapping or model performance.

## Limitations

The released benchmark already incorporates the corresponding mask corrections. Additional geographical regions or EuroCrops editions may require further taxonomy validation.

Taxonomy refinement does not eliminate uncertainty in the original agricultural declarations.


## Scope of the historical validation

The reported historical measurements describe the original mapping in config/taxonomies/classes_historical.yaml, not the refined mapping or the corrected benchmark masks.

The source-vector audit covered 15,654,725 parcels, including 12,073,602 with definitive HCAT expectations. Belgian sources contributed to the audit but not to the released benchmark.

Historical pasture recall was 90.217% and wheat precision was 95.143%. The two errors partly overlap because ryegrass was incorrectly assigned to wheat.

The historical sugar beet precision also reflected ambiguity in a French source code covering beet and Swiss chard.

These are source-parcel statistics, not pixel-level benchmark accuracy. The underlying historical audit evidence is not distributed. The revised mapping has not been independently validated against that entire historical population.

Some benchmark spatial and temporal metadata were reconstructed. Reconstructed product identifiers are unverified candidates.
