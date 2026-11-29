# Configurable parcel erosion

Physical parcels are independently buffered inward by k x 10 m before rasterization (all_touched=False).

Only pixels retaining their original physical parcel identity remain supervised. Removed agricultural pixels receive ignore_index=255. Source masks remain unchanged.

## Configuration

The erosion depth is configurable from 0 to 32 pixels. The default training depth is 0 (no erosion).

    data:
      boundary_ignore_px: 1
      parcel_boundary_cache_manifest: data/boundaries/cache_manifest.json

    loss:
      ignore_index: 255

## Cache preparation

Provide a georeferenced manifest and a source-vector CSV containing:

    cohort,vector_path,crop_column,taxonomy_cohort

Run:

    sentinel-crop-build-boundary-cache \
      --manifest data/benchmark/manifest.csv \
      --vector-sources data/vector_sources.csv \
      --out-dir data/boundaries \
      --max-erosion-px 3

The cache covers depths 0-3 by default and can be extended up to 32 pixels.

Depths above 3 require explicit percentage limits for effective parcel disappearance and loss of crop supervision:

    --max-effective-vanished-percent
    --max-newly-zero-crop-percent

Unrecoverable parcel ownership is rejected by default.

## Evaluation

The evaluation command supports configurable erosion through --boundary-ignore-px and --parcel-boundary-cache.

Training and evaluation must use the corresponding manifest, label configuration and geometric cache.

## Limitations

The released dataset contains non-eroded masks.

Erosion reduces boundary-related ambiguity but also removes supervision, particularly for small and narrow parcels.

The appropriate erosion depth depends on the research objective. Accurate source geometry and georeferencing are required.
