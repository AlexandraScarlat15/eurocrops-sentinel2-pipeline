# Computational environment and reproducibility

## Installation

Python 3.11 or newer is supported.

Install the package:

    python -m pip install -e ".[dev]"

The tested dependency versions are provided in requirements-tested.txt.

This snapshot records the tested Linux environment. Install platform-compatible PyTorch and CUDA dependencies when using a different environment.

## Research environment

The manuscript reports the following computational environment:

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce GTX 1080 Ti |
| GPU memory | 11 GiB |
| CPU | Intel Core i7-8700 |
| RAM | 30 GiB |
| Operating system | Ubuntu 26.04.1 LTS |
| CUDA Toolkit | 12.4.131 |
| Random seed | 42 |

The dependency snapshot describes the software validation environment. GPU acceleration is recommended for model training.

## Source data

- Sentinel-2 Level-2A surface reflectance.
- EuroCrops Version 11, as reported in the manuscript.
- Ten spectral bands aligned to a 10 m reference grid.
- Configurable crop taxonomy and acquisition calendars.

The benchmark includes the following regional subsets:

- Austria, 2021.
- France, 2018.
- Czech Republic, 2023.
- Germany, Brandenburg, 2023.
- Germany, Lower Saxony, 2021.
- Germany, North Rhine-Westphalia, 2021.
- Slovakia, 2021.

## Experimental configuration

The reference training configuration is provided in config/experiments/unet_reference.yaml.

Experimental parameter variants are recorded in config/experiments/experimental_variants.yaml.

Use the supplied train, validation and test partitions when evaluating the reference checkpoint.

Some spatial and product metadata are reconstructed estimates. The generator creates new datasets rather than reconstructing the frozen benchmark exactly.

Numerical results may vary with hardware, dependencies and execution environments.

## Attribution and licensing

See docs/attribution_and_rights.md for source-data attribution and applicable licensing conditions.
