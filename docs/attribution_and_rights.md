# Licensing and data attribution

## Software

The original pipeline, documentation and configuration files are distributed under the Creative Commons Attribution 4.0 International license (CC BY 4.0), as specified in LICENSE.md.

Third-party libraries retain their respective licenses.

## Sentinel-2 imagery

The multispectral image patches are derived from Copernicus Sentinel-2 Level-2A products through band selection, spatial resampling and patch extraction.

Contains modified Copernicus Sentinel data (2018, 2021, 2023).

The use and redistribution of Sentinel-2 data are governed by the [Copernicus Sentinel Data Legal Notice](https://ewds.climate.copernicus.eu/licences/ec-sentinel).

Product identifiers, acquisition dates and tile information are provided in Supplementary Table S1. Recorded product identifiers are distinguished from retrospectively reconstructed candidate associations. Reconstructed associations have not been independently verified.

Some spatial metadata were also reconstructed from historical processing records and are not original acquisition metadata.

## EuroCrops annotations

The segmentation masks are derived from [EuroCrops Version 11](https://doi.org/10.5281/zenodo.14094196).

The benchmark includes agricultural parcel annotations from the following country-year subsets:

- Austria, 2021
- France, 2018
- Czech Republic, 2023
- Germany (Brandenburg), 2023
- Germany (Lower Saxony), 2021
- Germany (North Rhine-Westphalia), 2021
- Slovakia, 2021

The annotations were harmonized into the project taxonomy, rasterized and aligned with the Sentinel-2 imagery. Taxonomy corrections were applied to the released masks.

The official [EuroCrops repository](https://github.com/maja601/EuroCrops) identifies the collection as licensed under CC BY-SA 4.0. Applicable source-country attribution requirements and share-alike conditions must be retained when redistributing derived annotations.

The pipeline license does not replace the licenses of the underlying datasets. Users should consult the original EuroCrops release and its national data-source documentation.

## Trained model

The reference U-Net checkpoint is provided in a portable PyTorch format containing the trained model weights and inference configuration. It is intended for inference and evaluation.

The checkpoint and accompanying benchmark are subject to the applicable licensing terms stated in the associated Zenodo record.

## External datasets

PASTIS and DACIA5 are not redistributed with this software package. Users must obtain these datasets from their original providers and comply with their respective licensing and attribution requirements.

## Citation

Please cite this work using CITATION.cff, together with the original Sentinel-2 and EuroCrops sources and any external datasets used in subsequent experiments.
