# Changelog

## Unreleased

- Release `acml-v15-2026-12-06-r2` is archived on Zenodo ([doi:10.5281/zenodo.25046304](https://doi.org/10.5281/zenodo.25046304); concept DOI [10.5281/zenodo.25046303](https://doi.org/10.5281/zenodo.25046303)). The README and `CITATION.cff` now give both DOIs.
- Added `.zenodo.json` so that future releases carry the creator, affiliation, ORCID and license metadata.

## acml-v15-2026-12-06-r2

- Corresponds to the camera-ready article and Supplementary Information (December 2026), whose Code availability statement links this repository.
- Added `metadata/parameter_labels_recorded.csv` and `docs/PARAMETER_LABELS.md`. The parameter registry swaps the correlation-length and anisotropy levels in 108 of 162 configurations; the paper now reports the values recorded by the field generator. Split membership, hashes and metrics are unchanged.
- Docstrings now use the paper's terminology: the model name TA-ANP and the context/target snapshot sets of the forecasting protocol. Unused imports were removed. Each edited module has the same syntax tree as before apart from docstrings and those imports (see `docs/PROVENANCE.md`).
- Rewrote the README and documentation, added the main results table and stated that the cCGAN and diffusion references are trained on `C[0]`–`C[14]` targets.
- No model, configuration, split, numerical table or figure changed.

## acml-v15-2026-10-15-r1

- First public release, corresponding to the v15 article and Supplementary Information of October 2026.
- Integrity checks stay active under optimized Python (`python -O`).
- Summary and figure scripts write only to ignored output directories.
- Paired tests reject duplicate, unmatched and non-finite seed values.
- Added synthetic regression tests for these cases and a software guide.
