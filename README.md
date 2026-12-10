# Groundwater plume forecasting with TA-ANP

[![CPU reproducibility checks](https://github.com/loc-k-nguyen/groundwater-plume-forecasting/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/loc-k-nguyen/groundwater-plume-forecasting/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9](https://img.shields.io/badge/Python-3.9-3776AB.svg)](REPRODUCE.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25046303.svg)](https://doi.org/10.5281/zenodo.25046303)

Code and result artifacts for

> Loc K. Nguyen and Binh P. Nguyen. **Observation-Conditioned Temporal Attentive Neural Processes for Long-Horizon Groundwater Plume Forecasting.** Conditionally accepted to the ACML 2026 Journal Track (*Machine Learning*).

Release [`acml-v15-2026-12-06-r2`](https://github.com/loc-k-nguyen/groundwater-plume-forecasting/tree/acml-v15-2026-12-06-r2) corresponds to the camera-ready article and its Supplementary Information and is archived on Zenodo ([doi:10.5281/zenodo.25046304](https://doi.org/10.5281/zenodo.25046304)).

![Forecasting protocol, model overview and ten-seed plume SSIM of TA-ANP-noK and TA-ANP-full](figures/research_overview.png)

## Overview

We forecast two-dimensional contaminant concentration fields at days 90–365 (snapshots `C[15]`–`C[24]`) from a dense observed history at days 1–75 (`C[0]`–`C[14]`) in synthetic heterogeneous aquifers. The Temporal Attentive Neural Process (TA-ANP) combines attentive neural-process components with a residual forecast anchored to the last observed frame, a flow context derived from the observed centroid trajectory, and plume-weighted losses.

Two input regimes are compared under the same protocol: **TA-ANP-noK** receives the concentration history and the query time; **TA-ANP-full** additionally receives the hydraulic-conductivity field *K*. Future fields of the training configurations supervise training. For an evaluated realization, only `C[0]`–`C[14]` enter the model.

## Main results

Common test set (170 realizations), snapshot indices 15–24; mean ± standard deviation over ten training seeds. Sources: [`tables/obj2_acml_final_10seed_matched_baseline_metrics.csv`](tables/obj2_acml_final_10seed_matched_baseline_metrics.csv), [`tables/obj2_acml_naive_baselines.csv`](tables/obj2_acml_naive_baselines.csv) and [`tables/last_observation_seed0_diagnostic_metrics_summary.json`](tables/last_observation_seed0_diagnostic_metrics_summary.json).

| Model | Training targets | Plume SSIM ↑ | Global SSIM ↑ | Centroid error (px) ↓ |
|---|---|---|---|---|
| **TA-ANP-noK** | 15–24 | **0.833 ± 0.005** | **0.894 ± 0.003** | 8.64 ± 1.52 |
| TA-ANP-full | 15–24 | 0.808 ± 0.008 | 0.860 ± 0.010 | 9.59 ± 1.64 |
| Cross-attentive NP | 15–24 | 0.758 ± 0.018 | 0.823 ± 0.013 | 15.28 ± 2.96 |
| EarthformerLite | 15–24 | 0.701 ± 0.014 | 0.678 ± 0.021 | 7.79 ± 0.61 |
| ACDiff (guided diffusion) | 0–14 | 0.677 ± 0.009 | 0.721 ± 0.021 | 25.15 ± 3.63 |
| DyDiff (guided diffusion) | 0–14 | 0.678 ± 0.006 | 0.733 ± 0.018 | 25.34 ± 3.63 |
| cCGAN-K (γ = 0.5) | 0–14 | 0.650 ± 0.015 | 0.723 ± 0.015 | 49.24 ± 7.46 |
| cCGAN-K (γ = 0.25) | 0–14 | 0.650 ± 0.016 | 0.723 ± 0.015 | 49.30 ± 6.60 |
| Last observation (no training) | – | 0.745 | 0.850 | 34.95 |
| Linear extrapolation (no training) | – | 0.337 | 0.576 | 24.72 |
| Centroid shift (no training) | – | 0.711 | 0.833 | 3.56 |

Seed-aligned two-sided tests favor TA-ANP-noK over TA-ANP-full on plume and global SSIM. The diffusion and cCGAN references are trained on an earlier target window, so their comparison with TA-ANP does not isolate the benefit of history.

## Installation and verification

The data-free checks run on CPU with Python 3.9:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu-lock.txt

python -m unittest discover -s tests -v
python scripts/reproduce_summaries.py --out-dir outputs/reproduction
python scripts/verify_revision_evidence.py
```

These commands run the regression tests (including small synthetic forward passes), recompute the seed-aligned tests and grouped-split statistics from the released per-seed values, and verify the result artifacts against their recorded SHA-256 hashes. [REPRODUCE.md](REPRODUCE.md) lists the full sequence run in continuous integration and the stages that need the simulation fields.

Training requires the simulation fields, which are not distributed:

```bash
python scripts/train_ta_anp.py --help
```

The recorded noK setting is [`configs/ta_anp_no_k.json`](configs/ta_anp_no_k.json): 150 epochs, 320 × 320 patches, effective batch size 16 (batch 1 with gradient accumulation 16), AdamW with learning rate 1e-4 and no weight decay.

## Repository structure

| Path | Contents |
|---|---|
| `src/models/` | TA-ANP, cross-attentive neural process and EarthformerLite |
| `src/data/` | Sequence patch datasets and the cCGAN-K data loader |
| `src/eval/` | Plume-region SSIM, centroid error and query-model evaluation |
| `scripts/` | Training, prediction export, metrics, statistical tests, figures and release checks |
| `configs/` | Recorded settings for the TA-ANP variants and comparison models |
| `metadata/` | Fixed and conductivity-grouped splits, normalization statistics and audit records |
| `tables/` | Per-seed and aggregate results behind the tables of the paper |
| `tests/` | CPU regression tests |
| `docs/` | [Software guide](docs/SOFTWARE_GUIDE.md), [paper mapping](docs/PAPER_MAPPING.md), [figures](docs/FIGURES.md), [provenance](docs/PROVENANCE.md), [parameter labels](docs/PARAMETER_LABELS.md) |

## Data availability and scope

The simulated concentration and conductivity fields, groundwater model files, trained checkpoints and prediction caches are not included. The release therefore supports inspection of the reported summaries and recomputation of the statistical tests, but not end-to-end reproduction of every result. A complete training pipeline is included for TA-ANP only; the comparison models are provided as implementations or configurations with their recorded metrics (see [RELEASE_SCOPE.md](RELEASE_SCOPE.md)).

## Limitations

- The fixed split is configuration-disjoint but reuses identical conductivity arrays across partitions. A conductivity-grouped split removes this reuse, yet 30 of its 31 test fields and all 15 validation fields have amplitude-rescaled twins in training, so neither split tests transfer to independent geology (Supplementary Section S10).
- Reported forecasts use the latent prior mean. Nominal 90% prior-predictive intervals cover about 39% of reference values (Supplementary Section S8).
- The results apply to the studied synthetic design. They do not show that conductivity is physically unimportant or that sparse observations suffice.

## Citation

```bibtex
@unpublished{nguyen2026taanp,
  author = {Nguyen, Loc K. and Nguyen, Binh P.},
  title  = {Observation-Conditioned Temporal Attentive Neural Processes for
            Long-Horizon Groundwater Plume Forecasting},
  note   = {Conditionally accepted to the ACML 2026 Journal Track (Machine Learning)},
  year   = {2026}
}
```

To cite the software, use the Zenodo record. The concept DOI [10.5281/zenodo.25046303](https://doi.org/10.5281/zenodo.25046303) refers to all versions; [10.5281/zenodo.25046304](https://doi.org/10.5281/zenodo.25046304) refers to this release.

```bibtex
@software{nguyen2026taanp_code,
  author    = {Nguyen, Loc K.},
  title     = {Groundwater plume forecasting with {TA-ANP}},
  version   = {acml-v15-2026-12-06-r2},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.25046304}
}
```

Software metadata are in [CITATION.cff](CITATION.cff).

## License

The code is released under the [MIT license](LICENSE). The original BSD-3-Clause notice is retained in [docs/LICENSE-BSD-3-Clause-original.txt](docs/LICENSE-BSD-3-Clause-original.txt). Neither license covers the excluded simulation data or groundwater model assets.
