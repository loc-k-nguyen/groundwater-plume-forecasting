# Software guide

| Component | Entry point | Role |
|---|---|---|
| Forecasting model | `src/models/ta_anp.py` | History encoder, attention and latent prior, residual decoder |
| Sequence data | `src/data/dataset_interp.py` | Context and target snapshot sets, deterministic spatial patches |
| Training | `scripts/train_ta_anp.py` | TA-ANP training with the recorded settings |
| Prediction export | `scripts/export_prediction_cache.py` | Evaluates a checkpoint and writes a prediction cache |
| Plume metrics | `scripts/compute_plume_metrics.py` | Plume-region SSIM, centroid displacement, summed-concentration error, false-positive and false-negative area |
| Statistical tests | `scripts/paired_significance_tests.py` | Seed-aligned Wilcoxon signed-rank and paired *t* tests |
| Naive references | `scripts/run_naive_baselines.py` | Last-observation, linear-extrapolation and centroid-shift forecasts |
| Release checks | `scripts/check_release.py`, `scripts/build_manifest.py`, `scripts/validate_release_artifacts.py`, `scripts/verify_revision_evidence.py` | Scope, hashes, table schemas and recomputed statistics |
| Figures | `scripts/make_figures.py`, `scripts/make_research_overview.py` | Aggregate plots from the released tables |

## What can be run without the simulation fields

The statistical tests, summary recomputation, figure generation and the unit tests run on CPU from the released tables alone. The tests include forward passes of TA-ANP on small synthetic inputs and check that TA-ANP-noK predictions do not depend on the conductivity input.

Recomputing plume metrics requires prediction caches. Inference requires the simulation fields and trained checkpoints, and training requires the fields together with the split and normalization files in `metadata/`.

## Extending the code

Keep new models, protocols or evaluation choices in separate files and output directories, and leave the released tables and splits unchanged so that the paper results remain checkable. See [CONTRIBUTING.md](../CONTRIBUTING.md).
