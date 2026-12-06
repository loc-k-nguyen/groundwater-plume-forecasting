# Reproduction

Run all commands from the repository root. The CPU environment (Python 3.9, PyTorch 2.1.0, `requirements-cpu-lock.txt`) is used for verification and analysis; the reported models were trained on GPUs, and retraining on a different stack is not guaranteed to reproduce the archived numbers exactly.

## Data-free verification

This is the sequence run by continuous integration:

```bash
python scripts/check_release.py
python scripts/build_manifest.py --check
python scripts/validate_release_artifacts.py
python scripts/verify_revision_evidence.py
python -m unittest discover -s tests -v
python scripts/reproduce_summaries.py --out-dir outputs/reproduction
python scripts/make_figures.py --out_dir outputs/reproduction/figures
python scripts/make_research_overview.py --out-dir outputs/reproduction/overview
```

| Script | What it checks |
|---|---|
| `check_release.py` | Sources parse; excluded file types, private paths and credentials are absent; recorded source hashes, the fixed split and the noK configuration are unchanged |
| `build_manifest.py --check` | Every released file matches `MANIFEST.csv` |
| `validate_release_artifacts.py` | Column schemas of the result tables cited in the paper |
| `verify_revision_evidence.py` | Recomputes the six primary seed-aligned comparisons from `tables/primary_metric_per_seed.csv` and checks the hashes in `ARTIFACT_MAP.csv` |
| `reproduce_summaries.py` | Recomputes means, sample standard deviations and exact two-sided Wilcoxon and paired *t* tests for the grouped split, and aggregates the archived screening, twin and prior-predictive summaries |
| `make_figures.py`, `make_research_overview.py` | Regenerate the aggregate figures from the released tables |

Generated files are written under the ignored `outputs/` directory. The scripts refuse to write into `tables/`, `metadata/` or other source directories, and paired tests reject duplicate, missing or non-finite seed values.

Screening results are aggregated from archived outputs; recomputing them requires the prediction caches, which are not released.

## Command-line entry points

```bash
python scripts/train_ta_anp.py --help
python scripts/export_prediction_cache.py --help
python scripts/compute_plume_metrics.py --help
python scripts/run_naive_baselines.py --help
python scripts/paired_significance_tests.py --help
```

## Stages that need the simulation fields

Training and full-field evaluation require the simulation fields, the fixed split (`metadata/param_split_fixed.json`) and the normalization statistics (`metadata/train_stats.json`). The noK run uses `use_k=false`, `use_flow=true`, 150 epochs, 320 × 320 patches, batch size 1 with gradient accumulation 16, AdamW (learning rate 1e-4, weight decay 0) and the loss coefficients in `configs/ta_anp_no_k.json`.

Snapshot indices are not uniformly spaced in time (see the paper for the day of each index). In the protocol records, `C[0:14]` denotes the inclusive indices 0–14, not Python slice notation.

Trainers for the comparison models, checkpoints and prediction caches are not part of this release, so the corresponding rows of the paper can be inspected but not regenerated here.

## Using a fixed version

To check the version that accompanies the paper:

```bash
git clone https://github.com/loc-k-nguyen/groundwater-plume-forecasting.git
cd groundwater-plume-forecasting
git checkout acml-v15-2026-12-06-r2
```

Verification leaves the working tree clean because all outputs are ignored.
