# Mapping between the paper and this repository

Release `acml-v15-2026-12-06-r2` corresponds to the camera-ready article and Supplementary Information, identified by their SHA-256 hashes in [`manuscript_snapshot.json`](manuscript_snapshot.json).

| Paper content | Code and artifacts |
|---|---|
| TA-ANP and its noK, full and FiLM-K regimes | `src/models/ta_anp.py`, `src/models/neural_process.py`, `configs/ta_anp_*.json`, `scripts/train_ta_anp.py` |
| Forecasting protocol and training-target windows | `metadata/training_protocols.csv`, `metadata/param_split_fixed.json`, `src/data/dataset_interp.py` |
| Table 1, common test-set comparison | `tables/obj2_acml_final_10seed_matched_baseline_metrics.csv`, `tables/obj2_acml_naive_baselines.csv` |
| TA-ANP component ablations | `tables/obj2_ta_anp_10seed_ablation_summary.csv`, `configs/ta_anp_no_*.json` |
| Primary seed-aligned two-sided tests | `tables/primary_metric_per_seed.csv`, `tables/obj2_acml_primary_metric_two_sided_stats.csv`, `scripts/verify_revision_evidence.py` |
| Plume-shape and per-horizon diagnostics | `tables/obj2_acml_ta_anp_full_vs_nok_shape_metrics.csv`, `tables/obj2_ta_anp_no_k_shape_metrics_by_timestep.csv`, `scripts/compute_plume_metrics.py` |
| Supplementary S6, sample pairing audit | `metadata/pairing_and_screening_audit.json` |
| Supplementary S7, anomaly screening | `tables/obj2_acml_screened_all_metrics.csv`, `tables/obj2_acml_screened_all_metrics_tests.csv`, `tables/obj2_acml_threshold_*` |
| Supplementary S8, prior-predictive sampling | `tables/uq_ta_anp_no_k.csv`, `tables/uq_ta_anp_no_k.json`, `tables/uq_decompose_no_k.json` |
| Supplementary S10, conductivity-grouped split and twins | `metadata/param_split_grouped_k_v5.json`, `metadata/conductivity_twin_audit.json`, `tables/obj2_acml_grouped_split.json` |

The fixed split has 170 test realizations; the conductivity-grouped split has 180. The grouped split has no byte-identical conductivity arrays across partitions, but most of its test fields have amplitude-rescaled twins in training (Supplementary Section S10).

The parameter registry used to build the audit files swaps the correlation-length and anisotropy levels in 108 of 162 configurations. The paper reports the values recorded by the field generator; [PARAMETER_LABELS.md](PARAMETER_LABELS.md) gives the mapping.

The configuration files are the recorded settings of the reported runs. They are not complete launch environments for every seed.
