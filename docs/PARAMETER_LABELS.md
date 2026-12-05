# Correlation-length and anisotropy labels

`metadata/parameter_labels_recorded.csv` lists, for all 162 configurations, the correlation length and
anisotropy recorded by the field generator next to the labels in the parameter registry used to build
the archived evidence files.

- The registry swaps the two level indices in 108 off-diagonal configurations; the 54 diagonal
  configurations agree.
- Variance and transport labels are correct for all 162 configurations.
- The swap renames heterogeneity cells without changing their membership, so splits, cell groupings,
  field hashes and every reported metric are unaffected.

`metadata/conductivity_twin_audit.json` and the `test_factor_indices` of
`metadata/param_split_grouped_k_v5.json` keep the registry labels so that their archived hashes stay
verifiable. Map them through `parameter_labels_recorded.csv` before quoting a correlation length or
anisotropy. The camera-ready paper reports the recorded values (Supplementary Sections S6 and S10).
