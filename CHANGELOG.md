# Changelog

## acml-v15-2026-12-06-r2

- Map to the camera-ready v15 article and Supplementary (corrections of December 5, 2026).
- Add `metadata/parameter_labels_recorded.csv` and `docs/PARAMETER_LABELS.md`: the parameter registry swaps
  correlation-length and anisotropy level indices in 108 off-diagonal configurations; the paper now
  reports the generator-record values. Cell membership, splits, hashes and metrics are unchanged.
- State that the cCGAN and diffusion references are trained on `C[0]`–`C[14]` targets only.
- No code, configuration, split, numerical table or figure changed. The earlier tag
  `acml-v15-2026-10-15-r1` is kept unchanged.

## acml-v15-2026-10-15-r1

- Align manuscript metadata with the current v15 draft after the October 12 merge.
- Keep release-scope and integrity checks active under optimized Python.
- Protect source/evidence directories from summary and aggregate-figure output; use ignored outputs by default.
- Reject duplicate, unmatched and nonfinite paired-test inputs.
- Add synthetic regression tests for these boundaries and an introductory software guide.
- Preserve the archived model code, configurations, fixed splits, numerical tables and displayed figures.

These are software and documentation changes, not new groundwater experiments. The original release provenance is retained; documented CLI changes have separate copied hashes. The owner approved this version's code-only public release on October 15, 2026.

Later model, protocol or evaluation changes belong in new versions with their own evidence. A published paper-corresponding tag must remain unchanged.
