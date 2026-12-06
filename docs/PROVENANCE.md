# Provenance

The repository was assembled from the research code base by copying an explicit list of files. The development history of the research project is not included.

## Recorded hashes

[`source_snapshot.json`](source_snapshot.json) gives, for every copied file, the SHA-256 hash of the original and of the released copy. Most files are byte-identical copies. Where a released file differs from its original, the record has a `release_change` or `removed_restricted_fields` entry. These changes are:

- **October 15, 2026.** `scripts/make_figures.py` writes to the ignored `outputs/` directory and refuses to overwrite released directories; `scripts/paired_significance_tests.py` rejects duplicate, unmatched and non-finite seed values. Calculations for valid inputs are unchanged.
- **December 6, 2026.** Docstrings in `src/models/ta_anp.py`, `scripts/train_ta_anp.py` and `src/data/dataset_interp.py` use the terminology of the paper, and unused imports were removed from four modules. The abstract syntax tree of each module is otherwise identical to the original.
- **JSON records.** Eight JSON result and audit files were rewritten when copied, so their bytes differ from the originals. The pairing audit omits 18 embedded groundwater-model setup strings, and the twin audit omits three local input paths; the removed key paths are listed in the snapshot. All other values, including sample identifiers, field hashes and screening results, are retained.

`scripts/check_release.py` verifies all recorded hashes, and `MANIFEST.csv` covers the complete released file set. `.gitattributes` disables line-ending conversion so that the hashes hold on every platform.

## License

The original BSD-3-Clause notice is retained in [LICENSE-BSD-3-Clause-original.txt](LICENSE-BSD-3-Clause-original.txt); the released code is distributed under the MIT license. Third-party dependencies are not vendored and keep their own licenses.

## Use of language-model tools

Language-model tools assisted with assembling the repository, writing documentation and checking code and statistics. The authors reviewed the content and are responsible for it.
