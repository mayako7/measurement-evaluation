# Original scientific implementations

`original_source/outputs/` contains the original implementations of the six-system
acquisition refits, information-matching controls, uncertainty and ordering
analyses, physical-unit decisions, wider regularization searches and mango
chronological experiments. Local Python imports have been included recursively;
`ORIGINAL_SOURCE_MANIFEST.json` identifies the byte-preserved snapshots.

Use the repository-root `measurement_audit` commands for the supported standalone
workflow. Those commands run without the original workspace. The snapshots in
this directory preserve the original relative `work/`, `research/` and `outputs/`
layout assumptions and write outputs beside their scripts. They are supplied for
method inspection and native-data reconstruction, not as an alternative quick
start. Reconstructing those original input paths requires the provider records
and protocol metadata; these historical scripts were not all executed in the
new standalone validation. Their original path strings are provenance, not an
additional installed dependency of `measurement_audit`.

| Scientific component | Original implementation |
|---|---|
| Acquisition preference and complete refits | `outputs/CR_REVISION_20261126/run_full_refits.py` |
| Duplication, pairing and PC metric controls | `outputs/CR_REVISION_20261126/run_mechanism.py` |
| Ordering error targets | `outputs/CR_REVISION_20261126/run_fdr_baselines.py`, `ordering_fdr.py` |
| Physical thresholds and reference uncertainty | `outputs/CR_REVISION_20261126/scientific_decisions.py` |
| Wide grids and later-harvest mango | `outputs/CR_SCIENCE_STRENGTHENING_20261126/run_wide_grid.py`, `run_external.py` |
| Raw-record loaders and reliability fitting | `outputs/MEASUREMENT_RELIABILITY_EXPANSION_2026-11-26/` |

The root dependency lock supports the portable CLI. Native Parquet/Excel loading
in these snapshots additionally uses provider-format readers such as `pyarrow`
and `openpyxl`; no end-to-end installation of that historical layout is claimed.
