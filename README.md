# Measurement audit

Code and figure source data for **More measurements do not guarantee better predictions or reliable comparisons**.

The analyses ask whether an apparent benefit of a second measurement condition
comes from paired observational information or from the predictor, and how
training-selected acquisition actions change the material comparisons supported
by a specified statistical error target. The evidence spans LIBS, Raman, wheat,
grapevine leaves, sugarcane and chronological mango cohorts.

## Quick start

Tested: **Windows x86-64, Python 3.12.16**. Run from this repository's root in
PowerShell. Python 3.12 is required; other operating systems have not been tested.

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install --no-build-isolation --no-deps .
.venv/Scripts/python -I -m measurement_audit verify --data-dir data --out results/verification
.venv/Scripts/python -I -m measurement_audit demo --data-dir data --out results/demo
.venv/Scripts/python -I -m measurement_audit replay --data-dir data --out results/replay
```

If the Windows launcher cannot find Python 3.12, use its full executable path in
the first command. On Linux/macOS the corresponding virtual-environment executable
is `.venv/bin/python`; these platforms remain unvalidated.

`demo` fits actual released LIBS records and exercises duplication/penalty
matching, tree scaling invariance, RBF metric compensation, training-only action
selection and held-out comparison changes. It takes approximately 3 seconds on
the original validation machine. Its reduced record family illustrates the
workflow; it does not replace the complete experiment. `replay` recomputes
six-system numerical results from the included processed tables without refitting
all six systems. Inputs are immutable and outputs go to `results/`.

## Repository contents

| Path | Contents |
|---|---|
| `measurement_audit/` | Standalone fitting, ordering, inference and matched-set analysis |
| `data/` | Real-record demo, roles, plans, protocols, processed replay tables and expected results |
| `data/figure_source/` | All 63 panel-level CSV source tables for six main and seven supplementary figures |
| `data/figure_workbooks/` | Thirteen editable per-figure Excel source-data workbooks |
| `data/analysis_records/` | Scientific result tables supporting the figure panels; large CSVs are gzip-compressed without changing values |
| `data/provenance/` | Provider metadata, native-record inventory and raw-to-cache checks |
| `figures/` | Final figure-generation scripts with portable input/output paths |
| `analysis/` | Original scientific implementations and their source manifest |
| `docs/` | Dataset registry, definitions, panel map, legends and reproduction scope |
| `tools/` | Verified installation of separately distributed large inputs |

The panel map retains the original `source_data/` prefix: resolve it under
`data/figure_source/` in this repository. Numerical values and scientific units
are unchanged. Historical paths in protocol/provenance files identify original
inputs; the standalone CLI does not execute those paths.

## Recreate the figures

```powershell
.venv/Scripts/python -m pip install -r requirements-figures.txt
.venv/Scripts/python figures/render.py --which all --out results/figures
```

`--which main` draws the six main figures; `--which supplementary` draws the
seven supplementary figures. These commands use the released panel tables and
write PDF/PNG exports. Font availability can affect layout; final manual
typesetting changes in the submitted manuscript are not promised pixel for pixel.
Drawing figures does not fit models. For data definitions and source-to-panel
mapping see [the dictionary](docs/DATA_DICTIONARY.md) and
[panel map](docs/PANEL_DATA_MAP.csv).

## Install the separate data archive

The companion **`measurement-evaluation-data-v1.0.0.zip`** contains the complete
processed LIBS record cache and licensed provider-record archives. Download it
from the accompanying data deposit/release and retain its `.sha256` sidecar.
The unchanged native-input archive is available from the v1.0.0 data release:
https://github.com/mayako7/measurement-evaluation/releases/download/v1.0.0/measurement-evaluation-data-v1.0.0.zip .

```powershell
.venv/Scripts/python tools/install_full_data.py ../measurement-evaluation-data-v1.0.0.zip
.venv/Scripts/python -I -m measurement_audit verify --data-dir data --out results/full-verification
```

The installer accepts only manifest-listed paths, checks file sizes and SHA-256,
and refuses to overwrite a different existing file. The small repository supports
the demo, replay and figure drawing without this archive. Complete LIBS refitting
requires `data/libs_scan_cache.npz`. Provider ZIPs remain compressed in
`data/provider_archives/`; the installer does not unpack or preprocess them.

## Complete LIBS refitting and linked comparisons

```powershell
.venv/Scripts/python -I -m measurement_audit fit-nonlinear --data-dir data --out results/nonlinear
.venv/Scripts/python -I -m measurement_audit fit-linkage --data-dir data --out results/linkage
0..4 | ForEach-Object { .venv/Scripts/python -I -m measurement_audit infer --data-dir data --out results/linkage --fold $_ }
.venv/Scripts/python -I -m measurement_audit aggregate --data-dir data --out results/linkage
.venv/Scripts/python check_expected.py --data-dir data --nonlinear results/nonlinear --linkage results/linkage
```

Use `check_expected.py` as documented in [the reproduction guide](docs/REPRODUCIBILITY.md)
to compare complete results with archived tables. Fitting never reads expected
outcomes. The nonlinear analysis retains five 120-fit/30-test folds, three oxide
targets, 56 directed contexts and 32 record plans. The linkage analysis uses
distinct 60-fit/60-calibration/30-test roles. Acquisition actions and
hyperparameters are selected using fitting data only. Matched-set accounting
separates additions, removals and accepted orientation reversals; U-eBH uses
exact shared-uniform coupling rather than a selected favorable random draw.

The original clean-environment validation reproduced 95 arrays (103,173,210
elements) and six complete outcome tables exactly. Full nonlinear fitting took
about 11 minutes and linkage prediction fitting about 26 seconds on that machine;
inference adds time. See [validation and scope](docs/REPRODUCIBILITY.md). Native
provider preprocessing and all six-system raw fitting runs were not rerun in
that clean environment; those other results are supplied at processed-table
replay level, with original source available under `analysis/`.

## Data attribution and licensing

The **MIT license covers the software**, not third-party measurements. Provider
data retain their own licenses and attribution requirements. The five native
datasets rehosted in the companion archive are LIBS, Raman, WvaPol, sugarcane and
mango. Wheat native files are not rehosted because an explicit redistribution
license has not been verified. Obtain them from the provider when reconstructing
the original native-record pipeline. See [DATA_LICENSES.md](DATA_LICENSES.md) and
[dataset registry](docs/DATASET_REGISTRY.csv) for version and license details.

The LIBS cache contains binned released sequential ablation integrations, not
independent sample preparations or native instrument binaries. Equal record
counts do not imply equal instrument operating costs. Raman pairing follows
released formulation vectors. These definitions are part of the analysis.

## Citation

Citation metadata are in [CITATION.cff](CITATION.cff). Before the first public
release, the authors must replace the marked author fields there and the
copyright-holder field in [LICENSE](LICENSE). Add the repository URL and an
archival DOI only after they exist; update the manuscript's code-availability
statement to the same release. No publication status or DOI is asserted here.

For exact Windows wheels use `requirements-win-py312.lock`; it pins SHA-256
hashes as well as versions. An optional offline wheel bundle can be deposited
alongside the release. Plotting dependencies are a separate optional install. The companion
`measurement-evaluation-wheels-win-py312.zip` contains the tested numerical and
plotting wheels plus a hash-pinned `requirements-offline.lock`. Extract it next
to the repository and install without network access:

```powershell
.venv/Scripts/python -m pip --isolated --disable-pip-version-check install --no-index --find-links ../offline-wheels/wheelhouse --require-hashes -r ../offline-wheels/requirements-offline.lock
.venv/Scripts/python -m pip install --no-build-isolation --no-deps .
```

This optional wheel archive is specific to Windows x86-64 / Python 3.12.

## Six-main-figure submission update (12 December2026)

Figure4 promotes the controlled LIBS action-to-comparison result from the
SupplementaryFigure6 archive. Previous main Figures4 and5 are now Figures5 and6;
all seven supplementary figure numbers are unchanged. The dataset overview is
SupplementaryTable17, and SupplementaryTables1–17 are in `data/table_source/`.
The data include the complete transition table, all five primary action-only
folds, unrounded per-batch values and the correctness-reversal count definitions.
See [the submission mapping](docs/SIX_FIGURE_SUBMISSION_20261212.md).

The analytical code version1.0.1 is archived at
https://doi.org/10.5281/zenodo.25053350 . The six-figure display/data update is a
later repository update; it does not alter that immutable deposited version or
claim that the new display organization was already in the archived ZIP.
