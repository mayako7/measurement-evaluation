# Reproduction scope and validation

The supported entry points are the installed `measurement_audit` package and
`figures/render.py`. Only Windows x86-64 / Python 3.12.16 has been executed.
The CLI requires a virtual environment and records versions and dependency
locations in `ENVIRONMENT.json`. Data paths are explicit and output paths must
be outside the data directory.

## Levels of reproduction

1. **Small real-record demo:** fits all three oxide tasks for two conditions,
   checks information-matched controls and runs 96 comparison batches.
2. **Six-system numerical replay:** recomputes manuscript summaries from included
   processed scientific tables. This does not refit native records.
3. **Complete newly added LIBS analyses:** the separate cache supports all five
   nonlinear and common-role linkage folds, full e-BH / U-eBH inference and
   aggregation under the frozen roles and scan plans.
4. **Original broader implementation:** `analysis/` supplies byte-preserved source
   for the other original experiments. That historical native-data layout is not
   claimed to be a newly validated standalone pipeline.

## Prior complete fitting validation (2026-12-08)

Installation used an ordinary wheel and isolated Python in a fresh venv outside
the original project. NumPy, pandas, SciPy, scikit-learn, joblib and threadpoolctl
all imported from that venv. Complete nonlinear, linkage and inference runs
reproduced 95 arrays / 103,173,210 elements exactly and six complete outcome
tables within the declared comparison tolerance (maximum array difference 0).
See `VALIDATION_20261208.json` for the archived scientific summary and source
hashes. Package-level data verification was subsequently adapted to allow
optional large files; numerical fitting engines are byte-identical.

The public-release validation is recorded separately in
`RELEASE_VALIDATION.json`. It identifies what was rerun for this packaging,
including the small-input and installed-data modes, rather than treating the
earlier complete fits as newly executed.

## Compare complete fresh outputs

After `fit-nonlinear`, `fit-linkage`, all five `infer` calls and `aggregate`:

```powershell
.venv/Scripts/python check_expected.py --data-dir data --nonlinear results/nonlinear --linkage results/linkage
```

Read `check_expected.py --help` for the precise interface. Expected tables are
validation targets only, never inputs to model/hyperparameter selection. The
comparison tolerance is 1e-12; BLAS/platform changes can affect floating-point
equality. The distribution makes no untested cross-platform equality claim.

## Input verification

`DATA_MANIFEST.json` lists required small inputs and optional large inputs.
Missing optional files are explicitly reported; a missing required file or a
hash mismatch fails verification. Installation of the data archive verifies
each file against this manifest, prevents path traversal and refuses to replace
a modified input. The native provider ZIP files keep their own contents and
license notices; no automatic preprocessing or Wheat redistribution is implied.
