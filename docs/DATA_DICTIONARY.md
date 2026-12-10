# Source data and record dictionary

`DATASET_REGISTRY.csv` identifies provider, exact release convention, license evidence, analysis grouping, endpoints, transformation and input archive for every system. `RAW_FILE_INVENTORY.csv` lists original paths, bytes, expected/observed SHA-256 and comparison status. Its LIBS pool-index JSON is a study-generated index, not a spectral acquisition.

`PANEL_DATA_MAP.csv` maps each figure/panel to a CSV, original source and definition. Each XLSX has a Readme sheet with the same definitions and flat typed data sheets. Conceptual panels are explicitly labelled as diagrams/identities. Data rows contain all plotted points, not just positive outcomes. CSV files use UTF-8, a single header row and dot decimal separators. Missing/undefined values are blank; zero remains numeric. Group/material IDs are text in the workbooks.

Common fields:

| Field | Meaning |
|---|---|
| material_id / material_or_formulation_id / leaf_id | Provider or declared formulation identifier. Raman triplets are analysis formulation keys; they are not separately verified specimen UUIDs. |
| group_id / cultivar_group / population_group | Unit kept together for the specified split. Cultivar grouping differs from individual leaf identity. |
| repetition / fold | Dependent cohort subdivision index, not an independent experiment. |
| A, B, condition | Named measurement context. A→B is directed acquisition; spectral curves retain their actual condition names. |
| spectral_coordinate | nm for LIBS/NIR and cm^-1 for Raman; coordinate index is zero-based. |
| display_normalized_signal | Released mean/interpolated signal divided by its own absolute peak for display only. Original unnormalized signals remain in the input archives. |
| advantage_pp / value in acquisition plots | 100 times directional-accuracy difference, second condition minus repeat unless panel definition explicitly names a rule comparator. |
| original / scaled | Matched acquisition contrasts in original and training-unit-variance retained-PC coordinates. |
| representation, setting, action, model | Frozen analysis labels; no method selection is performed by the source-data export. |
| x, y in payload tables | Actual plotting coordinates; category offsets in x carry layout only. y is a percentage or percentage-point contrast as specified by the panel. In mechanism curves x is log10 normalized penalty. |
| value, lo, hi in interval tables | Point estimate and displayed interval endpoints, in the stated property units or percentage points. |
| state / key / series | Retained rendering helpers from the original payload. `state=point_only` is a marker helper, NOT an assertion that a statistical comparison was accepted or that lo=hi. Use certified/outcome and interval endpoints for scientific status. |
| n_batches / n_pair_instances | Counts of evaluation instances sharing materials/contexts/plans. They must not be treated as independent sample sizes. |
| det_added / det_removed | Integer deterministic e-BH changes in unordered-pair membership. |
| det_accepted_orientation_flip | Accepted under both procedures with opposite predicted signs. Separate from added/removed membership. |
| U_expected_* | Exact expectation under the common independent uniform used to couple U-eBH; fractional counts are intentional. |
| *_U_n / *_U_FDP | Per-batch expected output count / empirical FDP averaged over the declared batches and U. They are not a new population FDR theorem or accepted-pair conditional-risk certificate. |
| calibration_fraction | Share of the outer training pool reserved for calibration, not fraction of all original records. |
| n_cal_units / n_cal_pairs / blocks_* | Distinct material/cultivar calibration units, possible disjoint pairs, or complete test-sized calibration blocks. They are different resources. |
| delta_raw, declared_difference, u | Declared property-difference threshold and hypothetical uniform error bound per reference. Pair uncertainty enlargement is 2u. These are sensitivity scenarios, not newly measured uncertainties. |
| fraction, percent, accepted_percent | Fractions and percentages are separate named columns. Divide percentages by100 before combining with fractions. |

`LIBS_RECORD_INDEX.csv` links all30,000 selected released integration columns to source files and cache rows. `cohort_metadata/MANGO_RECORD_INDEX.csv` lists cohort-record instances; the same fruit/record may appear in several overlapping cohorts. The mango unit table records year and role. Other cohort tables retain all analysis units and released reference values. The analyzed Mango CSV filename is v4 within repository release6.

Full saved values retain double precision, even where display formats show six decimals. Small nonzero numerical checks use scientific notation. Workbooks contain no analytical formulas that need Excel to reproduce model fitting; computations remain in the versioned code. They were exported, rendered and read back; no claim is made of a live Excel/Prism recalculation session.
