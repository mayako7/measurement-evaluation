# Data attribution and licenses

MIT applies to original software in this repository. It does not relicense
provider records, their spectra or reference measurements. Preserve the
following attributions and the providers' license notices when reusing data.
Derived tables and caches retain the applicable source-data attribution terms;
where terms have not been verified, no new permission to redistribute is claimed.

| System | Provider/source | Version used | License / distribution |
|---|---|---|---|
| LIBS | Lepore, Dyar and Ytsma; https://doi.org/10.5281/zenodo.7566042 and https://doi.org/10.5281/zenodo.10287455 | 2023 DOI records; selected files SHA-256 pinned | CC BY 4.0; native records and derived cache in separate archive |
| Raman | Lange et al.; https://huggingface.co/chlange/datasets ; https://doi.org/10.1016/j.saa.2025.125861 | Eight named repositories; exact 24 Parquet files hashed | CC BY 4.0; historical repository commit was not recorded |
| WvaPol | Coindre et al.; https://doi.org/10.57745/WVAPOL ; https://doi.org/10.1002/ppj2.70059 | Dataset v2.1, 2026-01-20 | Etalab Open Licence 2.0 |
| Sugarcane | Chaix, Bendoula and Zgouz; https://doi.org/10.17632/mjttsjfj2s.1 | Dataset v1 | CC BY 4.0 |
| Mango | Anderson, Walsh, Subedi and Walsh; https://doi.org/10.17632/46htwnp833.6 | Repository v6; analyzed file MangoDMC_NIR_Data_v4.csv | CC BY 4.0; filename v4 is not repository v4 |
| Wheat | Council for Near Infrared Spectroscopy; https://cnirs.clubexpress.com/content.aspx?club_id=409746&module_id=239453&page_id=22 | 2016 shootout; selected five XLSX inputs hashed | No explicit redistribution license verified; native files omitted |

Licenses: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and
[Etalab Open Licence 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/).
Provider metadata and evidence are preserved in `data/provenance/` and the exact
file inventory in `data/provenance/RAW_FILE_INVENTORY.csv`.

Changes to the native data include complete-case filtering, material/formulation
matching, interpolation within supported wavelength ranges, LIBS wavelength
binning, fitting-only preprocessing and model-generated predictions. The
dataset registry and dictionary specify each transformation. These are
computational analyses of released data, not new measurements by their providers.

`data/figure_source/` includes generated results and the plotted representative
spectra needed to inspect the figures. It is not a substitute download or a
relicensing of the complete Wheat provider dataset. Obtain the provider's
permission if a planned reuse requires rights beyond the analysis outputs.
