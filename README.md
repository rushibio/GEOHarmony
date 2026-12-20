# GEOHarmony v1.4

Plug-and-play clinical metadata harmonizer, researcher-defined custom variable discovery engine, OpenAlex publication enricher, and offline HTML study dashboard for **NCBI GEO (`GSE*`)**, **SRA / ENA (`PRJNA*`, `SRP*`, `SRR*`)**, and **cBioPortal (`coadread_dfci_2016`, `cbio:<study_id>`)**.

## Key Features
- **Cross-Repository Harmonization:** Mix GEO, SRA/ENA, and cBioPortal studies in one call to produce per-project Excel workbooks (`Study_Info`, `Clinical_Harmonized`, `Sample_Data_Links`, `Mapping_Log`, `Column_Stats`, `Review_Queue`, plus `Unjoined_Supplements` / `Longitudinal_Events`), `MASTER_Overview.xlsx`, `MASTER_Report.html`, and `run_summary.json`.
- **Versioned Semantic Variable Registry & SSSOM Provenance:** Bundles curated NCBI BioSample + NCIt/CDISC synonyms, dtype guards, and anti-patterns (`geoharmony/registry.json`), logs SSSOM fields (`ontology_id`, `predicate_id`, `mapping_justification`), and keeps all five survival endpoints (`os_*`, `dss_*`, `pfs_*`, `dfs_*`, `rfs_*`) strictly separate.
- **Researcher-Defined Custom Variables & Discovery (`--vars`):** Pass comma-separated variable names or TXT/CSV/JSON dictionaries to get deterministic-first + Pydantic-validated 4-state LLM resolution and a clean 3-status **Variable Discovery Dictionary** (`Recognised` / `Possible match` / `Unresolved`).
- **Zero-Token Study Dashboard & Column Stats (`--stats`):** Generates a self-contained cBioPortal-style HTML report (`MASTER_Report.html`) with study metadata cards, expandable assay labels, clear FASTQ availability (`N/A (cBioPortal)` / `N/A (Microarray)` / `Restricted`), interactive Variable Discovery filters, numeric IQR/range bars, and categorical distributions.
- **Zero-Code Colab Launcher:** Open `notebooks/GEOHarmony_Colab_Launcher.ipynb` to enter accessions and variables in form fields and inspect the dashboard inline.

## Installation
```bash
pip install git+https://github.com/rushibio/GEOHarmony.git
export GEMINI_API_KEY="your_api_key"  # optional; deterministic Tier-1 works offline without an API key
```

## CLI Quickstart
```bash
# Mix GEO, SRA/ENA, and cBioPortal + custom variables + terminal column stats
geoharmony GSE39582 SRP613026 coadread_tcga_pan_can_atlas_2018 --vars "blood_group, MSI, survival, age, kras_mutation, cms_subtype" --stats --out geoharmony_out

# Load accessions from a TXT or CSV file
geoharmony --file cohorts.csv --vars custom_vars.json --out geoharmony_out

# Deterministic offline mode (no API key)
geoharmony GSE39582 --profile oncology --no-llm --out geoharmony_out
```

## Python API
```python
import geoharmony

res = geoharmony.run(
    "GSE39582, SRP613026, coadread_tcga_pan_can_atlas_2018",
    custom_vars="blood_group, MSI, survival, age, kras_mutation, cms_subtype",
    out_dir="geoharmony_out",
)
print(res.summary)
print(res.discovery)
print(res.stats("GSE39582"))
res.show_report()  # renders MASTER_Report.html inline in Colab/Jupyter
```
