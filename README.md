# GEOHarmony v1.4.1

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rushibio/GEOHarmony/blob/main/notebooks/GEOHarmony_Colab_Launcher.ipynb)

**Dataset-wise clinical metadata harmonizer, researcher-defined variable discovery engine, and offline HTML study dashboard** for **NCBI GEO (`GSE*`)**, **SRA / ENA (`PRJNA*`, `SRP*`, `SRR*`)**, and **cBioPortal (`coadread_dfci_2016`, `cbio:<id>`)**.

---

## What GEOHarmony Produces (Clean & Dataset-Wise)

Every run creates **one self-contained multi-sheet Excel workbook per dataset** (`<ID>.xlsx`) plus **one interactive comparison dashboard** (`GEOHarmony_Report.html`) with built-in `.xlsx` download buttons:

```text
geoharmony_out/
├── GEOHarmony_Report.html       # Side-by-side comparison dashboard (works offline)
├── GSE39582.xlsx                # Multi-sheet workbook for GSE39582 only
├── SRP613026.xlsx               # Multi-sheet workbook for SRP613026 only
└── coadread_dfci_2016.xlsx      # Multi-sheet workbook for coadread_dfci_2016 only
```

Each `<ID>.xlsx` workbook contains:
- `Study_Info` — Study title, disease, year, country, DOI/PubMed, access & FASTQ availability.
- `Clinical_Harmonized` — Standardized core clinical fields (`os_*`, `dss_*`, `pfs_*`, `dfs_*`, `rfs_*` kept strictly separate) + requested custom variables + untouched extra raw columns.
- `Sample_Data_Links` — Direct sample/FASTQ/supplement links and repository status.
- `Variable_Discovery` — 3-status discovery table (`Recognised`, `Possible match`, `Unresolved`) for researcher-requested variables.
- `Column_Stats` — Deterministic numeric (median, IQR, range) and categorical distributions.
- `Mapping_Log` — Full provenance with SSSOM ontology identifiers (`ontology_id`, `predicate_id`, `mapping_justification`).
- `Review_Queue` — Automated biological & quality-control alerts.
- `Unjoined_Supplements` / `Longitudinal_Events` — Preserved automatically whenever supplementary tables cannot be 1:1 joined or represent longitudinal patient events.

GEOHarmony **never merges rows across different datasets** and **never clutters your folder with loose CSVs** (pass `--export-csv` / `export_csv=True` only if you explicitly want raw CSVs).

---

## Option 1 — Google Colab (Zero Setup)

Click the **Open in Colab** badge at the top of this page:
1. Run **Cell 1** to install GEOHarmony (optionally add `GEMINI_API_KEY` in Colab Secrets for LLM semantic mapping).
2. Run **Cell 2** (`geoharmony.launch()`) to open the interactive form box, paste any accessions and comma-separated variables, view the comparison dashboard inline, and click **↓ `<ID>.xlsx`** to download each workbook.

---

## Option 2 — CLI & Local Browser Window (Terminal)

### Step 1: Install (Direct or from a Cloned Repo)
```bash
# Direct install from GitHub:
pip install git+https://github.com/rushibio/GEOHarmony.git

# OR if you cloned the repository locally:
git clone https://github.com/rushibio/GEOHarmony.git
cd GEOHarmony
pip install .
```

### Step 2: Set API Key (Optional)
Deterministic matching via the built-in NCBI BioSample + NCIt/CDISC registry works **offline with zero API key**. For LLM-assisted semantic discovery on unseen headers, set a Gemini key:
```bash
# Linux / macOS / WSL:
export GEMINI_API_KEY="your_api_key"

# Windows PowerShell:
$env:GEMINI_API_KEY="your_api_key"
```

### Step 3: Run GEOHarmony (Choose Your Mode)
```bash
# A. Guided Interactive Prompt (asks for accessions, variables, profile & output folder)
geoharmony

# B. Local Browser Input Window (opens http://127.0.0.1:8765 with one-click .xlsx downloads)
geoharmony ui

# C. One-Line Command (mix GEO, SRA/ENA & cBioPortal in one run)
geoharmony GSE39582 SRP613026 coadread_dfci_2016 --vars "blood_group, MSI, survival, age, kras_mutation" --stats --out geoharmony_out

# D. Batch File Input (TXT or CSV list of accessions)
geoharmony --file cohorts.csv --vars "MSI, survival, age" --out geoharmony_out

# E. Strictly Offline Deterministic Mode (no LLM calls)
geoharmony GSE39582 --no-llm --out geoharmony_out
```

> **Tip:** If your terminal doesn't find `geoharmony` on `PATH`, prefix any command above with `python -m` (for example: `python -m geoharmony` or `python -m geoharmony ui`).

### Step 4: Inspect Outputs
Open `geoharmony_out/GEOHarmony_Report.html` in your browser to compare cohorts, filter Variable Discovery leads, inspect survival & column statistics, and download each dataset's `<ID>.xlsx`.

---

## Option 3 — Python (Scripts & Notebooks)

### Step 1: Install
```bash
pip install git+https://github.com/rushibio/GEOHarmony.git
```

### Step 2: Run in a Notebook (Interactive Window)
```python
import geoharmony

geoharmony.launch()  # Opens input boxes + inline dashboard + per-dataset .xlsx downloads
```

### Step 3: Run Programmatically in a Python Script
```python
import os
import geoharmony

# Optional: enable LLM semantic mapping (omit for deterministic offline mode)
# os.environ["GEMINI_API_KEY"] = "your_api_key"

# 1. Run harmonization & variable discovery
res = geoharmony.run(
    "GSE39582, SRP613026, coadread_dfci_2016",
    custom_vars="blood_group, MSI, survival, age, kras_mutation, cms_subtype",
    profile="oncology",          # or "general"
    out_dir="geoharmony_out",
)

# 2. Inspect tables in Python
print(res.summary[["project_id", "source_type", "samples", "fastq_resolved", "workbook_file"]])
print(res.discovery)             # 3-status Variable Discovery Dictionary
print(res.stats("GSE39582"))     # Per-column deterministic statistics

# 3. Access generated dataset-wise Excel workbooks & HTML dashboard
print(res.workbooks)             # {'GSE39582': PosixPath('geoharmony_out/GSE39582.xlsx'), ...}
print(res.report_html)           # PosixPath('geoharmony_out/GEOHarmony_Report.html')

# 4. In Jupyter / Colab, render the interactive HTML dashboard inline:
# res.show_report()
```

---

## Key CLI Flags Reference

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `-i`, `--interactive` | auto if no IDs | Launch guided terminal prompt |
| `ui` (subcommand) | `127.0.0.1:8765` | Launch zero-dependency local browser UI |
| `--vars` | none | Comma-separated variable names or TXT/CSV/JSON file |
| `--file` | none | TXT or CSV file containing accession IDs |
| `--profile` | `oncology` | Schema profile (`oncology` or `general`) |
| `--stats` | off | Print per-column key statistics table to terminal |
| `--no-llm` | off | Run strictly offline using deterministic registry & rules |
| `--force` | off | Ignore local Parquet checkpoints and re-download fresh |
| `--export-csv` | off | Also export loose raw CSV files per dataset |
| `-v`, `--version` | — | Print installed GEOHarmony version |
