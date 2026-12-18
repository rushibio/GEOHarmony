# GEOHarmony v1.3

Plug-and-play clinical metadata harmonizer, variable coverage reporter, publication enricher, and sample-level FASTQ resolver for **NCBI GEO (`GSE*`)** and **SRA / ENA (`PRJNA*`, `PRJEB*`, `SRP*`, `ERP*`, `SRR*`)**.

## Key Features
- **Compact Per-Project Workbooks + Master Comparison Index:** Outputs a standalone, zero-empty-column Excel workbook and CSV set per project (`projects/<ID>/<ID>.xlsx`), plus `MASTER_Overview.xlsx` (`Project_Summary`, `Coverage_Report`, `All_Review_Queue`) so researchers can inspect variable coverage before selecting datasets.
- **Untouched Raw IDs & Non-Core Variables:** Preserves `sample_id` and `raw_sample_title` verbatim for downstream joins with count matrices/MAF/FASTQ files, stores regex-extracted patient stems additively in `inferred_patient_id`, and keeps project-specific extra variables with their exact raw headers and values.
- **Pass 2 Cross-Cohort Alignment:** When running multiple projects, automatically aligns shared non-core, non-ID clinical columns appearing across 2 or more studies while leaving single-project columns and all ID columns untouched.
- **Zero-Waste FTP Triage & scRNA-seq Collapsing:** Uses 64 KB HTTP `Range` peeks + an LLM file-triage gate to skip expression matrices, unpacks `.gz`/`.zip`/`.tar`/`.xlsx` supplements, collapses multi-row single-cell tables to sample-constant clinical attributes, and preserves unjoined supplements in an `Unjoined_Supplements` sheet.
- **ENA FASTQ & OpenAlex/ROR Enrichment:** Resolves direct `fastq_ftp`/`submitted_ftp` URLs, `library_strategy`, `library_layout`, and `read_count` via ENA, and attaches original publication year, DOI, and country/institution metadata via NCBI Entrez `elink` + OpenAlex.

## Installation
```bash
pip install -e .
export GEMINI_API_KEY="your_api_key"
```

## Quickstart
```bash
# Mix GEO and SRA/BioProject accessions in one command
geoharmony GSE39582 GSE50760 PRJNA218851 GSE200997 --out geoharmony_out

# Disease-agnostic / non-cancer profile
geoharmony GSE123456 --profile general --out geoharmony_out

# Load accessions from a text file (one per line)
geoharmony --file cohorts.txt --out geoharmony_out

# Deterministic rules only (--no-llm) or also export a stacked CSV (--merge)
geoharmony GSE39582 GSE14333 --no-llm --merge
```

## Paper Supplements (Layout D)
Drop any manually downloaded paper clinical table into `local_supplements/<PROJECT_ID>/` before running. GEOHarmony unpacks and joins it automatically.
