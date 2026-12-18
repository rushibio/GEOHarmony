---
name: geoharmony
description: Plug-and-play clinical metadata harmonizer, coverage reporter, OpenAlex enricher, and FASTQ link resolver for NCBI GEO (GSE) and SRA/ENA (PRJNA, SRP, SRR) datasets.
---

# GEOHarmony Skill

Use this skill when a user provides GEO (`GSE*`) or SRA/ENA (`PRJNA*`, `PRJEB*`, `SRP*`, `SRR*`) accessions and wants:
1. A cross-dataset variable availability matrix (`MASTER_Overview.xlsx`, `MASTER_Coverage_Report.csv`).
2. Compact standalone per-project clinical workbooks (`projects/<ID>/<ID>.xlsx`) with untouched raw IDs and non-core variables.
3. Sample-level FASTQ download links (`<ID>_links.csv`) and OpenAlex publication/country metadata.

## Command
```bash
python -m geoharmony.cli GSE39582 GSE50760 PRJNA218851 GSE200997 --out geoharmony_out
```

## Flags
- `--profile oncology|general`: Oncology schema (default) or disease-agnostic universal core.
- `--file ids.txt`: Read accessions from a newline-delimited file.
- `--no-llm`: Deterministic Tier-1 rules and cache only.
- `--no-cross-cohort`: Skip Pass 2 cross-cohort alignment of shared non-core columns.
- `--no-fastq`: Skip ENA FASTQ resolution on GEO inputs.
- `--no-openalex`: Skip OpenAlex publication/country lookup.
- `--merge`: Also write `MERGED_harmonized_clinical.csv`.
- `--force`: Ignore per-project Parquet checkpoints and re-process.
