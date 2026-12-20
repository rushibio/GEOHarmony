---
name: geoharmony
description: Clinical metadata harmonizer, custom variable extractor, OpenAlex enricher, and resource link resolver for NCBI GEO (GSE), SRA/ENA (PRJNA, SRP, SRR), and cBioPortal studies.
---

# GEOHarmony Skill (v1.4)

Use this skill when a user provides GEO (`GSE*`), SRA/ENA (`PRJNA*`, `SRP*`, `SRR*`), or cBioPortal (`coadread_dfci_2016`, `cbio:<id>`) accessions and wants:
1. A cross-repository variable coverage matrix (`GEOHarmony_Report.html + dataset-wise <ID>.xlsx workbooks`, `MASTER_Coverage_Report.csv`, `run_summary.json`).
2. Standalone per-project workbooks (`Study_Info`, `Clinical_Harmonized`, `Sample_Data_Links`, `Mapping_Log`, `Review_Queue`, `Longitudinal_Events`).
3. Researcher-defined custom variables extracted cleanly via `--vars` (TXT/CSV/JSON).

## Command
```bash
geoharmony GSE39582 SRP613026 coadread_dfci_2016 --vars custom_vars.json --out geoharmony_out
```

## Key Flags
- `--file cohorts.csv|txt`: Load accession IDs from CSV or TXT.
- `--vars dict.json|csv|txt`: Extract custom researcher-defined variables.
- `--profile oncology|general`: Target core schema profile.
- `--no-llm`: Deterministic Tier-1 rules/synonyms only (no API key required).
- `--no-cross-cohort` / `--no-fastq` / `--no-openalex` / `--merge` / `--force`.
