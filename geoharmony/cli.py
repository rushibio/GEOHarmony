import argparse
import csv
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .cbioportal_ingest import fetch_cbioportal_study
from .custom_vars import custom_vars_signature, load_custom_vars
from .enrich import enrich_study_with_openalex
from .harmonize import (
    get_api_key,
    harmonize_cross_cohort_extras,
    harmonize_dataset,
    llm_triage_files,
    resolve_gemini_models,
)
from .ingest import (
    club_split_tables,
    fetch_and_extract_geo,
    fetch_layout_b_tables,
)
from .report import (
    _extract_country_from_samples,
    _resolve_patient_count,
    _summarize_resource_status,
    build_comparison_report,
    build_variable_discovery_table,
    export_single_project,
    format_fastq_availability,
    load_project_checkpoint,
    save_project_checkpoint,
)
from .sra_ingest import fetch_sra_project
from .sra_links import enrich_sample_links_with_ena

SRA_PREFIX_RE = re.compile(r"^(?:PRJ[NED][A-Z]?|SRP|ERP|DRP|SRX|ERX|DRX|SRR|ERR|DRR)\d+$", re.IGNORECASE)
CBIO_STUDY_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")


def classify_accession(acc: str) -> str:
    raw = acc.strip()
    if not raw:
        return "UNKNOWN"
    low = raw.lower()
    if low.startswith(("cbio:", "cbioportal:")):
        return "CBIOPORTAL"
    up = raw.upper()
    if re.match(r"^GSE\d+$", up):
        return "GEO"
    if SRA_PREFIX_RE.match(up):
        return "SRA"
    if CBIO_STUDY_RE.match(raw):
        return "CBIOPORTAL"
    return "UNKNOWN"


def _normalize_accession(raw_acc: str, acc_type: str) -> str:
    raw = raw_acc.strip()
    if acc_type == "CBIOPORTAL":
        return re.sub(r"^(?:cbio|cbioportal):", "", raw, flags=re.IGNORECASE).lower()
    return raw.upper()


def load_accessions_from_file(path: Union[str, Path]) -> List[str]:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return []
            fmap = {c.strip().lower(): c for c in reader.fieldnames}
            id_col = (
                fmap.get("accession")
                or fmap.get("project_id")
                or fmap.get("dataset_id")
                or fmap.get("study_id")
                or fmap.get("gse")
                or fmap.get("id")
                or reader.fieldnames[0]
            )
            return [row[id_col].strip() for row in reader if row.get(id_col) and row[id_col].strip()]

    return [
        ln.strip()
        for ln in p.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]


def run_pipeline(
    accessions: Sequence[str],
    out_dir: str = "geoharmony_out",
    raw_dir: str = "geoharmony_raw",
    local_supp_root: str = "local_supplements",
    resolve_fastq: bool = True,
    use_llm: bool = True,
    force_refresh: bool = False,
    export_csv: bool = False,
    profile: str = "oncology",
    enrich_openalex: bool = True,
    align_cross_cohort: bool = True,
    custom_vars: Optional[Union[str, Path, Sequence[Any], Dict[str, str]]] = None,
):
    t_total = time.perf_counter()
    custom_specs = load_custom_vars(custom_vars)
    custom_names = [sp.name for sp in custom_specs]
    cv_sig = custom_vars_signature(custom_specs)

    api_key = get_api_key() if use_llm else None
    llm_active = bool(api_key)
    models = []
    if llm_active:
        from google import genai
        models = resolve_gemini_models(genai.Client(api_key=api_key))

    print(
        f"GEOHarmony v1.4 | Datasets: {len(accessions)} | Profile: {profile} | "
        f"Custom Vars: {len(custom_specs)} | Tier 2 LLM: {models[:2] if llm_active else 'OFF'} | "
        f"Pass 2: {'ON' if (align_cross_cohort and llm_active) else 'OFF'}\n"
    )

    project_results = []
    all_reviews = []
    fresh_count = 0
    cached_count = 0
    ingestion_seconds = 0.0

    for raw_acc in accessions:
        raw_str = str(raw_acc).strip()
        if not raw_str:
            continue
        acc_type = classify_accession(raw_str)
        acc = _normalize_accession(raw_str, acc_type)
        print(f"--- {acc} [{acc_type}] ---")

        if acc_type == "UNKNOWN":
            msg = f"Unsupported accession '{raw_str}'. Expected GSE*, PRJNA/SRP/SRR*, or cBioPortal study ID (e.g. coadread_dfci_2016 or cbio:<id>)."
            print(f"  [SKIP] {msg}")
            all_reviews.append({
                "dataset_id": raw_str, "source_file": "N/A",
                "issue_type": "unsupported_accession", "raw_column": "", "details": msg,
            })
            continue

        if not force_refresh:
            ckpt = load_project_checkpoint(acc, profile=profile, custom_vars_sig=cv_sig)
            if ckpt is not None:
                harm_df, links_df, map_log, reviews, study_info, unjoined_tables, event_tables = ckpt
                cached_count += 1
                print(f"  [Checkpoint hit] Loaded {len(harm_df)} rows (unjoined={len(unjoined_tables)}, events={len(event_tables)}).")
                project_results.append({
                    "project_id": acc, "harm_df": harm_df, "links_df": links_df,
                    "map_log": map_log, "reviews": reviews, "study_info": study_info,
                    "unjoined_tables": unjoined_tables, "event_tables": event_tables, "xlsx_path": "",
                })
                all_reviews.extend(reviews)
                continue

        try:
            t0 = time.perf_counter()
            club_rev = []
            unjoined_tables = []
            event_tables = []

            if acc_type == "GEO":
                layout_a, links_df, study_info, ingest_mode = fetch_and_extract_geo(acc, raw_dir=raw_dir)
                t_ing = time.perf_counter() - t0
                print(f"  GEO Layout A [{ingest_mode}, {t_ing:.2f}s]: {len(layout_a)} samples, {layout_a.shape[1]} raw cols")
                triage_fn = llm_triage_files if llm_active else None
                supp_tables, triage_notes = fetch_layout_b_tables(
                    study_info, local_supp_root=local_supp_root, llm_triage_fn=triage_fn
                )
                for note in triage_notes:
                    print(f"  FTP triage -> {note['file']}: {note['action']} ({note['reason']})")
                merged_raw, club_rev, unjoined_tables, event_tables = club_split_tables(layout_a, supp_tables)
                if unjoined_tables:
                    ucols = [str(c) for _, udf in unjoined_tables for c in udf.columns if not str(c).lower().startswith("unnamed")]
                    study_info["unjoined_supp_cols"] = ", ".join(dict.fromkeys(ucols))
            elif acc_type == "SRA":
                merged_raw, links_df, study_info = fetch_sra_project(acc)
                t_ing = time.perf_counter() - t0
                print(f"  SRA/ENA Ingest [{t_ing:.2f}s]: {len(merged_raw)} samples, {merged_raw.shape[1]} raw cols | BioProject={study_info.get('bioproject_id') or 'none'}")
                if study_info.get("access_notice"):
                    club_rev.append({
                        "dataset_id": acc,
                        "source_file": f"{acc}_ena_filereport",
                        "issue_type": "controlled_access_data",
                        "raw_column": "submitted_ftp",
                        "details": f"Raw reads are access-controlled ({study_info['access_notice']}); public FASTQ URLs unavailable.",
                    })
            else:
                merged_raw, links_df, study_info = fetch_cbioportal_study(acc)
                t_ing = time.perf_counter() - t0
                print(f"  cBioPortal REST [{t_ing:.2f}s]: {len(merged_raw)} samples, {merged_raw.shape[1]} raw cols | Disease={study_info.get('study_disease') or 'N/A'}")

            study_info["_resolve_fastq"] = resolve_fastq

            t_par = time.perf_counter()
            study_for_llm = dict(study_info)
            with ThreadPoolExecutor(max_workers=3) as pool:
                fut_harm = pool.submit(harmonize_dataset, merged_raw, study_for_llm, llm_active, profile, custom_specs)
                fut_oa = pool.submit(enrich_study_with_openalex, dict(study_info)) if enrich_openalex else None
                fut_ena = (
                    pool.submit(enrich_sample_links_with_ena, links_df, study_info.get("bioproject_id", ""))
                    if (acc_type == "GEO" and resolve_fastq)
                    else None
                )

                harm_df, map_log, val_rev, _ = fut_harm.result()
                if fut_oa is not None:
                    study_info.update(fut_oa.result())
                if study_for_llm.get("study_disease") and not study_info.get("study_disease"):
                    study_info["study_disease"] = study_for_llm["study_disease"]
                if fut_ena is not None:
                    links_df = fut_ena.result()

            assert len(harm_df) == len(merged_raw), f"Row count drift on {acc}: {len(harm_df)} != {len(merged_raw)}"
            t_par_dt = time.perf_counter() - t_par

            reviews = club_rev + val_rev
            save_project_checkpoint(
                acc, harm_df, links_df, map_log, reviews, study_info,
                profile=profile, custom_vars_sig=cv_sig,
                unjoined_tables=unjoined_tables, event_tables=event_tables,
            )

            fresh_count += 1
            ingestion_seconds += (time.perf_counter() - t0)
            acc_st = _summarize_resource_status(links_df, resolve_fastq=resolve_fastq)
            fq_lbl = format_fastq_availability(study_info.get("source_type", "GEO"), links_df, harm_df, resolve_fastq=resolve_fastq, access_status=acc_st)
            n_pt = _resolve_patient_count(harm_df)
            disp_country = study_info.get("country") or _extract_country_from_samples(harm_df) or "N/A"
            print(
                f"  Harmonized [parallel={t_par_dt:.2f}s]: {len(harm_df)} rows | Patients: {n_pt or 'unverified'} | "
                f"Country: {disp_country} | FASTQ: {fq_lbl} | Flags: {len(reviews)}"
            )

            project_results.append({
                "project_id": acc, "harm_df": harm_df, "links_df": links_df,
                "map_log": map_log, "reviews": reviews, "study_info": study_info,
                "unjoined_tables": unjoined_tables, "event_tables": event_tables, "xlsx_path": "",
            })
            all_reviews.extend(reviews)

        except Exception as e:
            print(f"  [ERROR] {acc} failed without crashing run: {e}")
            all_reviews.append({
                "dataset_id": acc,
                "source_file": "N/A",
                "issue_type": "dataset_failed",
                "raw_column": "",
                "details": traceback.format_exc().splitlines()[-1],
            })

    t_p2 = time.perf_counter()
    cross_cols = []
    if align_cross_cohort and llm_active and len(project_results) >= 2:
        cross_cols = harmonize_cross_cohort_extras(
            project_results, profile=profile, use_llm=True, custom_var_names=custom_names
        )
    t_p2_dt = time.perf_counter() - t_p2

    t_exp = time.perf_counter()
    discovery_df = build_variable_discovery_table(project_results, custom_names)

    for res in project_results:
        pid = res["project_id"]
        proj_disc = discovery_df[discovery_df["project_id"] == pid].reset_index(drop=True) if not discovery_df.empty else None
        res["xlsx_path"] = export_single_project(
            pid,
            res["harm_df"],
            res["links_df"],
            res["map_log"],
            res["reviews"],
            out_dir=out_dir,
            unjoined_tables=res.get("unjoined_tables"),
            event_tables=res.get("event_tables"),
            study_info=res.get("study_info"),
            discovery_df=proj_disc,
            export_csv=export_csv,
        )

    run_mode = "cached" if (fresh_count == 0 and cached_count > 0) else ("fresh" if cached_count == 0 else "mixed")
    t_now = time.perf_counter()
    run_timing = {
        "run_mode": run_mode,
        "fresh_projects": fresh_count,
        "cached_projects": cached_count,
        "ingestion_seconds": round(ingestion_seconds, 2),
        "pass2_seconds": round(t_p2_dt, 2),
        "report_seconds": round(t_now - t_exp, 2),
        "total_seconds": round(t_now - t_total, 2),
    }

    summary_df, coverage_df, discovery_df, stats_df, review_df, report_html = build_comparison_report(
        project_results,
        all_reviews,
        out_dir=out_dir,
        profile=profile,
        cross_cohort_cols=cross_cols,
        custom_var_names=custom_names,
        runtime_seconds=run_timing["total_seconds"],
        run_timing=run_timing,
        discovery_df=discovery_df,
    )
    t_exp_dt = time.perf_counter() - t_exp
    t_final_dt = time.perf_counter() - t_total
    mode_tag = f"mode={run_mode} ({fresh_count} fresh, {cached_count} cached)"
    wb_names = [f"{r['project_id']}.xlsx" for r in project_results]
    print(
        f"\nExported {len(wb_names)} dataset workbook(s) {wb_names} + HTML Dashboard -> {report_html} "
        f"[{mode_tag}, pass2={t_p2_dt:.2f}s, report={t_exp_dt:.2f}s, total={t_final_dt:.2f}s]"
    )
    return summary_df, coverage_df, discovery_df, stats_df, review_df, project_results, report_html


def _interactive_cli_prompt():
    print("\n=== GEOHarmony v1.4 Interactive Mode ===")
    raw_in = input("1. Enter accession IDs (comma/space separated) or TXT/CSV file path: ").strip()
    if not raw_in:
        print("No accessions provided. Exiting.")
        sys.exit(0)
    p = Path(raw_in)
    if p.exists() and p.is_file():
        ids = load_accessions_from_file(p)
    else:
        ids = [x.strip() for x in re.split(r"[\s,;]+", raw_in) if x.strip()]
    cvars = input("2. Variables of interest (comma-separated, or press Enter for standard schema): ").strip() or None
    prof = input("3. Profile [oncology/general] (default: oncology): ").strip().lower() or "oncology"
    if prof not in ("oncology", "general"):
        prof = "oncology"
    out_dir = input("4. Output folder (default: geoharmony_out): ").strip() or "geoharmony_out"
    return ids, cvars, prof, out_dir


def main():
    # Subcommand: `geoharmony ui [--port 8765] [--out geoharmony_out]`
    if len(sys.argv) >= 2 and sys.argv[1].lower() == "ui":
        ui_p = argparse.ArgumentParser(prog="geoharmony ui", description="Launch local browser UI for GEOHarmony")
        ui_p.add_argument("--host", default="127.0.0.1")
        ui_p.add_argument("--port", type=int, default=8765)
        ui_p.add_argument("--out", default="geoharmony_out")
        ui_p.add_argument("--no-browser", action="store_true")
        uargs = ui_p.parse_args(sys.argv[2:])
        from .ui import start_web_ui
        start_web_ui(host=uargs.host, port=uargs.port, out_dir=uargs.out, open_browser=not uargs.no_browser)
        return

    parser = argparse.ArgumentParser(
        description="GEOHarmony v1.4: Dataset-Wise Clinical Harmonizer & Comparison Dashboard for GEO, SRA/ENA & cBioPortal"
    )
    parser.add_argument("-v", "--version", action="version", version="GEOHarmony 1.4.1")
    parser.add_argument("accessions", nargs="*", help="GEO (GSE*), SRA/ENA (PRJNA*/SRP*), or cBioPortal study IDs")
    parser.add_argument("-i", "--interactive", action="store_true", help="Prompt interactively for accessions and variables")
    parser.add_argument("--file", help="Path to a TXT or CSV file containing accession IDs")
    parser.add_argument("--vars", help="Variables of interest: comma-separated names or path to TXT/CSV/JSON dictionary")
    parser.add_argument("--out", default="geoharmony_out", help="Output folder for dataset workbooks & GEOHarmony_Report.html")
    parser.add_argument("--profile", choices=["oncology", "general"], default="oncology", help="Target schema profile")
    parser.add_argument("--no-fastq", action="store_true", help="Skip ENA FASTQ lookup")
    parser.add_argument("--no-llm", action="store_true", help="Deterministic Tier-1 rules/registry only (no API key)")
    parser.add_argument("--no-openalex", action="store_true", help="Skip OpenAlex paper & country lookup")
    parser.add_argument("--no-cross-cohort", action="store_true", help="Skip Pass 2 cross-cohort header alignment")
    parser.add_argument("--force", action="store_true", help="Ignore Parquet checkpoints and re-process")
    parser.add_argument("--export-csv", action="store_true", help="Also write raw per-dataset CSV files")
    parser.add_argument("--stats", action="store_true", help="Print per-column key statistics to terminal")
    args = parser.parse_args()

    ids = [tok.strip() for item in args.accessions for tok in re.split(r"[,;]+", item) if tok.strip()]
    if args.file:
        ids.extend(load_accessions_from_file(args.file))

    cvars = args.vars
    prof = args.profile
    out_dir = args.out

    if args.interactive or not ids:
        ids, cvars, prof, out_dir = _interactive_cli_prompt()

    summary_df, coverage_df, _, stats_df, _, _, report_html = run_pipeline(
        ids,
        out_dir=out_dir,
        resolve_fastq=not args.no_fastq,
        use_llm=not args.no_llm,
        force_refresh=args.force,
        export_csv=args.export_csv,
        profile=prof,
        enrich_openalex=not args.no_openalex,
        align_cross_cohort=not args.no_cross_cohort,
        custom_vars=cvars,
    )
    if not summary_df.empty:
        print("\n--- Cohort Comparison Summary ---")
        print(summary_df[["project_id", "source_type", "study_disease", "country", "samples", "fastq_resolved", "clinical_vars_count", "custom_vars_count", "workbook_file"]].to_string(index=False))
    if args.stats and not stats_df.empty:
        print("\n--- Key Column Statistics ---")
        print(stats_df[["project_id", "column", "dtype", "filled", "total", "missing_pct", "summary"]].to_string(index=False))
    print(f"\nOpen Comparison Dashboard -> {report_html}")


if __name__ == "__main__":
    main()
