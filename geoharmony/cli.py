import argparse
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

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
    build_master_reports,
    export_single_project,
    load_project_checkpoint,
    save_project_checkpoint,
)
from .sra_ingest import fetch_sra_project
from .sra_links import enrich_sample_links_with_ena

SRA_PREFIX_RE = re.compile(r"^(?:PRJ[NED][A-Z]?|SRP|ERP|DRP|SRX|ERX|DRX|SRR|ERR|DRR)\d+$", re.IGNORECASE)


def classify_accession(acc: str) -> str:
    a = acc.strip().upper()
    if a.startswith("GSE"):
        return "GEO"
    if SRA_PREFIX_RE.match(a):
        return "SRA"
    return "UNKNOWN"


def run_pipeline(
    accessions: List[str],
    out_dir: str = "geoharmony_out",
    raw_dir: str = "geoharmony_raw",
    local_supp_root: str = "local_supplements",
    resolve_fastq: bool = True,
    use_llm: bool = True,
    force_refresh: bool = False,
    write_merged: bool = False,
    profile: str = "oncology",
    enrich_openalex: bool = True,
    align_cross_cohort: bool = True,
):
    t_total = time.perf_counter()
    api_key = get_api_key() if use_llm else None
    llm_active = bool(api_key)
    models = []
    if llm_active:
        from google import genai
        models = resolve_gemini_models(genai.Client(api_key=api_key))

    print(
        f"GEOHarmony v1.3 | Projects: {len(accessions)} | Profile: {profile} | "
        f"Tier 2 LLM: {models[:2] if llm_active else 'OFF'} | Cross-Cohort Pass 2: {'ON' if (align_cross_cohort and llm_active) else 'OFF'}\n"
    )

    project_results = []
    all_reviews = []

    for raw_acc in accessions:
        acc = raw_acc.strip().upper()
        if not acc:
            continue
        acc_type = classify_accession(acc)
        print(f"--- {acc} [{acc_type}] ---")

        if acc_type == "UNKNOWN":
            msg = f"Unsupported accession '{acc}'. Expected GSE*, PRJNA/EB/DB*, SRP*, SRX*, or SRR*."
            print(f"  [SKIP] {msg}")
            all_reviews.append({
                "dataset_id": acc, "source_file": "N/A",
                "issue_type": "unsupported_accession", "raw_column": "", "details": msg,
            })
            continue

        if not force_refresh:
            ckpt = load_project_checkpoint(acc, profile=profile)
            if ckpt is not None:
                harm_df, links_df, map_log, reviews, study_info, unjoined_tables, event_tables = ckpt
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
            else:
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

            study_info["_resolve_fastq"] = resolve_fastq
            # Run harmonization, OpenAlex enrichment, and ENA FASTQ lookup concurrently
            t_par = time.perf_counter()
            study_for_llm = dict(study_info)
            with ThreadPoolExecutor(max_workers=3) as pool:
                fut_harm = pool.submit(harmonize_dataset, merged_raw, study_for_llm, llm_active, profile)
                fut_oa = pool.submit(enrich_study_with_openalex, dict(study_info)) if enrich_openalex else None
                fut_ena = (
                    pool.submit(enrich_sample_links_with_ena, links_df, study_info.get("bioproject_id", ""))
                    if (acc_type == "GEO" and resolve_fastq)
                    else None
                )

                harm_df, map_log, val_rev, model_used = fut_harm.result()
                if fut_oa is not None:
                    study_info.update(fut_oa.result())
                if study_for_llm.get("study_disease"):
                    study_info["study_disease"] = study_for_llm["study_disease"]
                if fut_ena is not None:
                    links_df = fut_ena.result()

            assert len(harm_df) == len(merged_raw), f"Row count drift on {acc}: {len(harm_df)} != {len(merged_raw)}"
            t_par_dt = time.perf_counter() - t_par

            reviews = club_rev + val_rev
            save_project_checkpoint(
                acc, harm_df, links_df, map_log, reviews, study_info,
                profile=profile, unjoined_tables=unjoined_tables, event_tables=event_tables,
            )

            n_fq = int(links_df["fastq_urls"].notna().sum()) if "fastq_urls" in links_df.columns else 0
            n_pt = _resolve_patient_count(harm_df)
            print(
                f"  Harmonized [parallel={t_par_dt:.2f}s]: {len(harm_df)} rows | Patients: {n_pt or 'unverified'} | "
                f"Country: {study_info.get('country') or _extract_country_from_samples(harm_df) or 'N/A'} | FASTQ: {n_fq}/{len(links_df)} | Flags: {len(reviews)}"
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
        cross_cols = harmonize_cross_cohort_extras(project_results, profile=profile, use_llm=True)
    t_p2_dt = time.perf_counter() - t_p2

    t_exp = time.perf_counter()
    for res in project_results:
        res["xlsx_path"] = export_single_project(
            res["project_id"],
            res["harm_df"],
            res["links_df"],
            res["map_log"],
            res["reviews"],
            out_dir=out_dir,
            unjoined_tables=res.get("unjoined_tables"),
            event_tables=res.get("event_tables"),
            study_info=res.get("study_info"),
        )

    summary_df, coverage_df, review_df, master_xlsx = build_master_reports(
        project_results,
        all_reviews,
        out_dir=out_dir,
        write_merged=write_merged,
        profile=profile,
        cross_cohort_cols=cross_cols,
    )
    t_exp_dt = time.perf_counter() - t_exp
    t_all_dt = time.perf_counter() - t_total
    print(
        f"\nExported {len(project_results)} workbooks + Master overview -> {master_xlsx} "
        f"[pass2={t_p2_dt:.2f}s, export={t_exp_dt:.2f}s, total={t_all_dt:.2f}s]"
    )
    return summary_df, coverage_df, review_df, project_results, master_xlsx


def main():
    parser = argparse.ArgumentParser(
        description="GEOHarmony v1.3: Plug-and-Play Clinical Harmonizer & FASTQ Resolver for GEO & SRA/ENA"
    )
    parser.add_argument("accessions", nargs="*", help="GEO (GSE*) or SRA/ENA (PRJNA*, SRP*, SRR*) IDs")
    parser.add_argument("--file", help="Path to a text file with one accession per line")
    parser.add_argument("--out", default="geoharmony_out", help="Output directory")
    parser.add_argument("--profile", choices=["oncology", "general"], default="oncology", help="Target schema profile")
    parser.add_argument("--no-fastq", action="store_true", help="Skip ENA FASTQ lookup")
    parser.add_argument("--no-llm", action="store_true", help="Tier 1 deterministic rules/cache only")
    parser.add_argument("--no-openalex", action="store_true", help="Skip OpenAlex/ROR paper & country lookup")
    parser.add_argument("--no-cross-cohort", action="store_true", help="Skip Pass 2 cross-cohort alignment")
    parser.add_argument("--force", action="store_true", help="Ignore Parquet checkpoints and re-process")
    parser.add_argument("--merge", action="store_true", help="Also write MERGED_harmonized_clinical.csv")
    args = parser.parse_args()

    ids = list(args.accessions)
    if args.file:
        ids.extend([ln.strip() for ln in Path(args.file).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")])
    if not ids:
        parser.error("Provide at least one accession ID or --file path.")

    summary_df, coverage_df, _, _, _ = run_pipeline(
        ids,
        out_dir=args.out,
        resolve_fastq=not args.no_fastq,
        use_llm=not args.no_llm,
        force_refresh=args.force,
        write_merged=args.merge,
        profile=args.profile,
        enrich_openalex=not args.no_openalex,
        align_cross_cohort=not args.no_cross_cohort,
    )
    print("\n--- Project Summary ---")
    print(summary_df[["project_id", "source_type", "study_disease", "country", "samples", "clinical_vars_count", "fastq_resolved"]].to_string(index=False))
    print("\n--- Coverage Report ---")
    print(coverage_df.to_string(index=False))


if __name__ == "__main__":
    main()
