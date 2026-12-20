import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .config import CORE_SCHEMA, PROFILES, REAL_CLINICAL_FIELDS, TECHNICAL_BOILERPLATE_COLS, get_cache_dir
from .dashboard import build_html_dashboard
from .stats import compute_batch_column_stats, compute_project_column_stats

CHECKPOINT_SCHEMA_VERSION = "1.4.3"

CORE_REQUEST_ALIASES = {
    "msi": ["msi_status"],
    "tmb": ["tmb_value"],
    "pd_l1": ["pd_l1_status"],
    "pdl1": ["pd_l1_status"],
    "hrd": ["hrd_status"],
    "mrd": ["mrd_status"],
    "ctdna": ["ctdna_status"],
    "survival": [
        "os_months", "os_status", "dss_months", "dss_status",
        "pfs_months", "pfs_status", "dfs_months", "dfs_status",
        "rfs_months", "rfs_status",
    ],
    "os": ["os_months", "os_status"],
    "dss": ["dss_months", "dss_status"],
    "pfs": ["pfs_months", "pfs_status"],
    "dfs": ["dfs_months", "dfs_status"],
    "rfs": ["rfs_months", "rfs_status"],
    "gender": ["sex"],
    "therapy": ["treatment"],
    "chemo": ["treatment"],
    "chemotherapy": ["treatment"],
}

ASSAY_SHORT_LABELS = {
    "COPY_NUMBER_ALTERATION": "CNA",
    "MRNA_EXPRESSION": "mRNA",
    "MUTATION_EXTENDED": "Mutation",
    "PROTEIN_LEVEL": "Protein",
    "PROTEIN_LEVEL_RPPA": "RPPA",
    "METHYLATION": "Methylation",
    "STRUCTURAL_VARIANT": "SV",
    "GENERIC_ASSAY": "Generic Assay",
    "MICRO_RNA_EXPRESSION": "miRNA",
    "GENESET_SCORE": "GeneSet",
}


def _norm_key(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")


def _extract_country_from_samples(df: pd.DataFrame) -> str:
    loc_cols = [c for c in df.columns if _norm_key(c) in ("geo_loc_name", "country", "geographic_location", "location_country")]
    found = []
    for col in loc_cols:
        for val in df[col].dropna().astype(str).unique():
            head = val.split(":")[0].strip()
            if head and head.lower() not in ("not applicable", "not collected", "missing", "unknown", "na"):
                if head not in found:
                    found.append(head)
    return "; ".join(found[:3])


def _summarize_resource_status(links_df: pd.DataFrame, resolve_fastq: bool = True) -> str:
    if not resolve_fastq:
        return "NOT_CHECKED"
    if links_df.empty:
        return "UNRESOLVED"
    if "resource_status" in links_df.columns and links_df["resource_status"].notna().any():
        vals = set(links_df["resource_status"].dropna().astype(str))
        if "AVAILABLE" in vals:
            return "AVAILABLE"
        if "RESTRICTED" in vals:
            return "RESTRICTED"
        if "FETCH_FAILED" in vals:
            return "FETCH_FAILED"
        return "UNRESOLVED"
    for col in ("fastq_urls", "submitted_urls", "supplementary_file_urls", "series_supplementary_urls"):
        if col in links_df.columns and links_df[col].notna().any():
            return "AVAILABLE"
    return "UNRESOLVED"


def format_fastq_availability(
    source_type: str,
    links_df: pd.DataFrame,
    harm_df: pd.DataFrame,
    resolve_fastq: bool = True,
    access_status: str = "UNRESOLVED",
) -> str:
    total = len(harm_df)
    src = str(source_type or "").strip()
    if src == "cBioPortal":
        return "N/A (cBioPortal)"
    if not resolve_fastq:
        return "Not checked"

    n_fq = int(links_df["fastq_urls"].notna().sum()) if "fastq_urls" in links_df.columns else 0
    if n_fq > 0:
        return f"{n_fq} / {total}"

    if access_status == "RESTRICTED":
        return f"0 / {total} (Restricted)"

    if src == "GEO":
        has_sra = (
            ("sra_links" in links_df.columns and (links_df["sra_links"].fillna("").astype(str).str.strip() != "").any())
            or ("srx_accession" in links_df.columns and (links_df["srx_accession"].fillna("").astype(str).str.strip() != "").any())
        )
        strat_txt = (
            " ".join(links_df["library_strategy"].dropna().astype(str).unique()).lower()
            if "library_strategy" in links_df.columns else ""
        )
        has_seq_strat = any(k in strat_txt for k in ("rna-seq", "wxs", "wgs", "atac", "chip", "amplicon", "bisulfite", "scrna", "seq"))
        if not has_sra and not has_seq_strat:
            return "N/A (Microarray)"
        return f"0 / {total} (No public runs)"

    return f"0 / {total}"


def summarize_assay_label(raw_assay: str, max_items: int = 2) -> Tuple[str, str]:
    if not raw_assay:
        return "N/A", "N/A"
    parts = [p.strip() for p in re.split(r"[;,]+", str(raw_assay)) if p.strip()]
    pretty = [ASSAY_SHORT_LABELS.get(p.upper(), p) for p in dict.fromkeys(parts)]
    full_label = "; ".join(pretty) if pretty else "N/A"
    if len(pretty) <= max_items and len(full_label) <= 36:
        return full_label, full_label
    if len(pretty) > max_items:
        shown = ", ".join(pretty[:max_items])
        return f"{shown} (+{len(pretty) - max_items} more)", full_label
    return full_label[:33] + "...", full_label


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    _parquet_safe(df).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _checkpoint_paths(project_id: str) -> Tuple[Path, Path, Path, Path]:
    ckpt_dir = Path(get_cache_dir()) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", project_id)
    return (
        ckpt_dir,
        ckpt_dir / f"{safe_id}_harmonized.parquet",
        ckpt_dir / f"{safe_id}_links.parquet",
        ckpt_dir / f"{safe_id}_meta.json",
    )


def _parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].astype("string")
    return out


def save_project_checkpoint(
    project_id: str,
    harm_df: pd.DataFrame,
    links_df: pd.DataFrame,
    map_log: List[Dict],
    reviews: List[Dict],
    study_info: Dict,
    profile: str = "oncology",
    custom_vars_sig: str = "none",
    unjoined_tables: Optional[List[Tuple[str, pd.DataFrame]]] = None,
    event_tables: Optional[List[Tuple[str, pd.DataFrame]]] = None,
) -> None:
    ckpt_dir, h_p, l_p, m_p = _checkpoint_paths(project_id)
    _atomic_write_parquet(harm_df, h_p)
    _atomic_write_parquet(links_df, l_p)
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", project_id)

    unjoined_refs = []
    for idx, (src_name, udf) in enumerate(unjoined_tables or [], start=1):
        fname = f"{safe_id}_unjoined_{idx}.parquet"
        _atomic_write_parquet(udf, ckpt_dir / fname)
        unjoined_refs.append({"src_name": src_name, "file": fname})

    event_refs = []
    for idx, (src_name, edf) in enumerate(event_tables or [], start=1):
        fname = f"{safe_id}_event_{idx}.parquet"
        _atomic_write_parquet(edf, ckpt_dir / fname)
        event_refs.append({"src_name": src_name, "file": fname})

    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "profile": profile,
        "custom_vars_sig": custom_vars_sig,
        "mapping_log": map_log,
        "reviews": reviews,
        "study_info": study_info,
        "unjoined_refs": unjoined_refs,
        "event_refs": event_refs,
    }
    _atomic_write_text(m_p, json.dumps(payload, indent=2))


def load_project_checkpoint(
    project_id: str,
    profile: str = "oncology",
    custom_vars_sig: str = "none",
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame, List[Dict], List[Dict], Dict, List[Tuple[str, pd.DataFrame]], List[Tuple[str, pd.DataFrame]]]]:
    ckpt_dir, h_p, l_p, m_p = _checkpoint_paths(project_id)
    if not (h_p.exists() and l_p.exists() and m_p.exists()):
        return None
    try:
        meta = json.loads(m_p.read_text(encoding="utf-8"))
        if (
            meta.get("schema_version") != CHECKPOINT_SCHEMA_VERSION
            or meta.get("profile") != profile
            or meta.get("custom_vars_sig", "none") != custom_vars_sig
        ):
            return None
        unjoined = [
            (ref["src_name"], pd.read_parquet(ckpt_dir / ref["file"]))
            for ref in meta.get("unjoined_refs", [])
            if (ckpt_dir / ref["file"]).exists()
        ]
        events = [
            (ref["src_name"], pd.read_parquet(ckpt_dir / ref["file"]))
            for ref in meta.get("event_refs", [])
            if (ckpt_dir / ref["file"]).exists()
        ]
        return (
            pd.read_parquet(h_p),
            pd.read_parquet(l_p),
            meta.get("mapping_log", []),
            meta.get("reviews", []),
            meta.get("study_info", {"dataset_id": project_id, "source_type": "UNKNOWN", "title": ""}),
            unjoined,
            events,
        )
    except Exception:
        return None


def _resolve_patient_count(df: pd.DataFrame) -> int:
    for col in ("patient_id", "inferred_patient_id"):
        if col in df.columns and df[col].notna().any():
            return int(df[col].dropna().nunique())
    return 0


def build_variable_discovery_table(
    project_results: List[Dict],
    custom_var_names: Sequence[str],
) -> pd.DataFrame:
    cols = [
        "requested_variable", "project_id", "raw_header", "dtype",
        "sample_values", "proposed_interpretation", "status", "confidence", "method",
    ]
    if not custom_var_names:
        return pd.DataFrame(columns=cols)

    rows = []
    for req_var in custom_var_names:
        match_targets = {req_var} | set(CORE_REQUEST_ALIASES.get(req_var, []))
        for res in project_results:
            pid = res["project_id"]
            found_any = False

            for entry in res.get("map_log", []):
                tgt = str(entry.get("target_column", "") or "")
                st = str(entry.get("status", "") or "")
                cand = str(entry.get("candidate_for", "") or "")
                raw_c = str(entry.get("raw_column", "") or "")
                is_coll = "collision_preserved" in str(entry.get("method", "") or "").lower()

                if tgt in match_targets and st == "Recognised" and not is_coll:
                    rows.append({
                        "requested_variable": req_var,
                        "project_id": pid,
                        "raw_header": raw_c,
                        "dtype": entry.get("dtype", ""),
                        "sample_values": entry.get("sample_values", ""),
                        "proposed_interpretation": tgt,
                        "status": "Recognised",
                        "confidence": entry.get("confidence", 1.0),
                        "method": entry.get("method", ""),
                    })
                    found_any = True
                elif cand in match_targets and st in ("Possible match", "Unresolved"):
                    rows.append({
                        "requested_variable": req_var,
                        "project_id": pid,
                        "raw_header": raw_c,
                        "dtype": entry.get("dtype", ""),
                        "sample_values": entry.get("sample_values", ""),
                        "proposed_interpretation": entry.get("reason", "") or f"Candidate for {cand}",
                        "status": st,
                        "confidence": entry.get("confidence", 0.0),
                        "method": entry.get("method", ""),
                    })
                    found_any = True

            if not found_any:
                rows.append({
                    "requested_variable": req_var,
                    "project_id": pid,
                    "raw_header": "",
                    "dtype": "",
                    "sample_values": "",
                    "proposed_interpretation": "Not present in cohort metadata",
                    "status": "Unresolved",
                    "confidence": 0.0,
                    "method": "",
                })

    return pd.DataFrame(rows, columns=cols)


def export_single_project(
    project_id: str,
    harm_df: pd.DataFrame,
    links_df: pd.DataFrame,
    map_log: List[Dict],
    reviews: List[Dict],
    out_dir: str = "geoharmony_out",
    unjoined_tables: Optional[List[Tuple[str, pd.DataFrame]]] = None,
    event_tables: Optional[List[Tuple[str, pd.DataFrame]]] = None,
    study_info: Optional[Dict] = None,
    discovery_df: Optional[pd.DataFrame] = None,
    export_csv: bool = False,
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    always_keep = {"dataset_id", "sample_id", "raw_sample_title", "platform", "source_file"}
    keep_cols = [c for c in harm_df.columns if c in always_keep or harm_df[c].notna().any()]
    compact_df = harm_df[keep_cols]

    map_df = pd.DataFrame(map_log) if map_log else pd.DataFrame(
        columns=[
            "dataset_id", "source_file", "raw_column", "target_column",
            "ontology_id", "ontology_label", "predicate_id", "mapping_justification",
            "method", "confidence", "status", "reason",
        ]
    )
    rev_df = pd.DataFrame(reviews) if reviews else pd.DataFrame(
        columns=["dataset_id", "source_file", "issue_type", "raw_column", "details"]
    )
    stats_df, _ = compute_project_column_stats(compact_df, project_id)

    xlsx_path = out_path / f"{project_id}.xlsx"
    tmp_xlsx = out_path / f".{project_id}.tmp.xlsx"
    with pd.ExcelWriter(tmp_xlsx, engine="openpyxl") as writer:
        if study_info:
            acc_status = _summarize_resource_status(links_df, resolve_fastq=study_info.get("_resolve_fastq", True))
            si_row = {
                "project_id": project_id,
                "source_type": study_info.get("source_type", ""),
                "bioproject_id": study_info.get("bioproject_id", ""),
                "study_title": study_info.get("title", ""),
                "study_disease": study_info.get("study_disease", ""),
                "pub_year": study_info.get("pub_year", ""),
                "country": study_info.get("country") or _extract_country_from_samples(harm_df),
                "doi": study_info.get("doi", ""),
                "pubmed_id": study_info.get("pubmed_id", ""),
                "data_access_status": acc_status,
                "fastq_availability": format_fastq_availability(
                    study_info.get("source_type", "GEO"), links_df, harm_df,
                    resolve_fastq=study_info.get("_resolve_fastq", True), access_status=acc_status,
                ),
                "samples": len(harm_df),
                "resolved_patients": _resolve_patient_count(harm_df) or "unverified",
            }
            pd.DataFrame([si_row]).to_excel(writer, sheet_name="Study_Info", index=False)
        compact_df.to_excel(writer, sheet_name="Clinical_Harmonized", index=False)
        links_df.to_excel(writer, sheet_name="Sample_Data_Links", index=False)
        if discovery_df is not None and not discovery_df.empty:
            discovery_df.to_excel(writer, sheet_name="Variable_Discovery", index=False)
        stats_df.to_excel(writer, sheet_name="Column_Stats", index=False)
        map_df.to_excel(writer, sheet_name="Mapping_Log", index=False)
        rev_df.to_excel(writer, sheet_name="Review_Queue", index=False)
        if unjoined_tables:
            for idx, (_, udf) in enumerate(unjoined_tables, start=1):
                sheet = "Unjoined_Supplements" if idx == 1 else f"Unjoined_Supp_{idx}"
                udf.to_excel(writer, sheet_name=sheet[:31], index=False)
        if event_tables:
            for idx, (_, edf) in enumerate(event_tables, start=1):
                sheet = "Longitudinal_Events" if idx == 1 else f"Events_{idx}"
                edf.to_excel(writer, sheet_name=sheet[:31], index=False)
    os.replace(tmp_xlsx, xlsx_path)

    if export_csv:
        csv_dir = out_path / f"{project_id}_csv"
        csv_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_csv(compact_df, csv_dir / f"{project_id}_clinical.csv")
        _atomic_write_csv(links_df, csv_dir / f"{project_id}_links.csv")
        _atomic_write_csv(map_df, csv_dir / f"{project_id}_mapping_log.csv")
        _atomic_write_csv(rev_df, csv_dir / f"{project_id}_review_queue.csv")
        _atomic_write_csv(stats_df, csv_dir / f"{project_id}_column_stats.csv")

    return xlsx_path


def build_comparison_report(
    project_results: List[Dict],
    all_reviews: List[Dict],
    out_dir: str = "geoharmony_out",
    profile: str = "oncology",
    cross_cohort_cols: Optional[List[str]] = None,
    custom_var_names: Optional[Sequence[str]] = None,
    runtime_seconds: Optional[float] = None,
    run_timing: Optional[Dict] = None,
    discovery_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    schema = PROFILES.get(profile, CORE_SCHEMA)
    meta_skip = {_norm_key(x) for x in TECHNICAL_BOILERPLATE_COLS}
    report_vars = [c for c in schema if _norm_key(c) not in meta_skip]
    custom_list = list(dict.fromkeys(custom_var_names or []))
    custom_only = [
        c for c in custom_list
        if c not in report_vars and not any(a in report_vars for a in CORE_REQUEST_ALIASES.get(c, []))
    ]

    col_counts: Dict[str, int] = {}
    for r in project_results:
        for c in r["harm_df"].columns:
            if c not in schema and c not in custom_only and _norm_key(c) not in meta_skip and r["harm_df"][c].notna().any():
                col_counts[c] = col_counts.get(c, 0) + 1

    shared_extras = sorted({
        c for c, cnt in col_counts.items()
        if cnt >= 2 or (cross_cohort_cols and c in cross_cohort_cols)
    })
    if profile == "general":
        shared_extras = sorted(col_counts.keys())

    all_report_vars = report_vars + custom_only + [c for c in shared_extras if c not in report_vars + custom_only]

    cov_rows = [{"variable": "samples (total)"}, {"variable": "resolved_patients"}]
    for var in all_report_vars:
        if var == "disease":
            label = "disease (sample-level)"
        elif var in custom_only:
            label = f"{var} [custom]"
        else:
            label = var
        cov_rows.append({"variable": label})

    summary_rows = []
    for res in project_results:
        pid = res["project_id"]
        hdf = res["harm_df"]
        ldf = res["links_df"]
        info = res["study_info"]
        total = len(hdf)
        n_pt = _resolve_patient_count(hdf)

        cov_rows[0][pid] = total
        cov_rows[1][pid] = n_pt if n_pt > 0 else "unverified"

        populated_clinical = []
        populated_custom = []
        for idx, var in enumerate(all_report_vars, start=2):
            filled = int(hdf[var].notna().sum()) if var in hdf.columns else 0
            cov_rows[idx][pid] = f"{filled} / {total}"
            if filled > 0:
                if var in REAL_CLINICAL_FIELDS or var in shared_extras:
                    populated_clinical.append(var)
                if var in custom_list:
                    populated_custom.append(var)

        for req_v in custom_list:
            if req_v not in populated_custom:
                aliases = CORE_REQUEST_ALIASES.get(req_v, [])
                if any(a in hdf.columns and hdf[a].notna().any() for a in aliases):
                    populated_custom.append(req_v)

        own_extras = [
            c for c in hdf.columns
            if c not in schema and c not in custom_only and _norm_key(c) not in meta_skip and hdf[c].notna().any()
        ]

        raw_strats = (
            "; ".join(sorted(set(ldf["library_strategy"].dropna().astype(str))))
            if "library_strategy" in ldf.columns and ldf["library_strategy"].notna().any()
            else "; ".join(sorted(set(hdf["platform"].dropna().astype(str))))
        )
        assay_short, assay_full = summarize_assay_label(raw_strats)
        acc_status = _summarize_resource_status(ldf, resolve_fastq=info.get("_resolve_fastq", True))
        fq_display = format_fastq_availability(
            info.get("source_type", "GEO"), ldf, hdf,
            resolve_fastq=info.get("_resolve_fastq", True), access_status=acc_status,
        )

        summary_rows.append({
            "project_id": pid,
            "source_type": info.get("source_type", "GEO"),
            "study_disease": info.get("study_disease", ""),
            "pub_year": info.get("pub_year", ""),
            "country": info.get("country") or _extract_country_from_samples(hdf),
            "doi": info.get("doi", ""),
            "samples": total,
            "resolved_patients": n_pt if n_pt > 0 else "unverified",
            "assay_or_platform": assay_short,
            "assay_details": assay_full,
            "data_access_status": acc_status,
            "fastq_resolved": fq_display,
            "clinical_vars_count": len(populated_clinical),
            "clinical_vars_found": ", ".join(populated_clinical),
            "custom_vars_count": len(populated_custom),
            "custom_vars_found": ", ".join(populated_custom),
            "extra_raw_cols_count": len(own_extras),
            "unjoined_supp_cols": info.get("unjoined_supp_cols", ""),
            "event_tables_count": len(res.get("event_tables") or []),
            "review_flags": len(res["reviews"]),
            "workbook_file": f"{pid}.xlsx",
            "project_workbook": str(res["xlsx_path"]),
        })

    coverage_df = pd.DataFrame(cov_rows)
    summary_df = pd.DataFrame(summary_rows)
    review_df = pd.DataFrame(all_reviews) if all_reviews else pd.DataFrame(
        columns=["dataset_id", "source_file", "issue_type", "raw_column", "details"]
    )
    if discovery_df is None:
        discovery_df = build_variable_discovery_table(project_results, custom_list)
    stats_df, stats_by_project = compute_batch_column_stats(project_results, priority_cols=all_report_vars)

    timing_meta = dict(run_timing or {})
    if runtime_seconds is not None and "total_seconds" not in timing_meta:
        timing_meta["total_seconds"] = round(runtime_seconds, 2)

    report_html_path = build_html_dashboard(
        summary_df=summary_df,
        coverage_df=coverage_df,
        discovery_df=discovery_df,
        review_df=review_df,
        project_results=project_results,
        stats_by_project=stats_by_project,
        out_path=out_path / "GEOHarmony_Report.html",
        custom_vars_requested=custom_list,
        runtime_seconds=runtime_seconds,
        run_timing=timing_meta,
    )

    return summary_df, coverage_df, discovery_df, stats_df, review_df, report_html_path
