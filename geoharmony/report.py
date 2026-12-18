import re
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .config import CORE_SCHEMA, PROFILES, REAL_CLINICAL_FIELDS, TECHNICAL_BOILERPLATE_COLS, get_cache_dir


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

CHECKPOINT_SCHEMA_VERSION = "1.3"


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
    return (
        ckpt_dir,
        ckpt_dir / f"{project_id}_harmonized.parquet",
        ckpt_dir / f"{project_id}_links.parquet",
        ckpt_dir / f"{project_id}_meta.json",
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
    unjoined_tables: Optional[List[Tuple[str, pd.DataFrame]]] = None,
    event_tables: Optional[List[Tuple[str, pd.DataFrame]]] = None,
) -> None:
    ckpt_dir, h_p, l_p, m_p = _checkpoint_paths(project_id)
    _atomic_write_parquet(harm_df, h_p)
    _atomic_write_parquet(links_df, l_p)

    unjoined_refs = []
    for idx, (src_name, udf) in enumerate(unjoined_tables or [], start=1):
        fname = f"{project_id}_unjoined_{idx}.parquet"
        _atomic_write_parquet(udf, ckpt_dir / fname)
        unjoined_refs.append({"src_name": src_name, "file": fname})

    event_refs = []
    for idx, (src_name, edf) in enumerate(event_tables or [], start=1):
        fname = f"{project_id}_event_{idx}.parquet"
        _atomic_write_parquet(edf, ckpt_dir / fname)
        event_refs.append({"src_name": src_name, "file": fname})

    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "profile": profile,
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
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame, List[Dict], List[Dict], Dict, List[Tuple[str, pd.DataFrame]], List[Tuple[str, pd.DataFrame]]]]:
    ckpt_dir, h_p, l_p, m_p = _checkpoint_paths(project_id)
    if not (h_p.exists() and l_p.exists() and m_p.exists()):
        return None
    try:
        meta = json.loads(m_p.read_text(encoding="utf-8"))
        if meta.get("schema_version") != CHECKPOINT_SCHEMA_VERSION or meta.get("profile") != profile:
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
) -> Path:
    proj_dir = Path(out_dir) / "projects" / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)

    always_keep = {"dataset_id", "sample_id", "raw_sample_title", "platform", "source_file"}
    keep_cols = [c for c in harm_df.columns if c in always_keep or harm_df[c].notna().any()]
    compact_df = harm_df[keep_cols]

    map_df = pd.DataFrame(map_log) if map_log else pd.DataFrame(
        columns=["dataset_id", "source_file", "raw_column", "target_column", "method", "confidence"]
    )
    rev_df = pd.DataFrame(reviews) if reviews else pd.DataFrame(
        columns=["dataset_id", "source_file", "issue_type", "raw_column", "details"]
    )

    _atomic_write_csv(compact_df, proj_dir / f"{project_id}_clinical.csv")
    _atomic_write_csv(links_df, proj_dir / f"{project_id}_links.csv")
    _atomic_write_csv(map_df, proj_dir / f"{project_id}_mapping_log.csv")
    _atomic_write_csv(rev_df, proj_dir / f"{project_id}_review_queue.csv")

    xlsx_path = proj_dir / f"{project_id}.xlsx"
    tmp_xlsx = proj_dir / f".{project_id}.tmp.xlsx"
    with pd.ExcelWriter(tmp_xlsx, engine="openpyxl") as writer:
        if study_info:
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
                "data_access_status": _summarize_resource_status(links_df, resolve_fastq=study_info.get("_resolve_fastq", True)),
                "samples": len(harm_df),
                "resolved_patients": _resolve_patient_count(harm_df) or "unverified",
            }
            pd.DataFrame([si_row]).to_excel(writer, sheet_name="Study_Info", index=False)
        compact_df.to_excel(writer, sheet_name="Clinical_Harmonized", index=False)
        links_df.to_excel(writer, sheet_name="Sample_Data_Links", index=False)
        map_df.to_excel(writer, sheet_name="Mapping_Log", index=False)
        rev_df.to_excel(writer, sheet_name="Review_Queue", index=False)
        if unjoined_tables:
            for idx, (src_name, udf) in enumerate(unjoined_tables, start=1):
                sheet = "Unjoined_Supplements" if idx == 1 else f"Unjoined_Supp_{idx}"
                udf.to_excel(writer, sheet_name=sheet[:31], index=False)
                _atomic_write_csv(udf, proj_dir / f"{project_id}_unjoined_supp_{idx}.csv")
        if event_tables:
            for idx, (src_name, edf) in enumerate(event_tables, start=1):
                sheet = "Longitudinal_Events" if idx == 1 else f"Events_{idx}"
                edf.to_excel(writer, sheet_name=sheet[:31], index=False)
                _atomic_write_csv(edf, proj_dir / f"{project_id}_events_{idx}.csv")
    os.replace(tmp_xlsx, xlsx_path)

    return xlsx_path


def build_master_reports(
    project_results: List[Dict],
    all_reviews: List[Dict],
    out_dir: str = "geoharmony_out",
    write_merged: bool = False,
    profile: str = "oncology",
    cross_cohort_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    schema = PROFILES.get(profile, CORE_SCHEMA)
    meta_skip = {_norm_key(x) for x in TECHNICAL_BOILERPLATE_COLS}
    report_vars = [c for c in schema if c not in meta_skip]

    col_counts: Dict[str, int] = {}
    for r in project_results:
        for c in r["harm_df"].columns:
            if c not in schema and _norm_key(c) not in meta_skip and r["harm_df"][c].notna().any():
                col_counts[c] = col_counts.get(c, 0) + 1

    shared_extras = sorted({
        c for c, cnt in col_counts.items()
        if cnt >= 2 or (cross_cohort_cols and c in cross_cohort_cols)
    })
    if profile == "general":
        shared_extras = sorted(col_counts.keys())

    report_vars = report_vars + [c for c in shared_extras if c not in report_vars]

    cov_rows = [{"variable": "samples (total)"}, {"variable": "resolved_patients"}]
    for var in report_vars:
        cov_rows.append({"variable": "disease (sample-level)" if var == "disease" else var})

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
        for idx, var in enumerate(report_vars, start=2):
            filled = int(hdf[var].notna().sum()) if var in hdf.columns else 0
            cov_rows[idx][pid] = f"{filled} / {total}"
            if filled > 0 and (var in REAL_CLINICAL_FIELDS or var in shared_extras):
                populated_clinical.append(var)

        own_extras = [
            c for c in hdf.columns
            if c not in schema and _norm_key(c) not in meta_skip and hdf[c].notna().any()
        ]

        n_fq = int(ldf["fastq_urls"].notna().sum()) if "fastq_urls" in ldf.columns else 0
        strats = (
            ", ".join(sorted(set(ldf["library_strategy"].dropna().astype(str))))
            if "library_strategy" in ldf.columns and ldf["library_strategy"].notna().any()
            else ", ".join(sorted(set(hdf["platform"].dropna().astype(str))))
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
            "assay_or_platform": strats,
            "data_access_status": _summarize_resource_status(ldf, resolve_fastq=info.get("_resolve_fastq", True)),
            "fastq_resolved": f"{n_fq} / {total}",
            "clinical_vars_count": len(populated_clinical),
            "clinical_vars_found": ", ".join(populated_clinical),
            "extra_raw_cols_count": len(own_extras),
            "unjoined_supp_cols": info.get("unjoined_supp_cols", ""),
            "event_tables_count": len(res.get("event_tables") or []),
            "review_flags": len(res["reviews"]),
            "project_workbook": str(res["xlsx_path"]),
        })

    coverage_df = pd.DataFrame(cov_rows)
    summary_df = pd.DataFrame(summary_rows)
    review_df = pd.DataFrame(all_reviews) if all_reviews else pd.DataFrame(
        columns=["dataset_id", "source_file", "issue_type", "raw_column", "details"]
    )

    _atomic_write_csv(coverage_df, out_path / "MASTER_Coverage_Report.csv")
    _atomic_write_csv(summary_df, out_path / "MASTER_Project_Summary.csv")
    _atomic_write_csv(review_df, out_path / "MASTER_Review_Queue.csv")

    master_xlsx = out_path / "MASTER_Overview.xlsx"
    tmp_master = out_path / ".MASTER_Overview.tmp.xlsx"
    with pd.ExcelWriter(tmp_master, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Project_Summary", index=False)
        coverage_df.to_excel(writer, sheet_name="Coverage_Report", index=False)
        review_df.to_excel(writer, sheet_name="All_Review_Queue", index=False)
    os.replace(tmp_master, master_xlsx)

    if write_merged and project_results:
        records = [rec for r in project_results for rec in r["harm_df"].to_dict("records")]
        merged_df = pd.DataFrame(records)
        front = [c for c in ("dataset_id", "sample_id", "raw_sample_title", "patient_id", "inferred_patient_id") if c in merged_df.columns]
        core_mid = [c for c in schema if c in merged_df.columns and c not in front and c not in ("platform", "source_file")]
        tail = [c for c in ("platform", "source_file") if c in merged_df.columns]
        extras = sorted([c for c in merged_df.columns if c not in front + core_mid + tail])
        merged_df = merged_df[front + core_mid + extras + tail]
        _atomic_write_csv(merged_df, out_path / "MERGED_harmonized_clinical.csv")

    return summary_df, coverage_df, review_df, master_xlsx
