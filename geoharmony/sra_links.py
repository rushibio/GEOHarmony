import io
import re
from typing import Dict, List, Tuple

import pandas as pd

from .ingest import HTTP_SESSION

ENA_FILEREPORT_URL = "https://www.ebi.ac.uk/ena/portal/api/filereport"
ENA_SEARCH_URL = "https://www.ebi.ac.uk/ena/portal/api/search"
ENA_FIELDS = [
    "run_accession",
    "experiment_accession",
    "sample_accession",
    "secondary_sample_accession",
    "library_strategy",
    "library_layout",
    "instrument_model",
    "read_count",
    "fastq_ftp",
    "submitted_ftp",
]


def _extract_first(text: str, pattern: str) -> str:
    if pd.isna(text):
        return ""
    m = re.search(pattern, str(text), flags=re.IGNORECASE)
    return m.group(1).upper() if m else ""


def _format_ftp_list(series: pd.Series) -> str:
    urls = []
    for cell in series.dropna().astype(str):
        for part in cell.split(";"):
            part = part.strip()
            if part and " " not in part:
                urls.append(f"https://{part}" if not part.startswith(("http://", "https://", "ftp://")) else part)
    return "; ".join(dict.fromkeys(urls))


def _query_ena_project(bioproject_id: str) -> Tuple[pd.DataFrame, bool]:
    if not bioproject_id:
        return pd.DataFrame(columns=ENA_FIELDS), False
    try:
        resp = HTTP_SESSION.get(
            ENA_FILEREPORT_URL,
            params={
                "accession": bioproject_id.strip().upper(),
                "result": "read_run",
                "fields": ",".join(ENA_FIELDS),
                "format": "tsv",
                "limit": "0",
            },
            timeout=30,
        )
        if resp.status_code >= 500 or resp.status_code == 429:
            return pd.DataFrame(columns=ENA_FIELDS), True
        if resp.status_code == 200 and resp.text.strip() and len(resp.text.splitlines()) >= 2:
            return pd.read_csv(io.StringIO(resp.text), sep="\t", dtype=str), False
        return pd.DataFrame(columns=ENA_FIELDS), False
    except Exception as e:
        print(f"  [ENA project filereport error ({bioproject_id}): {str(e)[:100]}]")
        return pd.DataFrame(columns=ENA_FIELDS), True


def _query_ena_batch(accessions: List[str], field_name: str, chunk_size: int = 35) -> Tuple[pd.DataFrame, bool]:
    frames = []
    failed = False
    unique_accs = sorted(set(a for a in accessions if a))
    for i in range(0, len(unique_accs), chunk_size):
        chunk = unique_accs[i : i + chunk_size]
        query_str = " OR ".join(f'{field_name}="{a}"' for a in chunk)
        try:
            resp = HTTP_SESSION.post(
                ENA_SEARCH_URL,
                data={
                    "result": "read_run",
                    "query": query_str,
                    "fields": ",".join(ENA_FIELDS),
                    "format": "tsv",
                    "limit": "0",
                },
                timeout=30,
            )
            if resp.status_code >= 500 or resp.status_code == 429:
                failed = True
            elif resp.status_code == 200 and resp.text.strip():
                df = pd.read_csv(io.StringIO(resp.text), sep="\t", dtype=str)
                if not df.empty:
                    frames.append(df)
        except Exception as e:
            failed = True
            print(f"  [ENA lookup warning on {field_name} chunk: {str(e)[:100]}]")
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=ENA_FIELDS)), failed


def _collapse_runs(ena_df: pd.DataFrame, key_col: str) -> Dict[str, Dict]:
    out = {}
    if ena_df.empty or key_col not in ena_df.columns:
        return out

    for acc, grp in ena_df.groupby(key_col):
        runs = sorted(set(grp["run_accession"].dropna().astype(str)))
        strats = sorted(set(grp["library_strategy"].dropna().astype(str)))
        layouts = sorted(set(grp["library_layout"].dropna().astype(str)))
        insts = sorted(set(grp["instrument_model"].dropna().astype(str)))
        reads = pd.to_numeric(grp["read_count"], errors="coerce").dropna().sum()

        out[str(acc).upper()] = {
            "srr_runs": "; ".join(runs),
            "library_strategy": "; ".join(strats),
            "library_layout": "; ".join(layouts),
            "instrument_model": "; ".join(insts),
            "total_read_count": int(reads) if reads > 0 else pd.NA,
            "fastq_urls": _format_ftp_list(grp["fastq_ftp"]) or pd.NA,
            "submitted_urls": _format_ftp_list(grp["submitted_ftp"]) or pd.NA,
        }
    return out


def _apply_geo_fallbacks(df: pd.DataFrame, fetch_failed: bool = False) -> pd.DataFrame:
    for target_col, src_col in (
        ("library_strategy", "_geo_library_strategy"),
        ("instrument_model", "_geo_instrument_model"),
    ):
        if src_col in df.columns:
            fallback = df[src_col].replace("", pd.NA)
            df[target_col] = df[target_col].combine_first(fallback)
            df = df.drop(columns=[src_col])

    def _row_status(r):
        for col in ("fastq_urls", "submitted_urls", "supplementary_file_urls", "series_supplementary_urls"):
            val = r.get(col)
            if pd.notna(val) and str(val).strip():
                if "protected" in str(val).lower() or "dbgap" in str(val).lower():
                    return "RESTRICTED"
                return "AVAILABLE"
        return "FETCH_FAILED" if fetch_failed else "UNRESOLVED"

    df["resource_status"] = df.apply(_row_status, axis=1)
    return df


def enrich_sample_links_with_ena(links_df: pd.DataFrame, bioproject_id: str = "") -> pd.DataFrame:
    df = links_df.copy()
    if df.empty:
        return df

    df["srx_accession"] = df["sra_links"].map(lambda x: _extract_first(x, r"\b([SED]RX\d+)\b"))
    df["biosample_accession"] = df["biosample_links"].map(lambda x: _extract_first(x, r"\b(SAM[NED][A-Z]?\d+)\b"))

    new_cols = [
        "srr_runs", "library_strategy", "library_layout",
        "instrument_model", "total_read_count", "fastq_urls", "submitted_urls",
    ]
    srx_list = [x for x in df["srx_accession"].unique() if x]
    bs_list = [x for x in df["biosample_accession"].unique() if x]

    if not srx_list and not bs_list:
        for c in new_cols:
            df[c] = pd.NA
        return _apply_geo_fallbacks(df, fetch_failed=False)

    srx_lookup: Dict[str, Dict] = {}
    bs_lookup: Dict[str, Dict] = {}
    any_failed = False

    if bioproject_id:
        proj_df, pf = _query_ena_project(bioproject_id)
        any_failed = any_failed or pf
        if not proj_df.empty:
            srx_lookup.update(_collapse_runs(proj_df, "experiment_accession"))
            bs_lookup.update(_collapse_runs(proj_df, "sample_accession"))
            bs_lookup.update(_collapse_runs(proj_df, "secondary_sample_accession"))

    missing_srx = [x for x in srx_list if x not in srx_lookup]
    if missing_srx:
        b_df, bf = _query_ena_batch(missing_srx, "experiment_accession")
        any_failed = any_failed or bf
        srx_lookup.update(_collapse_runs(b_df, "experiment_accession"))

    missing_bs = [
        bs for srx, bs in zip(df["srx_accession"], df["biosample_accession"])
        if (not srx or srx not in srx_lookup) and bs and bs not in bs_lookup
    ]
    if missing_bs:
        b_df2, bf2 = _query_ena_batch(missing_bs, "sample_accession")
        any_failed = any_failed or bf2
        bs_lookup.update(_collapse_runs(b_df2, "sample_accession"))

    enriched_rows = []
    for srx, bs in zip(df["srx_accession"], df["biosample_accession"]):
        info = srx_lookup.get(srx) or bs_lookup.get(bs) or {}
        enriched_rows.append({c: info.get(c, pd.NA) for c in new_cols})

    out = pd.concat([df, pd.DataFrame(enriched_rows, index=df.index)], axis=1)
    return _apply_geo_fallbacks(out, fetch_failed=any_failed)
