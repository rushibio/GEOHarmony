import io
import re
from typing import Dict, List

import pandas as pd
import requests

ENA_SEARCH_URL = "https://www.ebi.ac.uk/ena/portal/api/search"
ENA_FIELDS = [
    "run_accession",
    "experiment_accession",
    "sample_accession",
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
            if part:
                urls.append(f"https://{part}" if not part.startswith("http") else part)
    return "; ".join(dict.fromkeys(urls))


def _query_ena_batch(accessions: List[str], field_name: str, chunk_size: int = 35) -> pd.DataFrame:
    frames = []
    unique_accs = sorted(set(a for a in accessions if a))
    for i in range(0, len(unique_accs), chunk_size):
        chunk = unique_accs[i : i + chunk_size]
        query_str = " OR ".join(f'{field_name}="{a}"' for a in chunk)
        try:
            resp = requests.post(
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
            if resp.status_code == 200 and resp.text.strip():
                df = pd.read_csv(io.StringIO(resp.text), sep="\t", dtype=str)
                if not df.empty:
                    frames.append(df)
        except Exception as e:
            print(f"  [ENA lookup warning on {field_name} chunk: {str(e)[:100]}]")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=ENA_FIELDS)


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


def enrich_sample_links_with_ena(links_df: pd.DataFrame) -> pd.DataFrame:
    df = links_df.copy()
    if df.empty:
        return df

    df["srx_accession"] = df["sra_links"].map(lambda x: _extract_first(x, r"\b([SED]RX\d+)\b"))
    df["biosample_accession"] = df["biosample_links"].map(lambda x: _extract_first(x, r"\b(SAM[NED][A-Z]?\d+)\b"))

    srx_list = [x for x in df["srx_accession"].unique() if x]
    srx_lookup = {}
    if srx_list:
        ena_df = _query_ena_batch(srx_list, "experiment_accession")
        srx_lookup = _collapse_runs(ena_df, "experiment_accession")

    missing_bs = [
        bs for srx, bs in zip(df["srx_accession"], df["biosample_accession"])
        if (not srx or srx not in srx_lookup) and bs
    ]
    bs_lookup = {}
    if missing_bs:
        ena_bs_df = _query_ena_batch(missing_bs, "sample_accession")
        bs_lookup = _collapse_runs(ena_bs_df, "sample_accession")

    new_cols = [
        "srr_runs", "library_strategy", "library_layout",
        "instrument_model", "total_read_count", "fastq_urls", "submitted_urls",
    ]
    enriched_rows = []
    for srx, bs in zip(df["srx_accession"], df["biosample_accession"]):
        info = srx_lookup.get(srx) or bs_lookup.get(bs) or {}
        enriched_rows.append({c: info.get(c, pd.NA) for c in new_cols})

    return pd.concat([df, pd.DataFrame(enriched_rows, index=df.index)], axis=1)
