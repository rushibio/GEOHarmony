import io
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

import pandas as pd

from .ingest import HTTP_SESSION, clean_df_missing

ENA_FILEREPORT_URL = "https://www.ebi.ac.uk/ena/portal/api/filereport"
ENA_SAMPLE_XML_URL = "https://www.ebi.ac.uk/ena/browser/api/xml"

SRA_REPORT_FIELDS = [
    "study_accession",
    "secondary_study_accession",
    "sample_accession",
    "secondary_sample_accession",
    "experiment_accession",
    "run_accession",
    "study_title",
    "sample_title",
    "sample_alias",
    "scientific_name",
    "library_strategy",
    "library_layout",
    "instrument_model",
    "read_count",
    "fastq_ftp",
    "submitted_ftp",
]

HOST_URL_RE = re.compile(r"^(?:https?://|ftp://|[a-z0-9.-]+\.[a-z]{2,}/)", re.IGNORECASE)


def _format_ftp_urls(series: pd.Series) -> Tuple[str, str]:
    """
    Splits real FTP/HTTP file paths from plain-text access notices
    (e.g., 'Protected file(s). Go to dbGap') so notices are never mangled with 'https://'.
    Returns (urls_str, notices_str).
    """
    urls: List[str] = []
    notices: List[str] = []
    for cell in series.dropna().astype(str):
        for part in cell.split(";"):
            part = part.strip()
            if not part:
                continue
            if " " in part or not HOST_URL_RE.match(part):
                notices.append(part)
            else:
                urls.append(f"https://{part}" if not part.startswith(("http://", "https://", "ftp://")) else part)
    return "; ".join(dict.fromkeys(urls)), "; ".join(dict.fromkeys(notices))


def _fetch_ena_biosample_attributes(sample_accs: List[str], chunk_size: int = 25) -> Dict[str, Dict[str, str]]:
    attr_map: Dict[str, Dict[str, str]] = {}
    unique_accs = sorted(set(a.strip() for a in sample_accs if a and str(a).strip()))

    for i in range(0, len(unique_accs), chunk_size):
        chunk = unique_accs[i : i + chunk_size]
        url = f"{ENA_SAMPLE_XML_URL}/{','.join(chunk)}?includeLinks=false"
        try:
            resp = HTTP_SESSION.get(url, timeout=30)
            if resp.status_code != 200 or not resp.text.strip():
                continue
            root = ET.fromstring(resp.text)
            for sample_el in root.findall(".//SAMPLE"):
                ids = set()
                if sample_el.attrib.get("accession"):
                    ids.add(sample_el.attrib["accession"].upper())
                for tag_name in ("PRIMARY_ID", "SECONDARY_ID", "EXTERNAL_ID"):
                    for id_el in sample_el.findall(f".//IDENTIFIERS/{tag_name}"):
                        if id_el.text and id_el.text.strip():
                            ids.add(id_el.text.strip().upper())

                attrs: Dict[str, str] = {}
                title_el = sample_el.find("TITLE")
                if title_el is not None and title_el.text and title_el.text.strip():
                    attrs["_xml_title"] = title_el.text.strip()

                for attr_el in sample_el.findall(".//SAMPLE_ATTRIBUTE"):
                    t_el = attr_el.find("TAG")
                    v_el = attr_el.find("VALUE")
                    if t_el is not None and v_el is not None and t_el.text and v_el.text:
                        k = t_el.text.strip().lower()
                        v = v_el.text.strip()
                        if k and not k.startswith("ena-"):
                            attrs[k] = v

                for sid in ids:
                    attr_map[sid] = attrs
        except Exception as e:
            print(f"  [ENA BioSample XML batch warning: {str(e)[:100]}]")

    return attr_map


def fetch_sra_project(accession: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    acc = accession.strip().upper()
    resp = HTTP_SESSION.get(
        ENA_FILEREPORT_URL,
        params={
            "accession": acc,
            "result": "read_run",
            "fields": ",".join(SRA_REPORT_FIELDS),
            "format": "tsv",
            "limit": "0",
        },
        timeout=45,
    )
    resp.raise_for_status()
    if not resp.text.strip() or len(resp.text.strip().splitlines()) < 2:
        raise ValueError(f"No sequencing runs returned by ENA Portal API for '{acc}'.")

    runs_df = pd.read_csv(io.StringIO(resp.text), sep="\t", dtype=str)
    if runs_df.empty:
        raise ValueError(f"Empty run table returned by ENA Portal API for '{acc}'.")

    study_title = next((x for x in runs_df["study_title"].dropna().astype(str) if x.strip()), "")
    pri_study = next((x for x in runs_df["study_accession"].dropna().astype(str) if x.strip()), "").upper()
    sec_study = next((x for x in runs_df["secondary_study_accession"].dropna().astype(str) if x.strip()), "").upper()

    bioproject = ""
    for cand in (pri_study, sec_study, acc):
        if re.match(r"^PRJ[NED][A-Z]?\d+$", cand):
            bioproject = cand
            break

    study_info = {
        "dataset_id": acc,
        "source_type": "SRA/ENA",
        "bioproject_id": bioproject,
        "title": study_title,
        "summary": f"SRA/ENA Study {acc} ({pri_study or sec_study}). {study_title}".strip(),
        "pubmed_id": "",
        "supplementary_files": [],
        "access_notice": "",
        "gap_accession": "",
    }

    sample_key_col = "sample_accession" if runs_df["sample_accession"].notna().any() else "secondary_sample_accession"
    unique_samples = runs_df[sample_key_col].dropna().astype(str).unique().tolist()
    biosample_attrs = _fetch_ena_biosample_attributes(unique_samples)

    clin_rows = []
    link_rows = []
    all_notices: List[str] = []

    for sample_id, grp in runs_df.groupby(sample_key_col, sort=False):
        sid = str(sample_id).strip()
        sec_sid = next((x for x in grp["secondary_sample_accession"].dropna().astype(str) if x.strip()), "")
        attrs = biosample_attrs.get(sid.upper()) or biosample_attrs.get(sec_sid.upper()) or {}

        s_title = next((x for x in grp["sample_title"].dropna().astype(str) if x.strip()), "") or attrs.get("_xml_title", "")
        s_alias = next((x for x in grp["sample_alias"].dropna().astype(str) if x.strip()), "")
        strats = sorted(set(grp["library_strategy"].dropna().astype(str)))
        layouts = sorted(set(grp["library_layout"].dropna().astype(str)))
        insts = sorted(set(grp["instrument_model"].dropna().astype(str)))
        srx_list = sorted(set(grp["experiment_accession"].dropna().astype(str)))
        srr_list = sorted(set(grp["run_accession"].dropna().astype(str)))
        reads = pd.to_numeric(grp["read_count"], errors="coerce").dropna().sum()

        fq_urls, fq_notice = _format_ftp_urls(grp["fastq_ftp"])
        sub_urls, sub_notice = _format_ftp_urls(grp["submitted_ftp"])
        row_notice = "; ".join(dict.fromkeys(x for x in (fq_notice, sub_notice) if x))
        if row_notice:
            all_notices.append(row_notice)
        if not study_info["gap_accession"] and attrs.get("gap_accession"):
            m_phs = re.search(r"\b(phs\d+)\b", str(attrs["gap_accession"]), re.IGNORECASE)
            if m_phs:
                study_info["gap_accession"] = m_phs.group(1).lower()
        res_status = "AVAILABLE" if (fq_urls or sub_urls) else ("RESTRICTED" if row_notice else "UNRESOLVED")

        # Do NOT fabricate a GEO-style 'source_name_ch1' column; preserve real BioSample attributes directly
        row = {
            "dataset_id": acc,
            "sample_id": sid,
            "_geo_title": s_title or s_alias,
            "platform": "; ".join(insts) or "; ".join(strats),
            "source_file": f"{acc}_ena_biosample",
        }
        for k, v in attrs.items():
            if k == "_xml_title":
                continue
            if k not in row:
                row[k] = v
        clin_rows.append(row)

        link_rows.append({
            "dataset_id": acc,
            "sample_id": sid,
            "sample_title": s_title or s_alias,
            "platform": "; ".join(insts),
            "bioproject_id": bioproject,
            "srx_accession": "; ".join(srx_list),
            "biosample_accession": sid,
            "srr_runs": "; ".join(srr_list),
            "library_strategy": "; ".join(strats),
            "library_layout": "; ".join(layouts),
            "instrument_model": "; ".join(insts),
            "total_read_count": int(reads) if reads > 0 else pd.NA,
            "fastq_urls": fq_urls or pd.NA,
            "submitted_urls": sub_urls or pd.NA,
            "access_notice": row_notice or pd.NA,
            "resource_status": res_status,
            "supplementary_file_urls": pd.NA,
            "pubmed_id": "",
        })

    if all_notices:
        study_info["access_notice"] = "; ".join(dict.fromkeys(all_notices))

    return clean_df_missing(pd.DataFrame(clin_rows)), pd.DataFrame(link_rows), study_info
