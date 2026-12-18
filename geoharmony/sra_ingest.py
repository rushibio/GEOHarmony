import io
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

import pandas as pd
import requests

from .ingest import clean_df_missing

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


def _format_ftp_urls(series: pd.Series) -> str:
    urls = []
    for cell in series.dropna().astype(str):
        for part in cell.split(";"):
            part = part.strip()
            if part:
                urls.append(f"https://{part}" if not part.startswith("http") else part)
    return "; ".join(dict.fromkeys(urls))


def _fetch_ena_biosample_attributes(sample_accs: List[str], chunk_size: int = 25) -> Dict[str, Dict[str, str]]:
    """
    Fetches BioSample XML attributes directly from ENA Browser API in batches,
    indexing each sample under PRIMARY_ID, SECONDARY_ID, and EXTERNAL_ID (SAMN/SAMEA/SRS).
    """
    attr_map: Dict[str, Dict[str, str]] = {}
    unique_accs = sorted(set(a.strip() for a in sample_accs if a and str(a).strip()))

    for i in range(0, len(unique_accs), chunk_size):
        chunk = unique_accs[i : i + chunk_size]
        url = f"{ENA_SAMPLE_XML_URL}/{','.join(chunk)}?includeLinks=false"
        try:
            resp = requests.get(url, timeout=30)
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
    """
    Ingests any PRJNA/PRJEB/PRJDB/SRP/ERP/DRP/SRX/SRR accession directly from ENA:
      - Returns (raw_clinical_df, links_df, study_info) matching the exact GEO contract.
    """
    acc = accession.strip().upper()
    resp = requests.get(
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
    sec_study = next((x for x in runs_df["secondary_study_accession"].dropna().astype(str) if x.strip()), "")
    study_info = {
        "dataset_id": acc,
        "source_type": "SRA/ENA",
        "title": study_title,
        "summary": f"SRA/ENA Study {acc} ({sec_study}). {study_title}".strip(),
        "pubmed_id": "",
        "supplementary_files": [],
    }

    # Fetch rich BioSample attributes once per unique sample
    sample_key_col = "sample_accession" if runs_df["sample_accession"].notna().any() else "secondary_sample_accession"
    unique_samples = runs_df[sample_key_col].dropna().astype(str).unique().tolist()
    biosample_attrs = _fetch_ena_biosample_attributes(unique_samples)

    clin_rows = []
    link_rows = []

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

        row = {
            "dataset_id": acc,
            "sample_id": sid,
            "_geo_title": s_title or s_alias,
            "source_name_ch1": attrs.get("source_name", attrs.get("tissue", s_title)),
            "platform": "; ".join(insts) or "; ".join(strats),
            "source_file": f"{acc}_ena_biosample",
        }
        for k, v in attrs.items():
            if k in ("_xml_title", "source_name"):
                continue
            if k not in row:
                row[k] = v
        clin_rows.append(row)

        link_rows.append({
            "dataset_id": acc,
            "sample_id": sid,
            "sample_title": s_title or s_alias,
            "platform": "; ".join(insts),
            "srx_accession": "; ".join(srx_list),
            "biosample_accession": sid,
            "srr_runs": "; ".join(srr_list),
            "library_strategy": "; ".join(strats),
            "library_layout": "; ".join(layouts),
            "instrument_model": "; ".join(insts),
            "total_read_count": int(reads) if reads > 0 else pd.NA,
            "fastq_urls": _format_ftp_urls(grp["fastq_ftp"]) or pd.NA,
            "submitted_urls": _format_ftp_urls(grp["submitted_ftp"]) or pd.NA,
            "supplementary_file_urls": pd.NA,
            "pubmed_id": "",
        })

    return clean_df_missing(pd.DataFrame(clin_rows)), pd.DataFrame(link_rows), study_info
