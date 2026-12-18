import re
from typing import Dict

import requests

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ELINK_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
OPENALEX_PMID_URL = "https://api.openalex.org/works/pmid:{pmid}"
HEADERS = {"User-Agent": "GEOHarmony/1.1 (bioinformatics metadata tool)"}


def _resolve_pmid_from_bioproject(acc: str) -> str:
    """Lightweight replacement for PySRAdb: PRJNA/PRJEB -> NCBI BioProject UID -> PubMed ID."""
    if not re.match(r"^PRJ[NED][A-Z]?\d+$", acc, re.IGNORECASE):
        return ""
    try:
        r1 = requests.get(
            ESEARCH_URL,
            params={"db": "bioproject", "term": f"{acc}[Project Accession]", "retmode": "json"},
            headers=HEADERS,
            timeout=12,
        )
        ids = r1.json().get("esearchresult", {}).get("idlist", [])
        if not ids:
            return ""
        r2 = requests.get(
            ELINK_URL,
            params={"dbfrom": "bioproject", "db": "pubmed", "id": ids[0], "retmode": "json"},
            headers=HEADERS,
            timeout=12,
        )
        for ls in r2.json().get("linksets", []):
            for ldb in ls.get("linksetdbs", []):
                links = ldb.get("links", [])
                if links:
                    numeric = [int(x) for x in links if str(x).isdigit()]
                    return str(min(numeric)) if numeric else str(links[0])
    except Exception:
        pass
    return ""


def enrich_study_with_openalex(study_info: Dict) -> Dict:
    """
    Fetches publication year, DOI, open-access URL, and country/institution
    (using OpenAlex's built-in ROR resolution) from a single free API call.
    """
    info = dict(study_info)
    raw_pmid = str(info.get("pubmed_id", "") or "").strip()
    pmid = raw_pmid.split(";")[0].strip() if raw_pmid else ""

    if not pmid and info.get("source_type") == "SRA/ENA":
        pmid = _resolve_pmid_from_bioproject(info.get("dataset_id", ""))
        if pmid:
            info["pubmed_id"] = pmid

    info.setdefault("pub_year", "")
    info.setdefault("doi", "")
    info.setdefault("country", "")
    info.setdefault("institution", "")
    info.setdefault("open_access_url", "")

    if not pmid or not pmid.isdigit():
        return info

    try:
        resp = requests.get(OPENALEX_PMID_URL.format(pmid=pmid), headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            return info
        data = resp.json()
        info["pub_year"] = str(data.get("publication_year") or "")
        info["doi"] = str(data.get("doi") or "")
        oa = data.get("open_access") or {}
        info["open_access_url"] = str(oa.get("oa_url") or "")

        countries, insts = [], []
        for auth in data.get("authorships", []):
            for c in auth.get("countries", []) or []:
                if c and c not in countries:
                    countries.append(c)
            for inst in auth.get("institutions", []) or []:
                name = inst.get("display_name")
                if name and name not in insts:
                    insts.append(name)
        info["country"] = "; ".join(countries[:3])
        info["institution"] = "; ".join(insts[:2])
    except Exception:
        pass

    return info
