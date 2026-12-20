import requests
import re
from typing import Dict, Tuple

from .ingest import HTTP_SESSION

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ELINK_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
OPENALEX_PMID_URL = "https://api.openalex.org/works/pmid:{pmid}"
EUROPE_PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
HEADERS = {"User-Agent": "GEOHarmony/1.3 (bioinformatics metadata tool)"}


def _resolve_pmid_from_bioproject(acc: str) -> str:
    if not acc or not re.match(r"^PRJ[NED][A-Z]?\d+$", acc, re.IGNORECASE):
        return ""
    try:
        r1 = HTTP_SESSION.get(
            ESEARCH_URL,
            params={"db": "bioproject", "term": f"{acc}[Project Accession]", "retmode": "json"},
            headers=HEADERS,
            timeout=12,
        )
        ids = r1.json().get("esearchresult", {}).get("idlist", [])
        if not ids:
            return ""
        r2 = HTTP_SESSION.get(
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


def _resolve_biblio_from_europepmc(study_info: Dict) -> Tuple[str, str, str]:
    """
    Bibliographic-API-only fallback (no full-text paper parsing):
    Queries Europe PMC for exact repository accession mentions (phs*, PRJNA*, SRP*, GSE*)
    and picks the earliest published peer-reviewed record.
    Returns (pmid, pub_year, doi).
    """
    accs = []
    for k in ("gap_accession", "bioproject_id", "dataset_id"):
        v = str(study_info.get(k, "") or "").strip()
        if v and v not in accs:
            accs.append(v)
    if not accs:
        return "", "", ""

    query = " OR ".join(f'"{a}"' for a in accs)
    try:
        resp = requests.get(
            EUROPE_PMC_URL,
            params={"query": query, "format": "json", "resultType": "lite", "pageSize": "10"},
            headers=HEADERS,
            timeout=(4, 6),
        )
        if resp.status_code != 200:
            return "", "", ""
        results = resp.json().get("resultList", {}).get("result", [])
        if not results:
            return "", "", ""
        # Prefer records with a PMID and pick the earliest publication year (original paper)
        def _sort_key(r):
            has_pmid = 0 if str(r.get("pmid", "")).isdigit() else 1
            yr = int(r["pubYear"]) if str(r.get("pubYear", "")).isdigit() else 9999
            pmid_n = int(r["pmid"]) if str(r.get("pmid", "")).isdigit() else 999999999
            return (has_pmid, yr, pmid_n)

        best = sorted(results, key=_sort_key)[0]
        pmid = str(best.get("pmid") or "")
        year = str(best.get("pubYear") or "")
        doi = str(best.get("doi") or "")
        if doi and not doi.startswith("http"):
            doi = f"https://doi.org/{doi}"
        return pmid, year, doi
    except Exception:
        return "", "", ""


def enrich_study_with_openalex(study_info: Dict) -> Dict:
    info = dict(study_info)
    raw_pmid = str(info.get("pubmed_id", "") or "").strip()
    pmid = raw_pmid.split(";")[0].strip() if raw_pmid else ""

    info.setdefault("pub_year", "")
    info.setdefault("doi", "")
    info.setdefault("country", "")
    info.setdefault("institution", "")
    info.setdefault("open_access_url", "")

    if not pmid:
        bp = str(info.get("bioproject_id", "") or info.get("dataset_id", "")).strip().upper()
        pmid = _resolve_pmid_from_bioproject(bp)
        if pmid:
            info["pubmed_id"] = pmid

    if not pmid:
        epmc_pmid, epmc_year, epmc_doi = _resolve_biblio_from_europepmc(info)
        if epmc_pmid:
            pmid = epmc_pmid
            info["pubmed_id"] = pmid
        if epmc_year and not info["pub_year"]:
            info["pub_year"] = epmc_year
        if epmc_doi and not info["doi"]:
            info["doi"] = epmc_doi

    if not pmid or not pmid.isdigit():
        return info

    try:
        resp = HTTP_SESSION.get(OPENALEX_PMID_URL.format(pmid=pmid), headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            return info
        data = resp.json()
        info["pub_year"] = str(data.get("publication_year") or info["pub_year"] or "")
        info["doi"] = str(data.get("doi") or info["doi"] or "")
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
        if countries:
            info["country"] = "; ".join(countries[:3])
        if insts:
            info["institution"] = "; ".join(insts[:2])
    except Exception:
        pass

    return info
