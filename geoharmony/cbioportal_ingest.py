import re
from typing import Dict, List, Tuple

import pandas as pd

from .ingest import HTTP_SESSION, clean_df_missing

CBIOPORTAL_API = "https://www.cbioportal.org/api"
CBIOPORTAL_BRACKET_NA = re.compile(r"^\[(?:not available|not applicable|unknown|discrepancy|completed|not evaluated)\]$", re.IGNORECASE)


def _clean_cbio_val(val):
    if pd.isna(val):
        return pd.NA
    s = str(val).strip()
    if not s or CBIOPORTAL_BRACKET_NA.match(s):
        return pd.NA
    return s



def _resolve_cancer_type_name(cancer_type_id: str) -> str:
    if not cancer_type_id:
        return ""
    try:
        r = HTTP_SESSION.get(f"{CBIOPORTAL_API}/cancer-types/{cancer_type_id}", timeout=8)
        if r.status_code == 200:
            name = str(r.json().get("name") or "").strip()
            if name:
                return name
    except Exception:
        pass
    return cancer_type_id


def _pivot_clinical_records(records: List[Dict], id_field: str) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=[id_field])
    rows = []
    for rec in records:
        eid = rec.get(id_field)
        attr = rec.get("clinicalAttributeId")
        val = _clean_cbio_val(rec.get("value"))
        if eid and attr:
            rows.append((str(eid).strip(), str(attr).strip(), val))
    if not rows:
        return pd.DataFrame(columns=[id_field])

    df = pd.DataFrame(rows, columns=[id_field, "attr", "val"])
    piv = (
        df.groupby([id_field, "attr"], sort=False)["val"]
        .agg(lambda s: "; ".join(dict.fromkeys(str(x) for x in s.dropna())) if s.notna().any() else pd.NA)
        .unstack("attr")
        .reset_index()
    )
    piv.columns.name = None
    return piv


def fetch_cbioportal_study(study_id: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Retrieves study metadata, sample/patient map, SAMPLE + PATIENT clinical tables,
    and molecular profile inventory directly from the public cBioPortal REST API.
    """
    sid = re.sub(r"^(?:cbio|cbioportal):", "", study_id.strip(), flags=re.IGNORECASE).lower()

    # 1. Study metadata
    r_study = HTTP_SESSION.get(f"{CBIOPORTAL_API}/studies/{sid}", timeout=30)
    if r_study.status_code == 404:
        raise ValueError(f"cBioPortal study '{sid}' not found at {CBIOPORTAL_API}/studies/{sid}.")
    r_study.raise_for_status()
    smeta = r_study.json()

    raw_pmid = str(smeta.get("pmid") or "").strip()
    pmid_clean = "; ".join(p.strip() for p in re.split(r"[,;\s]+", raw_pmid) if p.strip().isdigit())

    # 2. Sample-to-Patient map (authoritative grain table)
    r_samp = HTTP_SESSION.get(
        f"{CBIOPORTAL_API}/studies/{sid}/samples",
        params={"projection": "SUMMARY", "pageSize": "10000000"},
        timeout=45,
    )
    r_samp.raise_for_status()
    samples = r_samp.json()
    if not samples:
        raise ValueError(f"No samples returned by cBioPortal API for study '{sid}'.")

    # 3. Molecular profiles (assays available for download)
    mol_profiles: List[Dict] = []
    try:
        r_mp = HTTP_SESSION.get(
            f"{CBIOPORTAL_API}/studies/{sid}/molecular-profiles",
            params={"projection": "SUMMARY"},
            timeout=30,
        )
        if r_mp.status_code == 200:
            mol_profiles = r_mp.json() or []
    except Exception:
        pass

    alt_types = sorted({str(m.get("molecularAlterationType", "")).strip() for m in mol_profiles if m.get("molecularAlterationType")})
    profile_ids = [str(m.get("molecularProfileId", "")).strip() for m in mol_profiles if m.get("molecularProfileId")]
    assay_summary = "; ".join(alt_types) if alt_types else "cBioPortal"


    # 3b. Authoritative clinical attribute definitions (displayName + description)
    col_definitions: Dict[str, Dict[str, str]] = {}
    try:
        r_ca = HTTP_SESSION.get(
            f"{CBIOPORTAL_API}/studies/{sid}/clinical-attributes",
            params={"projection": "SUMMARY"},
            timeout=20,
        )
        if r_ca.status_code == 200:
            for ca in (r_ca.json() or []):
                aid = str(ca.get("clinicalAttributeId") or "").strip()
                if aid:
                    col_definitions[aid] = {
                        "display_name": str(ca.get("displayName") or "").strip(),
                        "description": str(ca.get("description") or "").strip(),
                        "datatype": str(ca.get("datatype") or "").strip(),
                    }
    except Exception:
        pass

    # 4. SAMPLE-level and PATIENT-level clinical data (natively separated by grain!)
    r_sc = HTTP_SESSION.get(
        f"{CBIOPORTAL_API}/studies/{sid}/clinical-data",
        params={"clinicalDataType": "SAMPLE", "projection": "SUMMARY", "pageSize": "10000000"},
        timeout=60,
    )
    r_sc.raise_for_status()
    sample_clin_df = _pivot_clinical_records(r_sc.json() or [], "sampleId")

    r_pc = HTTP_SESSION.get(
        f"{CBIOPORTAL_API}/studies/{sid}/clinical-data",
        params={"clinicalDataType": "PATIENT", "projection": "SUMMARY", "pageSize": "10000000"},
        timeout=60,
    )
    r_pc.raise_for_status()
    patient_clin_df = _pivot_clinical_records(r_pc.json() or [], "patientId")

    # 5. Build grain-safe sample table and join SAMPLE (1:1) + PATIENT (many:1) clinical data
    base = pd.DataFrame([
        {
            "dataset_id": sid,
            "sample_id": str(s.get("sampleId", "")).strip(),
            "patient_id": str(s.get("patientId", "")).strip(),
            "_geo_title": str(s.get("sampleId", "")).strip(),
            "platform": assay_summary,
            "source_file": f"{sid}_cbioportal_api",
        }
        for s in samples
        if s.get("sampleId")
    ]).drop_duplicates(subset=["sample_id"], keep="first")

    initial_n = len(base)

    # Drop any clinical attribute literally named sample_id/patient_id to protect authoritative keys
    protected_lower = {"dataset_id", "sample_id", "patient_id", "platform", "source_file"}
    if not sample_clin_df.empty and sample_clin_df.shape[1] > 1:
        drop_s = [c for c in sample_clin_df.columns if c != "sampleId" and c.lower() in protected_lower]
        sample_clin_df = sample_clin_df.drop(columns=drop_s)
        base = base.merge(
            sample_clin_df, left_on="sample_id", right_on="sampleId", how="left", validate="one_to_one"
        ).drop(columns=["sampleId"])

    if not patient_clin_df.empty and patient_clin_df.shape[1] > 1:
        drop_p = [c for c in patient_clin_df.columns if c != "patientId" and c.lower() in protected_lower]
        patient_clin_df = patient_clin_df.drop(columns=drop_p)
        rename_p = {
            c: f"{c}__patient"
            for c in patient_clin_df.columns
            if c != "patientId" and c in base.columns
        }
        patient_clin_df = patient_clin_df.rename(columns=rename_p)
        base = base.merge(
            patient_clin_df, left_on="patient_id", right_on="patientId", how="left", validate="many_to_one"
        ).drop(columns=["patientId"])

    assert len(base) == initial_n, f"cBioPortal row count invariant broken for {sid}: {len(base)} != {initial_n}"

    study_url = f"https://www.cbioportal.org/study/summary?id={sid}"
    tarball_url = f"https://cbioportal-datahub.s3.amazonaws.com/{sid}.tar.gz"

    links_df = pd.DataFrame({
        "dataset_id": base["dataset_id"],
        "sample_id": base["sample_id"],
        "sample_title": base["sample_id"],
        "platform": assay_summary,
        "bioproject_id": "",
        "study_url": study_url,
        "datahub_tarball_url": tarball_url,
        "available_molecular_profiles": "; ".join(profile_ids),
        "library_strategy": assay_summary,
        "fastq_urls": pd.NA,
        "submitted_urls": tarball_url,
        "supplementary_file_urls": study_url,
        "resource_status": "AVAILABLE",
        "pubmed_id": pmid_clean,
    })

    study_info = {
        "dataset_id": sid,
        "source_type": "cBioPortal",
        "bioproject_id": "",
        "title": str(smeta.get("name") or sid),
        "summary": str(smeta.get("description") or smeta.get("citation") or "")[:1200],
        "study_disease": _resolve_cancer_type_name(str(smeta.get("cancerTypeId") or "").strip()),
        "pubmed_id": pmid_clean,
        "supplementary_files": [tarball_url],
        "cbioportal_study_url": study_url,
        "column_definitions": col_definitions,
    }

    return clean_df_missing(base), links_df, study_info
