import hashlib
import json
import os
import re
import time
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import pandas as pd
from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from .config import (
    CORE_SCHEMA,
    GEMINI_MODEL,
    HEADER_RULES,
    MSI_MAP,
    MULTI_VALUE_TARGETS,
    NEVER_CACHE_HEADERS,
    PROFILES,
    SEX_MAP,
    TECHNICAL_BOILERPLATE_COLS,
    get_cache_dir,
)
from .custom_vars import CustomVarSpec, match_custom_var_tier1
from .ingest import clean_missing
from .registry import (
    get_ontology_info,
    get_prompt_definitions,
    is_anti_pattern,
    is_dtype_compatible,
    match_registry_synonym,
)

_DISCOVERED_MODELS: List[str] = []
_DEGRADED_MODELS: List[str] = []

PROTECTED_ID_COLS = {
    "dataset_id", "sample_id", "raw_sample_title", "patient_id",
    "inferred_patient_id", "platform", "source_file",
}
ID_NAME_RE = re.compile(
    r"(^|_)(id|ids|accession|barcode|title|filename|file|url|link|gsm|gse|srr|srx|samn|biosample|run|sample|patient|subject|donor|case)($|_)",
    re.IGNORECASE,
)
KEEP_RAW_EXACT_NORMS = {
    "mutation_count", "tbl_score", "cancer_type_detailed", "oncotree_code",
    "cancer_type_acronym", "tumor_type", "sample_class", "sample_display_name",
    "msi_comment", "msi_score_mantis", "msi_sensor_score", "msisensor_score",
    "drfs_months", "drfs_status",
}
UNRESOLVED_SUBLOCATION_NORMS = {
    "circumferential_location", "anterior_tumor_location", "distal_rectum_tumor",
    "tumor_laterality", "laterality", "quadrant", "clock_position",
}
VALID_MSI_CATEGORICAL_VALUES = {
    "mss", "msi", "msi-h", "msi-l", "msi-high", "msi-low", "msi_h", "msi_l",
    "stable", "instable", "unstable", "indeterminate", "do not report",
    "pmmr", "dmmr", "microsatellite stable", "microsatellite instable",
    "microsatellite instability-high", "microsatellite instability-low",
}


class ColumnMappingItem(BaseModel):
    raw_column: str
    target: str = Field(description="Exact allowed target name, or KEEP_EXTRA")
    status: Literal["equivalent", "possible_match", "distinct", "unresolved"]
    candidate_for: Optional[str] = Field(
        default=None,
        description="Requested variable name when status is possible_match or unresolved; null otherwise",
    )
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class Tier2LLMResponse(BaseModel):
    mappings: List[ColumnMappingItem] = Field(default_factory=list)
    study_disease: Optional[str] = None
    patient_id_regex: Optional[str] = None


def _sssom_provenance(
    raw_col: str, target: str, method: str, status_lbl: str
) -> Tuple[str, str, str, str]:
    """
    Returns (ontology_id, ontology_label, predicate_id, mapping_justification)
    strictly enforcing SSSOM semantics:
      - Never emit a predicate_id when ontology_id is empty.
      - Never emit skos:exactMatch when the ontology term describes only a related clinical
        endpoint (e.g., Overall Survival NCIT:C125201 for os_months duration).
      - Downgrade specialized headers (e.g., age.at.diagnosis -> NCIT:C25150 Age) to skos:narrowMatch.
      - Downgrade non-exact lexical/LLM/collision matches below skos:exactMatch.
    """
    m_low = str(method or "").lower()
    if m_low in ("exact", "custom_exact", "registry_synonym", "custom_synonym", "rule", "rule_cbio_tmb", "rule_site_guard", "verified_source_definition"):
        just = "semapv:LexicalMatching"
    elif "fuzzy" in m_low:
        just = "semapv:LexicalSimilarityThresholdMatching"
    elif "cache" in m_low:
        just = "semapv:MappingChaining"
    elif "llm" in m_low:
        just = "semapv:SemanticSimilarityThresholdMatching"
    elif "rule_" in m_low or "collision" in m_low:
        just = "semapv:CompositeMatching"
    else:
        just = ""

    if status_lbl not in ("Recognised", "Possible match") or "collision_preserved" in m_low:
        return "", "", "", just

    ont_id, ont_label, base_rel = get_ontology_info(target)
    if not ont_id:
        return "", "", "", just

    if status_lbl == "Possible match":
        return ont_id, ont_label, "skos:relatedMatch", just

    norm_raw = _clean_col_name(raw_col)

    # Special case: exact 'vital_status' truly equals NCIT:C25717 (Vital Status)
    if target == "os_status" and norm_raw == "vital_status":
        return ont_id, ont_label, "skos:exactMatch", just

    # Specialized age columns (e.g., age_at_diagnosis) are narrower than general NCIT:C25150 (Age)
    if target == "age" and norm_raw != "age" and any(
        tok in norm_raw for tok in ("diagnosis", "index", "collection", "surgery", "enrollment", "onset")
    ):
        return ont_id, ont_label, "skos:narrowMatch", just

    # If the ontology term is only a related endpoint (e.g. os_months -> Overall Survival) or closeMatch, keep that bound
    if base_rel != "skos:exactMatch":
        return ont_id, ont_label, base_rel, just

    # Even when base_rel == skos:exactMatch, require exact lexical match (downgrade synonyms/fuzzy/LLM to skos:closeMatch)
    if m_low == "exact":
        return ont_id, ont_label, "skos:exactMatch", just
    return ont_id, ont_label, "skos:closeMatch", just


def _cache_path() -> str:
    return os.path.join(get_cache_dir(), "mapping_cache.json")


def get_api_key() -> Optional[str]:
    for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(key_name)
        if val and val.strip():
            return val.strip()
    try:
        from google.colab import userdata
        for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            try:
                val = userdata.get(key_name)
                if val and val.strip():
                    os.environ[key_name] = val.strip()
                    return val.strip()
            except Exception:
                pass
    except Exception:
        pass
    return None


def resolve_gemini_models(client) -> List[str]:
    global _DISCOVERED_MODELS
    override = os.getenv("GEMINI_MODEL", "").strip() or GEMINI_MODEL.strip()

    if not _DISCOVERED_MODELS:
        bad_tokens = (
            "embed", "imagen", "veo", "tts", "audio", "live", "image",
            "robotics", "computer", "learnlm", "aqa", "bison", "gecko",
        )
        candidates = []
        try:
            for m in client.models.list():
                name = (getattr(m, "name", "") or "").replace("models/", "")
                low = name.lower()
                actions = (
                    getattr(m, "supported_actions", None)
                    or getattr(m, "supported_generation_methods", None)
                    or []
                )
                if actions and "generateContent" not in actions:
                    continue
                if "gemini" not in low or "flash" not in low:
                    continue
                if any(bt in low for bt in bad_tokens):
                    continue
                ver_m = re.search(r"gemini-(\d+)(?:\.(\d+))?", low)
                major = int(ver_m.group(1)) if ver_m else 0
                minor = int(ver_m.group(2)) if (ver_m and ver_m.group(2)) else 0
                is_lite = 1 if "lite" in low else 0
                is_stable = 0 if ("preview" in low or "exp" in low) else 1
                candidates.append(((is_lite, major, minor, is_stable), name))
        except Exception as e:
            print(f"  [Model discovery fallback: {e}]")

        candidates.sort(reverse=True)
        _DISCOVERED_MODELS = [name for _, name in candidates] or ["gemini-3.5-flash-lite"]

    if override:
        return [override] + [m for m in _DISCOVERED_MODELS if m != override]
    return list(_DISCOVERED_MODELS)


def _call_gemini_json(
    prompt: str, response_schema=None
) -> Tuple[Optional[Dict], str, Optional[str]]:
    api_key = get_api_key()
    if not api_key:
        return None, "", "No API key"

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    all_models = resolve_gemini_models(client)
    ordered = [m for m in all_models if m not in _DEGRADED_MODELS] + [m for m in all_models if m in _DEGRADED_MODELS]
    models_to_try = ordered[:3]
    last_err = None

    for model_name in models_to_try:
        use_schema = response_schema is not None
        for attempt in range(2):
            try:
                cfg_kwargs = {"response_mime_type": "application/json", "temperature": 0.0}
                if use_schema:
                    cfg_kwargs["response_schema"] = response_schema
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                raw_obj = json.loads(resp.text)
                if response_schema is not None:
                    validated = response_schema.model_validate(raw_obj)
                    return validated.model_dump(), model_name, None
                return raw_obj, model_name, None
            except Exception as e:
                last_err = f"{model_name}: {str(e)[:180]}"
                err_low = str(e).lower()
                if use_schema and ("schema" in err_low or "400" in err_low or "invalid_argument" in err_low):
                    use_schema = False
                    continue
                if any(tok in err_low for tok in ("503", "429", "unavailable", "resource_exhausted", "overloaded", "timeout")):
                    if attempt == 0:
                        print(f"  [Tier 2 {model_name} busy; quick retry in 1s...]")
                        time.sleep(1)
                        continue
                    if model_name not in _DEGRADED_MODELS:
                        _DEGRADED_MODELS.append(model_name)
                        print(f"  [Tier 2 {model_name} congested; switching to next healthy model for rest of run]")
                    break
                break
    return None, "", last_err


def llm_triage_files(candidates_meta: List[Dict], study_title: str) -> Dict[str, str]:
    if not get_api_key() or not candidates_meta:
        return {c["file"]: "KEEP" for c in candidates_meta}

    summary_items = [
        {"file": c["file"], "size_mb": c["size_mb"], "preview": c["preview"][:400]}
        for c in candidates_meta
    ]
    prompt = f"""You are triaging NCBI GEO supplementary files for clinical/sample metadata extraction.
Study title: {study_title}

For each file below, return "KEEP" if it could contain clinical variables, sample metadata, patient characteristics, or cell annotations with patient/sample labels.
Return "SKIP" ONLY if it is clearly a raw gene/probe expression matrix, count matrix, differential expression gene list, or binary assay file with no clinical metadata.

Files:
{json.dumps(summary_items, indent=2)}

Return ONLY valid JSON mapping each exact filename to "KEEP" or "SKIP".
"""
    data, _, err = _call_gemini_json(prompt)
    if err or not isinstance(data, dict):
        return {c["file"]: "KEEP" for c in candidates_meta}
    return {c["file"]: ("SKIP" if str(data.get(c["file"], "KEEP")).upper() == "SKIP" else "KEEP") for c in candidates_meta}


def _load_cache() -> Dict:
    p = _cache_path()
    if os.path.exists(p):
        try:
            data = json.loads(open(p, "r", encoding="utf-8").read())
            data.setdefault("headers", {})
            data.setdefault("custom_headers", {})
            return data
        except Exception:
            pass
    return {"headers": {}, "custom_headers": {}}


def _save_cache(cache: Dict) -> None:
    p = _cache_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)
    os.replace(tmp, p)


def _clean_col_name(col: str) -> str:
    s = re.sub(r"__supp$", "", str(col).strip().lower())
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def _spec_hash(sp: CustomVarSpec) -> str:
    raw = f"{sp.name}|{sp.description.lower()}|{','.join(sorted(sp.synonyms))}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def _infer_dtype_bucket(series: pd.Series) -> str:
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return "empty"
    uniq_low = {v.lower() for v in non_null.unique()}
    bool_tokens = {
        "0", "1", "0.0", "1.0", "yes", "no", "true", "false",
        "y", "n", "pos", "neg", "positive", "negative",
    }
    if uniq_low.issubset(bool_tokens):
        return "boolean"
    if pd.to_numeric(non_null, errors="coerce").notna().mean() > 0.80:
        return "numeric"
    return "categorical"


def _get_source_definition_text(col: str, col_defs: Dict[str, Dict[str, str]]) -> str:
    if not col_defs:
        return ""
    entry = col_defs.get(col) or col_defs.get(col.upper()) or col_defs.get(col.lower())
    if not entry:
        return ""
    parts = [p for p in (entry.get("display_name", ""), entry.get("description", "")) if p]
    return " — ".join(dict.fromkeys(parts))


def _profile_column_for_llm(series: pd.Series, source_def: str = "") -> Dict:
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    examples = [v[:60] for v in non_null.unique()[:5].tolist()]
    prof = {
        "dtype": _infer_dtype_bucket(series),
        "n_unique": int(non_null.nunique()),
        "pct_filled": round(float(len(non_null) / max(1, len(series))), 2),
        "examples": examples,
    }
    if source_def:
        prof["source_definition"] = source_def[:220]
    return prof


def _is_numeric_series(series: pd.Series) -> bool:
    return _infer_dtype_bucket(series) == "numeric"


def _verify_msi_type_against_definition(
    col: str, series: pd.Series, source_def: str
) -> Tuple[bool, str]:
    """
    Verifies whether an 'MSI_TYPE' column is semantically equivalent to categorical msi_status
    by checking BOTH its authoritative source definition AND its observed categorical values.
    """
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty or _infer_dtype_bucket(series) != "categorical":
        return False, "MSI_TYPE has no categorical values to verify."

    uniq_low = {v.lower() for v in non_null.unique()}
    vals_ok = bool(uniq_low) and uniq_low.issubset(VALID_MSI_CATEGORICAL_VALUES)
    def_ok = bool(source_def) and bool(
        re.search(r"\b(msi|microsatellite|msisensor|mismatch[\s\-]?repair|mmr)\b", source_def, re.IGNORECASE)
    )
    if def_ok and vals_ok:
        return True, f"Verified against source definition ({source_def[:140]})"
    if not def_ok:
        return False, f"Source definition missing or unverified for '{col}'; cannot assume equivalence to msi_status."
    return False, f"Observed values {sorted(uniq_low)[:4]} do not match standard categorical MSI states."


def _reject_semantic_mismatch(norm: str, target: str, series: pd.Series) -> Optional[str]:
    if norm in KEEP_RAW_EXACT_NORMS:
        return f"Preserved '{norm}' as distinct raw attribute instead of colliding with '{target}'"
    if is_anti_pattern(norm, target):
        return f"Preserved '{norm}' separately (blocked by registry anti-pattern for '{target}')"
    if target == "tmb_value" and ("mutation_count" in norm or norm.endswith("_count")):
        return "Raw mutation count kept separate from normalized TMB (mut/Mb)"
    if target == "msi_status":
        if any(tok in norm for tok in ("score", "mantis", "sensor", "comment")) or _is_numeric_series(series):
            return "Continuous MSI score or free-text comment kept separate from categorical msi_status"
    return None


def _tier1_map_header(
    raw_col: str, dtype_bucket: str, cache: Dict, schema: List[str]
) -> Tuple[str, str, float, str]:
    norm = _clean_col_name(raw_col)
    if norm in schema and not is_anti_pattern(norm, norm) and is_dtype_compatible(norm, dtype_bucket):
        return norm, "exact", 1.0, "Exact schema header match"

    reg_t, reg_m, reg_c, reg_r = match_registry_synonym(norm, dtype_bucket, schema)
    if reg_t:
        return reg_t, reg_m, reg_c, reg_r

    typed_key = f"{norm}::{dtype_bucket}"
    if norm not in NEVER_CACHE_HEADERS and typed_key in cache.get("headers", {}):
        cached_t = cache["headers"][typed_key]
        if cached_t in schema and not is_anti_pattern(norm, cached_t) and is_dtype_compatible(cached_t, dtype_bucket):
            return cached_t, "cache", 0.95, f"Cached mapping '{typed_key}' -> '{cached_t}'"

    for pattern, target in HEADER_RULES:
        if target in schema and re.match(pattern, norm):
            if is_anti_pattern(norm, target) or not is_dtype_compatible(target, dtype_bucket):
                continue
            return target, "rule", 0.98, f"Matched deterministic rule for '{target}'"

    if len(norm) >= 5 and norm not in NEVER_CACHE_HEADERS:
        best_t, best_s = None, 0
        for target in schema:
            if target in ("dataset_id", "sample_id", "source_file", "platform"):
                continue
            if is_anti_pattern(norm, target) or not is_dtype_compatible(target, dtype_bucket):
                continue
            sc = fuzz.ratio(norm, target)
            if sc > best_s:
                best_t, best_s = target, sc
        if best_s >= 88:
            return best_t, "fuzzy", round(best_s / 100.0, 2), f"Fuzzy header match ({best_s}%)"

    return "", "unmapped", 0.0, ""


def _tier2_llm_map_headers(
    unknown_profiles: Dict[str, Dict],
    study_info: Dict,
    schema: List[str],
    sample_titles_for_patient_id: List[str],
    custom_var_specs: Sequence[CustomVarSpec] = (),
    exclude_targets: Sequence[str] = (),
) -> Tuple[Dict[str, Dict], Optional[str], Optional[str], str, Optional[str]]:
    if not get_api_key() or (not unknown_profiles and not sample_titles_for_patient_id):
        return {}, None, None, "", None

    excluded_set = set(exclude_targets or ())
    allowed_core = [
        c for c in schema
        if c not in ("dataset_id", "sample_id", "platform", "source_file") and c not in excluded_set
    ]
    custom_block = {
        sp.name: (sp.description or f"Researcher-requested variable '{sp.name}'")
        for sp in custom_var_specs
        if sp.name not in allowed_core and sp.name not in excluded_set
    }
    allowed_targets = allowed_core + list(custom_block.keys())
    defs_map = get_prompt_definitions(allowed_core)

    custom_instr = ""
    if custom_block:
        custom_instr = f"""
Researcher-defined variables of interest (check carefully whether any column is an equivalent match OR a possible_match):
{json.dumps(custom_block, indent=2)}
"""

    prompt = f"""You are a clinical bioinformatics metadata harmonizer.
Study title: {study_info.get("title", "")}
Study summary: {study_info.get("summary", "")[:500]}

Allowed target schema columns (with canonical definitions & expected dtypes):
{json.dumps({t: defs_map.get(t, custom_block.get(t, t)) for t in allowed_targets}, indent=2)}
{custom_instr}
Tasks:
1. Evaluate each incoming column profile (with dtype, n_unique, pct_filled, examples, and source_definition when available) and emit ONE entry in "mappings":
   - status="equivalent": clearly represents one of the allowed target columns (check header name, source_definition, AND dtype/values). Set target to that exact allowed name.
   - status="possible_match": potentially relates to a target/requested variable, but evidence is incomplete or definitions differ. Set target="KEEP_EXTRA" and candidate_for="<target_name>".
   - status="unresolved": ambiguous/cryptic column or sub-attribute whose equivalence cannot be verified (if it might relate to a requested variable, set candidate_for="<var_name>"; otherwise null). Set target="KEEP_EXTRA".
   - status="distinct": clearly represents a different variable not in allowed targets. Set target="KEEP_EXTRA" and candidate_for=null.

Strict scientific rules:
- Never invent meaning or infer equivalence merely from similar names (e.g., continuous numeric MSI scores are NOT categorical msi_status; raw mutation_count is NOT normalized tmb_value).
- NEVER merge distinct survival endpoints: map OS -> os_*, DSS/CSS -> dss_*, PFS -> pfs_*, DFS -> dfs_*, and RFS/Relapse-Free -> rfs_*. Keep DRFS (distant recurrence-free survival) and MFS (metastasis-free) separate — NEVER mark DRFS as equivalent to DFS.
- Map ONLY anatomical organs/tissues of origin to "tissue". NEVER map intra-organ orientation or position descriptors (e.g., circumferential_location, anterior/posterior, laterality, quadrant) to "tissue"; mark them "unresolved".
- Never map sub-detail columns (*.dna, *.protein, *.exon, *.count, *.units) onto a status/mutation variable.
- Never map individual T, N, or M sub-components (tnm.t, tnm.n, tnm.m, pT, pN, pM) to "stage".
- Never map batch, center, hospital, cohort, dataset, or plate columns to "patient_id".

2. Extract "study_disease": standardized primary disease/condition studied from title/summary, or null if unclear.
3. Inspect "sample_titles_for_patient_id". If they encode a recurring patient/donor ID, return a Python regex with ONE capturing group in "patient_id_regex" capturing ONLY the patient stem (excluding trailing sample indices like -1, -2, _T, _N). Otherwise null.

Incoming column profiles:
{json.dumps(unknown_profiles, indent=2)}

sample_titles_for_patient_id:
{json.dumps(sample_titles_for_patient_id, indent=2)}
"""
    data, model_name, err = _call_gemini_json(prompt, response_schema=Tier2LLMResponse)
    if err or not isinstance(data, dict):
        print(f"  [Tier 2 LLM failed across all models: {err}]")
        return {}, None, None, "", err

    col_map: Dict[str, Dict] = {}
    for item in data.get("mappings", []):
        rc = item.get("raw_column")
        if rc in unknown_profiles:
            col_map[rc] = item

    return (
        col_map,
        data.get("study_disease"),
        data.get("patient_id_regex"),
        model_name,
        None,
    )


def _extract_patient_id_by_regex(titles: pd.Series, regex_str: str) -> Optional[pd.Series]:
    if not regex_str or not isinstance(regex_str, str):
        return None
    try:
        pat = re.compile(regex_str)
    except re.error:
        return None
    if pat.groups < 1:
        return None

    def _get(val):
        if pd.isna(val):
            return pd.NA
        m = pat.search(str(val))
        return m.group(1).strip() if m and m.group(1) else pd.NA

    extracted = titles.map(_get)
    non_null_titles = titles.dropna()
    if non_null_titles.empty or (extracted.notna().sum() / len(non_null_titles)) < 0.70:
        return None
    if extracted.dropna().astype(str).str.match(r"^(?:GSM|SAM[NED]|SRR|ERR|DRR)\d+$", case=False).mean() > 0.5:
        return None

    if extracted.dropna().nunique() == extracted.notna().sum():
        stripped = extracted.map(
            lambda x: re.sub(r"(?<=\d)[-_]\d+$", "", str(x)) if pd.notna(x) else pd.NA
        )
        n_stripped = stripped.dropna().nunique()
        if 1 < n_stripped < extracted.dropna().nunique():
            return stripped

    return extracted


def _infer_sample_type_from_text(series: pd.Series) -> pd.Series:
    def _classify(val):
        if pd.isna(val):
            return pd.NA
        s = str(val).strip().lower()
        if re.search(r"\b(normal|non[\s\-]?tumor\w*|healthy|adjacent normal|mucosa|control)\b", s):
            return "normal_control"
        if re.search(r"\b(metasta\w*|liver met|lymph node met)\b", s):
            return "metastasis"
        if re.search(r"\b(recurrent|relapse)\b", s):
            return "recurrent_tumor"
        if re.search(r"\b(cell[\s\-]?line|organoid|xenograft|pdx)\b", s):
            return "model_system"
        if re.search(r"\b(plasma|serum|blood|pbmc|ctdna|liquid biopsy)\b", s):
            return "liquid_biopsy"
        if re.search(r"\b(primary|tumor|tumour|carcinoma|adenocarcinoma|cancer)\b", s):
            return "primary_tumor"
        return pd.NA

    return series.map(_classify)


def _normalize_numeric_age(series: pd.Series, dataset_id: str, review_items: List[Dict]) -> pd.Series:
    def _parse(v):
        if pd.isna(v):
            return pd.NA
        m = re.search(r"(\d+(?:\.\d+)?)", str(v))
        return float(m.group(1)) if m else pd.NA

    nums = pd.to_numeric(series.map(_parse), errors="coerce")
    bad = nums.dropna()
    bad = bad[(bad < 0) | (bad > 120)]
    if not bad.empty:
        review_items.append({
            "dataset_id": dataset_id,
            "source_file": "harmonized",
            "issue_type": "age_out_of_range",
            "raw_column": "age",
            "details": f"{len(bad)} values outside 0-120 (examples: {bad.head(3).tolist()})",
        })
    return nums


def _normalize_stage(series: pd.Series, raw_col: str) -> pd.Series:
    dukes_map = {"a": "I", "b": "II", "c": "III", "d": "IV"}
    num_to_roman = {"0": "0", "1": "I", "2": "II", "3": "III", "4": "IV"}
    non_null = series.dropna().astype(str).str.strip().str.lower()
    is_dukes = ("dukes" in raw_col.lower()) or (
        not non_null.empty and set(non_null.unique()).issubset({"a", "b", "c", "d"})
    )

    def _conv(v):
        if pd.isna(v):
            return pd.NA
        s = str(v).strip()
        s = re.sub(r"^(?:ajcc|tnm|dukes|pathologic|clinical|stage)[\s_\-:']*", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"^(?:p|c)(?=(?:stage|[\s_\-:]*(?:[0-4]|iv|iii|ii|i)[a-c]?$))", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"^(?:stage)[\s_\-:]*", "", s, flags=re.IGNORECASE).strip()
        low = s.lower()
        if is_dukes and low in dukes_map:
            return dukes_map[low]
        m = re.match(r"^([0-4])([a-c])?$", low)
        if m:
            return num_to_roman[m.group(1)] + (m.group(2).upper() if m.group(2) else "")
        m_rom = re.match(r"^(iv|iii|ii|i)([a-c])?$", low)
        if m_rom:
            return m_rom.group(1).upper() + (m_rom.group(2).upper() if m_rom.group(2) else "")
        return str(v).strip()

    return series.map(_conv)


def _normalize_survival_time(
    series: pd.Series, raw_col: str, target_col: str, dataset_id: str, review_items: List[Dict]
) -> pd.Series:
    nums = pd.to_numeric(series.astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
    valid = nums.dropna()
    if valid.empty:
        return nums

    col_low = raw_col.lower()
    if "day" in col_low:
        return (nums / 30.4375).round(2)
    if "year" in col_low or "yr" in col_low:
        return (nums * 12.0).round(2)
    if "month" in col_low or "mo" in col_low:
        return nums.round(2)

    max_v, med_v = float(valid.max()), float(valid.median())
    if max_v > 365 and med_v > 150:
        review_items.append({
            "dataset_id": dataset_id,
            "source_file": "harmonized",
            "issue_type": "survival_unit_converted_days_to_months",
            "raw_column": raw_col,
            "details": f"Max={max_v:.1f}, Median={med_v:.1f} clearly day-scale; converted to months for {target_col}. Verify.",
        })
        return (nums / 30.4375).round(2)

    if max_v > 180:
        review_items.append({
            "dataset_id": dataset_id,
            "source_file": "harmonized",
            "issue_type": "survival_unit_verify_only",
            "raw_column": raw_col,
            "details": f"Unit unspecified (Max={max_v:.1f}, Median={med_v:.1f}); kept raw values as months for {target_col}. Verify.",
        })
    return nums.round(2)


def _merge_multi_value(
    existing: pd.Series, incoming: pd.Series, existing_col: str, incoming_col: str, already_labeled: bool
) -> pd.Series:
    def _combine_row(a, b):
        has_a = pd.notna(a) and str(a).strip() != ""
        has_b = pd.notna(b) and str(b).strip() != ""
        if has_a and has_b:
            left_str = str(a).strip() if already_labeled else f"{existing_col}={str(a).strip()}"
            return f"{left_str} | {incoming_col}={str(b).strip()}"
        if has_a:
            return str(a).strip() if already_labeled else f"{existing_col}={str(a).strip()}"
        if has_b:
            return f"{incoming_col}={str(b).strip()}"
        return pd.NA

    return pd.Series([_combine_row(a, b) for a, b in zip(existing, incoming)], index=existing.index)


def harmonize_dataset(
    raw_df: pd.DataFrame,
    study_info: Dict,
    use_llm: bool = True,
    profile: str = "oncology",
    custom_vars: Optional[Sequence[CustomVarSpec]] = None,
) -> Tuple[pd.DataFrame, List[Dict], List[Dict], str]:
    dataset_id = study_info["dataset_id"]
    schema = PROFILES.get(profile, CORE_SCHEMA)
    custom_specs = list(custom_vars or [])
    custom_by_name = {sp.name: sp for sp in custom_specs}
    custom_only_names = [sp.name for sp in custom_specs if sp.name not in schema]
    allowed_all = set(schema) | set(custom_only_names)
    col_defs = study_info.get("column_definitions") or {}

    cache = _load_cache()
    mapping_log = []
    review_items = []
    model_used = ""

    skip_meta_cols = {
        "dataset_id", "sample_id", "platform", "source_file", "_geo_title", "_geo_description",
    }
    candidate_cols = [c for c in raw_df.columns if c not in skip_meta_cols]

    # Decision tuple: (target_col_in_out, method, confidence, reason, status_label, candidate_for)
    col_decisions: Dict[str, Tuple[str, str, float, str, str, str]] = {}
    col_profiles: Dict[str, Dict] = {}
    unknown_for_llm: Dict[str, Dict] = {}

    for col in candidate_cols:
        src_def = _get_source_definition_text(col, col_defs)
        prof = _profile_column_for_llm(raw_df[col], source_def=src_def)
        col_profiles[col] = prof
        dtype_b = prof["dtype"]
        samples = prof["examples"]
        norm_c = _clean_col_name(col)

        # Issue 2: Intra-organ spatial/position descriptors -> preserve as Unresolved (never map to tissue)
        if norm_c in UNRESOLVED_SUBLOCATION_NORMS:
            col_decisions[col] = (
                col,
                "kept_raw_unresolved_sublocation",
                0.0,
                "Intra-organ position/orientation descriptor; not semantically equivalent to tissue/organ of origin; preserved unresolved.",
                "Unresolved",
                "",
            )
            continue

        # Issue 1: DRFS is distinct from DFS/PFS/RFS -> preserve separately (never Recognised as DFS)
        if norm_c in ("drfs_months", "drfs_status"):
            if "survival" in custom_by_name:
                col_decisions[col] = (
                    col,
                    "kept_raw_distinct_endpoint",
                    0.75,
                    "Distant recurrence-free survival (DRFS) is a distinct clinical endpoint from DFS/PFS/RFS; preserved separately.",
                    "Possible match",
                    "survival",
                )
            else:
                col_decisions[col] = (
                    col,
                    "kept_raw_distinct_endpoint",
                    1.0,
                    "Distant recurrence-free survival (DRFS) is a distinct clinical endpoint from DFS/PFS/RFS; preserved separately.",
                    "Distinct",
                    "",
                )
            continue

        if norm_c in KEEP_RAW_EXACT_NORMS:
            col_decisions[col] = (col, "kept_raw_protected_attr", 1.0, f"Preserved distinct attribute '{col}' raw", "Distinct", "")
            continue

        # Issue 3: Verify MSI_TYPE against authoritative source definition + observed categorical MSI values
        if norm_c == "msi_type" and "msi_status" in schema:
            ok_msi, msi_reason = _verify_msi_type_against_definition(col, raw_df[col], src_def)
            if ok_msi:
                col_decisions[col] = ("msi_status", "verified_source_definition", 0.95, msi_reason, "Recognised", "")
            else:
                col_decisions[col] = (
                    col,
                    "unverified_msi_type",
                    0.60,
                    msi_reason,
                    "Possible match" if ("msi" in custom_by_name or "msi_status" in custom_by_name) else "Unresolved",
                    "msi_status",
                )
                review_items.append({
                    "dataset_id": dataset_id,
                    "source_file": str(raw_df["source_file"].iloc[0]),
                    "issue_type": "unverified_source_definition",
                    "raw_column": col,
                    "details": msi_reason,
                })
            continue

        if norm_c == "tmb_nonsynonymous" and "tmb_value" in schema:
            col_decisions[col] = ("tmb_value", "rule_cbio_tmb", 0.99, "Standardized cBioPortal TMB (mut/Mb)", "Recognised", "")
            continue

        target, method, conf, reason = _tier1_map_header(col, dtype_b, cache, schema)
        if target:
            reject_msg = _reject_semantic_mismatch(norm_c, target, raw_df[col])
            if reject_msg:
                col_decisions[col] = (col, "kept_raw_semantic_guard", 0.0, reject_msg, "Distinct", "")
                continue

        if target == "tissue" and samples:
            joined = " ".join(samples).lower()
            if re.search(r"\b(cancer|carcinoma|leukemia|lymphoma|melanoma|sarcoma|disease|syndrome)\b", joined):
                target, method, conf, reason = "", "unmapped", 0.0, ""

        if target == "sample_type" and samples:
            joined = " ".join(samples).lower()
            has_site = bool(re.search(
                r"\b(colon|cecum|sigmoid|rectum|flexure|descending|ascending|liver|lung|brain|breast|kidney|stomach|pancreas|prostate)\b",
                joined,
            ))
            has_state = bool(re.search(
                r"\b(normal|tumor|tumour|metasta\w*|primary|healthy|control|cell[\s\-]?line|organoid)\b",
                joined,
            ))
            if has_site and not has_state:
                target, method, conf, reason = "tissue", "rule_site_guard", 0.95, "Anatomical site guard"

        if target == "patient_id" and raw_df[col].notna().mean() < 0.50:
            col_decisions[col] = (col, "kept_raw_sparse_patient_guard", 0.0, "Populated on <50% of rows; not a cohort patient_id", "Distinct", "")
            continue

        if not target and custom_specs:
            ct, cm, cc, cr = match_custom_var_tier1(col, custom_specs)
            if not ct:
                for sp in custom_specs:
                    ckey = f"{_spec_hash(sp)}::{norm_c}::{dtype_b}"
                    if norm_c not in NEVER_CACHE_HEADERS and cache.get("custom_headers", {}).get(ckey) == sp.name:
                        ct, cm, cc, cr = sp.name, "custom_cache", 0.95, f"Cached custom variable '{sp.name}' ({dtype_b})"
                        break
            if ct:
                target, method, conf, reason = ct, cm, cc, cr

        if target:
            col_decisions[col] = (target, method, conf, reason, "Recognised", "")
        elif samples:
            unknown_for_llm[col] = prof

    mapped_targets = {t for t, _, _, _, st, _ in col_decisions.values() if st == "Recognised"}
    need_patient_id = "patient_id" not in mapped_targets

    sample_titles_probe = []
    if need_patient_id and "_geo_title" in raw_df.columns:
        uniq_titles = raw_df["_geo_title"].dropna().astype(str).unique().tolist()
        if len(uniq_titles) <= 8:
            sample_titles_probe = uniq_titles
        else:
            step = max(1, len(uniq_titles) // 8)
            sample_titles_probe = uniq_titles[::step][:8]

    study_disease = None
    patient_id_regex = None

    if use_llm and (unknown_for_llm or sample_titles_probe):
        filled_scalars = sorted(t for t in mapped_targets if t not in MULTI_VALUE_TARGETS)
        unresolved_custom_specs = [sp for sp in custom_specs if sp.name not in mapped_targets]
        llm_cols, study_disease, patient_id_regex, model_used, llm_err = _tier2_llm_map_headers(
            unknown_for_llm,
            study_info,
            schema,
            sample_titles_probe,
            custom_var_specs=unresolved_custom_specs,
            exclude_targets=filled_scalars,
        )
        if study_disease and not study_info.get("study_disease"):
            study_info["study_disease"] = study_disease
        if llm_err:
            review_items.append({
                "dataset_id": dataset_id,
                "source_file": str(raw_df["source_file"].iloc[0]),
                "issue_type": "tier2_llm_failed",
                "raw_column": ", ".join(list(unknown_for_llm.keys())[:5]),
                "details": f"Tier 2 LLM failed after retries/fallbacks ({llm_err}); Tier 1 results only.",
            })

        cache_dirty = False
        for col, info in llm_cols.items():
            target = str(info.get("target") or "KEEP_EXTRA").strip()
            llm_status = str(info.get("status") or "distinct").strip().lower()
            cand_for = str(info.get("candidate_for") or "").strip()
            conf = float(info.get("confidence", 0.0))
            reason = str(info.get("reason", "") or "").strip()
            norm = _clean_col_name(col)
            dtype_b = col_profiles[col]["dtype"]

            is_custom_target = target in custom_only_names
            min_accept = 0.85 if (is_custom_target or target == "tissue") else 0.80

            if llm_status == "equivalent" and target in allowed_all and conf >= min_accept:
                if target in filled_scalars:
                    col_decisions[col] = (col, "kept_raw_target_already_filled", conf, f"'{target}' already resolved in Tier 1; kept '{col}' raw", "Distinct", "")
                    continue

                if target == "tissue":
                    joined_u = " ".join(col_profiles[col]["examples"]).lower()
                    has_dis = bool(re.search(r"\b(cancer|carcinoma|leukemia|lymphoma|melanoma|sarcoma|disease|syndrome)\b", joined_u))
                    has_org = bool(re.search(r"\b(colon|cecum|sigmoid|rectum|liver|lung|brain|breast|mucosa|blood|plasma)\b", joined_u))
                    if has_dis and not has_org:
                        target = "disease"

                if (not is_custom_target) and is_anti_pattern(norm, target):
                    st_blk = "Unresolved" if target == "tissue" else "Distinct"
                    col_decisions[col] = (col, "kept_raw_anti_pattern_guard", conf, f"'{col}' blocked by registry anti-pattern for '{target}'", st_blk, "")
                    continue
                if (not is_custom_target) and not is_dtype_compatible(target, dtype_b):
                    col_decisions[col] = (col, "kept_raw_dtype_guard", conf, f"Column dtype '{dtype_b}' incompatible with '{target}'", "Distinct", "")
                    continue

                reject_msg = _reject_semantic_mismatch(norm, target, raw_df[col])
                if reject_msg:
                    col_decisions[col] = (col, "kept_raw_semantic_guard", conf, reject_msg, "Distinct", "")
                    continue
                if target == "stage" and re.match(r"^(?:tnm|pathologic|clinical|ajcc|p|c)?_?[tnm](?:_stage|_status|_category)?$", norm):
                    col_decisions[col] = (col, "kept_raw_tnm_guard", conf, "T/N/M sub-component preserved separately", "Distinct", "")
                    continue
                if target == "patient_id" and raw_df[col].notna().mean() < 0.50:
                    col_decisions[col] = (col, "kept_raw_sparse_patient_guard_t2", conf, "Populated on <50% of rows; kept raw", "Distinct", "")
                    continue
                if target == "patient_id" and re.search(r"(?:^|_)(batch|center|centre|hospital|cohort|dataset|plate|chip|cluster|subtype|series)(?:$|_)", norm):
                    col_decisions[col] = (col, "kept_raw_patient_guard", conf, "Grouping column blocked from patient_id", "Distinct", "")
                    continue
                if is_custom_target and re.search(r"(?:^|_)(dna|protein|exon|exon_number|cds|aa|codon|allele|vaf)(?:$|_)", norm) and not re.search(r"(?:^|_)(dna|protein|exon|cds|aa|codon|vaf)(?:$|_)", target):
                    col_decisions[col] = (col, "kept_raw_subdetail_guard", conf, "Mutation/assay sub-detail preserved separately", "Distinct", "")
                    continue

                method_tag = f"llm_custom:{model_used}" if is_custom_target else f"llm:{model_used}"
                col_decisions[col] = (target, method_tag, conf, reason, "Recognised", "")

                if norm not in NEVER_CACHE_HEADERS and conf >= 0.85:
                    if is_custom_target and target in custom_by_name:
                        ckey = f"{_spec_hash(custom_by_name[target])}::{norm}::{dtype_b}"
                        cache["custom_headers"][ckey] = target
                        cache_dirty = True
                    elif not is_custom_target:
                        cache["headers"][f"{norm}::{dtype_b}"] = target
                        cache_dirty = True

                if conf < 0.85:
                    review_items.append({
                        "dataset_id": dataset_id,
                        "source_file": str(raw_df["source_file"].iloc[0]),
                        "issue_type": "low_confidence_llm_mapping",
                        "raw_column": col,
                        "details": f"Mapped to '{target}' (conf={conf:.2f}): {reason}",
                    })

            elif (
                llm_status == "possible_match"
                or (llm_status == "equivalent" and target in allowed_all and 0.55 <= conf < min_accept)
            ):
                resolved_cand = cand_for if cand_for in allowed_all else (target if target in allowed_all else "")
                col_decisions[col] = (
                    col,
                    f"llm_possible_match:{model_used}",
                    conf,
                    reason or "Possible match; insufficient evidence for auto-mapping",
                    "Possible match",
                    resolved_cand,
                )
                if resolved_cand in custom_by_name:
                    review_items.append({
                        "dataset_id": dataset_id,
                        "source_file": str(raw_df["source_file"].iloc[0]),
                        "issue_type": "possible_custom_var_match",
                        "raw_column": col,
                        "details": f"Possible match for '{resolved_cand}' (conf={conf:.2f}); kept raw: {reason}",
                    })

            elif llm_status == "unresolved":
                col_decisions[col] = (
                    col,
                    f"llm_unresolved:{model_used}",
                    conf,
                    reason or "Insufficient evidence to verify meaning",
                    "Unresolved",
                    cand_for if cand_for in allowed_all else "",
                )

            else:
                col_decisions[col] = (col, "kept_raw", conf, reason or "Kept original raw header", "Distinct", "")

        if cache_dirty:
            _save_cache(cache)

    out = pd.DataFrame(index=raw_df.index)
    out["dataset_id"] = raw_df["dataset_id"]
    out["sample_id"] = raw_df["sample_id"]
    if "_geo_title" in raw_df.columns:
        out["raw_sample_title"] = raw_df["_geo_title"]
    out["platform"] = raw_df["platform"]
    out["source_file"] = raw_df["source_file"]

    target_sources: Dict[str, List[str]] = {}
    for col in candidate_cols:
        target, method, conf, reason, status_lbl, cand_for = col_decisions.get(
            col, (col, "kept_raw", 0.0, "Kept original raw header", "Distinct", "")
        )
        prof = col_profiles.get(col, {"dtype": "unknown", "examples": []})

        # Issue 5: Resolve scalar collisions BEFORE logging so collision-preserved columns
        # are NEVER recorded as Recognised equivalents of the target column.
        log_target = target
        log_method = method
        log_status = status_lbl
        log_cand = cand_for
        log_reason = reason

        if target in out.columns:
            prev_cols = target_sources.get(target, [])
            if target in MULTI_VALUE_TARGETS:
                out[target] = _merge_multi_value(
                    out[target], raw_df[col], prev_cols[0], col, already_labeled=(len(prev_cols) > 1)
                )
                target_sources.setdefault(target, []).append(col)
            else:
                both_present = out[target].notna() & raw_df[col].notna()
                has_conflict = bool((out.loc[both_present, target].astype(str) != raw_df.loc[both_present, col].astype(str)).any())
                if has_conflict and prev_cols:
                    # Preserve colliding column separately without overwriting or mixing into out[target]
                    if col != target and col not in out.columns:
                        out[col] = raw_df[col]
                    log_target = col
                    log_method = f"{method}|collision_preserved"
                    log_status = "Possible match"
                    log_cand = target
                    log_reason = f"Collision with '{prev_cols[0]}' on '{target}'; preserved separately as '{col}'."
                    review_items.append({
                        "dataset_id": dataset_id,
                        "source_file": str(raw_df["source_file"].iloc[0]),
                        "issue_type": "scalar_column_collision",
                        "raw_column": f"{prev_cols[0]} + {col}",
                        "details": f"Both mapped to '{target}' with differing values; kept '{prev_cols[0]}' in '{target}' and preserved '{col}' separately.",
                    })
                else:
                    out[target] = out[target].combine_first(raw_df[col])
                    target_sources.setdefault(target, []).append(col)
        else:
            out[target] = raw_df[col]
            target_sources[target] = [col]

        ont_id, ont_label, pred_id, map_just = _sssom_provenance(col, log_target, log_method, log_status)
        mapping_log.append({
            "dataset_id": dataset_id,
            "source_file": str(raw_df["source_file"].iloc[0]),
            "raw_column": col,
            "target_column": log_target,
            "ontology_id": ont_id,
            "ontology_label": ont_label,
            "predicate_id": pred_id,
            "mapping_justification": map_just,
            "method": log_method,
            "confidence": conf,
            "status": log_status,
            "candidate_for": log_cand,
            "dtype": prof["dtype"],
            "sample_values": "; ".join(prof["examples"][:4]),
            "reason": log_reason,
        })

    for c in schema + custom_only_names:
        if c not in out.columns:
            out[c] = pd.NA

    if out["patient_id"].isna().all() and patient_id_regex and "_geo_title" in raw_df.columns:
        extracted_pts = _extract_patient_id_by_regex(raw_df["_geo_title"], patient_id_regex)
        if extracted_pts is not None:
            out["inferred_patient_id"] = extracted_pts
            mapping_log.append({
                "dataset_id": dataset_id,
                "source_file": str(raw_df["source_file"].iloc[0]),
                "raw_column": f"_geo_title (regex: {patient_id_regex})",
                "target_column": "inferred_patient_id",
                "ontology_id": "",
                "ontology_label": "",
                "predicate_id": "",
                "mapping_justification": "semapv:SemanticSimilarityThresholdMatching",
                "method": f"llm_title_regex:{model_used}",
                "confidence": 0.85,
                "status": "Recognised",
                "candidate_for": "",
                "dtype": "categorical",
                "sample_values": "",
                "reason": "Extracted recurring patient stem from sample titles",
            })

    if out["sample_type"].isna().all():
        st_text = (
            raw_df.get("source_name_ch1", pd.Series("", index=raw_df.index)).fillna("").astype(str)
            + " "
            + raw_df.get("_geo_title", pd.Series("", index=raw_df.index)).fillna("").astype(str)
        )
        inferred_st = _infer_sample_type_from_text(st_text)
        if inferred_st.notna().any():
            out["sample_type"] = inferred_st
            mapping_log.append({
                "dataset_id": dataset_id,
                "source_file": str(raw_df["source_file"].iloc[0]),
                "raw_column": "source_name_ch1 + _geo_title",
                "target_column": "sample_type",
                "ontology_id": "",
                "ontology_label": "",
                "predicate_id": "",
                "mapping_justification": "semapv:CompositeMatching",
                "method": "rule_composite_backfill",
                "confidence": 0.90,
                "status": "Recognised",
                "candidate_for": "",
                "dtype": "categorical",
                "sample_values": "",
                "reason": "Inferred specimen state from source_name_ch1 + sample title",
            })

    for c in out.columns:
        if c in PROTECTED_ID_COLS:
            continue
        if out[c].dtype == object or pd.api.types.is_string_dtype(out[c]):
            out[c] = out[c].map(clean_missing)

    if "sample_type" in out.columns and out["sample_type"].notna().any():
        st_uniq = {str(v).strip().lower() for v in out["sample_type"].dropna().unique()}
        st_raw_src = " ".join(target_sources.get("sample_type", [])).lower()
        if st_uniq.issubset({"yes", "no", "true", "false", "1", "0"}) and re.search(r"tumor|tumour|cancer|malignan", st_raw_src):
            out["sample_type"] = out["sample_type"].map(
                lambda x: ("tumor" if str(x).strip().lower() in ("yes", "true", "1") else "normal_control")
                if pd.notna(x) else pd.NA
            )
        generic_st_tokens = {"tissue sample", "tissue", "sample", "specimen", "biospecimen", "human tissue", "dna", "rna"}
        if st_uniq and st_uniq.issubset(generic_st_tokens) and "tissue" in out.columns and out["tissue"].notna().any():
            t_uniq = {str(v).strip() for v in out["tissue"].dropna().unique()}
            if len(t_uniq) > 1 or any(
                re.search(r"\b(tumor|tumour|til|normal|metasta\w*|pbmc|blood|lymphocyte|organoid|cell[\s\-]?line)\b", v, re.IGNORECASE)
                for v in t_uniq
            ):
                out["raw_sample_type"] = out["sample_type"]
                out["sample_type"] = out["tissue"]
                mapping_log.append({
                    "dataset_id": dataset_id,
                    "source_file": str(raw_df["source_file"].iloc[0]),
                    "raw_column": "tissue (refined generic sample_type)",
                    "target_column": "sample_type",
                    "ontology_id": "",
                    "ontology_label": "",
                    "predicate_id": "",
                    "mapping_justification": "semapv:CompositeMatching",
                    "method": "rule_generic_sample_type_refined",
                    "confidence": 0.90,
                    "status": "Recognised",
                    "candidate_for": "",
                    "dtype": "categorical",
                    "sample_values": "",
                    "reason": "Replaced generic sample_type placeholder with specific tissue labels",
                })

    if "sex" in out.columns and out["sex"].notna().any():
        out["sex"] = out["sex"].map(lambda x: SEX_MAP.get(str(x).strip().lower(), x) if pd.notna(x) else pd.NA)
        uniq_sex = set(out["sex"].dropna().unique())
        if uniq_sex - {"male", "female"}:
            review_items.append({
                "dataset_id": dataset_id,
                "source_file": "harmonized",
                "issue_type": "nonstandard_sex_values",
                "raw_column": target_sources.get("sex", ["sex"])[0],
                "details": f"Unresolved values: {sorted(uniq_sex - {'male', 'female'})[:5]}",
            })

    if "msi_status" in out.columns and out["msi_status"].notna().any():
        out["msi_status"] = out["msi_status"].map(
            lambda x: MSI_MAP.get(str(x).strip().lower(), x) if pd.notna(x) else pd.NA
        )

    if "age" in out.columns and out["age"].notna().any():
        out["age"] = _normalize_numeric_age(out["age"], dataset_id, review_items)

    if "stage" in out.columns and out["stage"].notna().any():
        out["stage"] = _normalize_stage(out["stage"], target_sources.get("stage", ["stage"])[0])
        is_norm = out["sample_type"].fillna("").astype(str).str.contains(
            r"\b(?:normal|non[\s\-]?tumor\w*|healthy|control)\b", case=False, regex=True
        )
        norm_staged = int((is_norm & out["stage"].notna()).sum())
        if norm_staged > 0:
            review_items.append({
                "dataset_id": dataset_id,
                "source_file": "harmonized",
                "issue_type": "normal_sample_has_tumor_stage",
                "raw_column": target_sources.get("stage", ["stage"])[0],
                "details": f"{norm_staged} normal_control rows carry donor tumor stage; filter normal samples before tumor-stage modeling.",
            })

    for surv_col in ("os_months", "dss_months", "pfs_months", "dfs_months", "rfs_months"):
        if surv_col in out.columns and out[surv_col].notna().any():
            out[surv_col] = _normalize_survival_time(
                out[surv_col], target_sources.get(surv_col, [surv_col])[0], surv_col, dataset_id, review_items
            )

    for stat_col in ("os_status", "dss_status", "pfs_status", "dfs_status", "rfs_status"):
        if stat_col in out.columns and out[stat_col].notna().any():
            uniq = set(out[stat_col].dropna().astype(str).str.strip().unique())
            if uniq.issubset({"0", "1", "0.0", "1.0"}):
                review_items.append({
                    "dataset_id": dataset_id,
                    "source_file": "harmonized",
                    "issue_type": "binary_survival_polarity_check",
                    "raw_column": target_sources.get(stat_col, [stat_col])[0],
                    "details": f"{stat_col} uses 0/1 coding without text labels; verify whether 1 = event/dead.",
                })

    front = [c for c in ("dataset_id", "sample_id", "raw_sample_title", "patient_id", "inferred_patient_id") if c in out.columns]
    core_mid = [c for c in schema if c not in front and c not in ("platform", "source_file")]
    custom_mid = [c for c in custom_only_names if c in out.columns]
    tail_meta = [c for c in ("platform", "source_file") if c in out.columns]
    extra_cols = sorted([c for c in out.columns if c not in front + core_mid + custom_mid + tail_meta])
    out = out[front + core_mid + custom_mid + extra_cols + tail_meta]
    return out, mapping_log, review_items, model_used


def _is_id_like_column(col: str, series: pd.Series) -> bool:
    norm = _clean_col_name(col)
    if col in PROTECTED_ID_COLS or ID_NAME_RE.search(norm):
        return True
    non_null = series.dropna().astype(str)
    if len(non_null) >= 10 and (non_null.nunique() / len(non_null)) > 0.85:
        if pd.to_numeric(non_null, errors="coerce").notna().mean() < 0.80:
            return True
    return False


def harmonize_cross_cohort_extras(
    project_results: List[Dict],
    profile: str = "oncology",
    use_llm: bool = True,
    custom_var_names: Optional[Sequence[str]] = None,
) -> List[str]:
    if not use_llm or len(project_results) < 2 or not get_api_key():
        return []

    norm_bp = {_clean_col_name(x) for x in TECHNICAL_BOILERPLATE_COLS}
    schema_set = set(PROFILES.get(profile, CORE_SCHEMA)) | PROTECTED_ID_COLS | set(custom_var_names or [])
    batch_extras: Dict[str, Dict[str, List[str]]] = {}

    for res in project_results:
        pid = res["project_id"]
        df = res["harm_df"]
        p_extras = {}
        for col in df.columns:
            if col in schema_set or _clean_col_name(col) in norm_bp or _is_id_like_column(col, df[col]):
                continue
            vals = df[col].dropna().astype(str).unique()[:4].tolist()
            if vals:
                p_extras[col] = vals
        if p_extras:
            batch_extras[pid] = p_extras

    if len(batch_extras) < 2:
        return []

    prompt = f"""You are comparing NON-CORE clinical/biological metadata columns across multiple bioinformatics datasets.

Input format: {{project_id: {{raw_column_name: [example_values]}}}}
{json.dumps(batch_extras, indent=2)}

Task:
Identify ONLY columns that represent the EXACT SAME biological/clinical concept across AT LEAST 2 DIFFERENT projects under different column names (for example: "kras.mutation" in Project A and "KRAS_status" in Project B -> canonical_name "kras_mutation").

Strict rules:
- NEVER include a column that only appears in 1 project.
- NEVER merge IDs, sample names, batch labels, or unrelated variables.
- NEVER force weak matches; if no shared non-core variables exist across >= 2 projects, return {{"groups": []}}.
- Use concise lowercase snake_case for canonical_name.

Return ONLY valid JSON:
{{
  "groups": [
    {{
      "canonical_name": "<snake_case_name>",
      "members": [{{"project_id": "<id>", "raw_column": "<exact_raw_column>"}}]
    }}
  ]
}}
"""
    data, model_used, err = _call_gemini_json(prompt)
    if err or not isinstance(data, dict):
        return []

    by_pid = {r["project_id"]: r for r in project_results}
    unified_names = []

    for grp in data.get("groups", []):
        cname = _clean_col_name(grp.get("canonical_name", ""))
        members = grp.get("members", [])
        if not cname or cname in schema_set or cname in norm_bp or ID_NAME_RE.search(cname):
            continue

        valid_members = []
        seen_pids = set()
        for m in members:
            pid = m.get("project_id")
            rcol = m.get("raw_column")
            if pid in by_pid and rcol in by_pid[pid]["harm_df"].columns and pid not in seen_pids:
                if not _is_id_like_column(rcol, by_pid[pid]["harm_df"][rcol]):
                    valid_members.append((pid, rcol))
                    seen_pids.add(pid)

        if len(valid_members) < 2:
            continue

        applied = 0
        for pid, rcol in valid_members:
            res = by_pid[pid]
            df = res["harm_df"]
            if cname in df.columns and cname != rcol:
                continue
            if cname != rcol:
                res["harm_df"] = df.rename(columns={rcol: cname})
                res["map_log"].append({
                    "dataset_id": pid,
                    "source_file": "cross_cohort_pass2",
                    "raw_column": rcol,
                    "target_column": cname,
                    "ontology_id": "",
                    "ontology_label": "",
                    "predicate_id": "",
                    "mapping_justification": "semapv:SemanticSimilarityThresholdMatching",
                    "method": f"cross_cohort_llm:{model_used}",
                    "confidence": 0.90,
                    "status": "Recognised",
                    "candidate_for": "",
                    "dtype": _infer_dtype_bucket(res["harm_df"][cname]),
                    "sample_values": "",
                    "reason": "Cross-cohort shared non-core variable",
                })
            applied += 1

        if applied >= 2:
            unified_names.append(cname)

    if unified_names:
        print(f"\n[Pass 2 Cross-Cohort] Unified {len(unified_names)} shared non-core column(s): {unified_names}")
    return unified_names
