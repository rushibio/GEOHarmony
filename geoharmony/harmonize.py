import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import pandas as pd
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
from .ingest import clean_missing

_DISCOVERED_MODELS: List[str] = []

PROTECTED_ID_COLS = {
    "dataset_id", "sample_id", "raw_sample_title", "patient_id",
    "inferred_patient_id", "platform", "source_file",
}
ID_NAME_RE = re.compile(
    r"(^|_)(id|ids|accession|barcode|title|filename|file|url|link|gsm|gse|srr|srx|samn|biosample|run|sample|patient|subject|donor|case)($|_)",
    re.IGNORECASE,
)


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


def _call_gemini_json(prompt: str) -> Tuple[Optional[Dict], str, Optional[str]]:
    api_key = get_api_key()
    if not api_key:
        return None, "", "No API key"

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    models_to_try = resolve_gemini_models(client)[:3]
    last_err = None

    for model_name in models_to_try:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                return json.loads(resp.text), model_name, None
            except Exception as e:
                last_err = f"{model_name}: {str(e)[:180]}"
                err_low = str(e).lower()
                if any(tok in err_low for tok in ("503", "429", "unavailable", "resource_exhausted", "overloaded")):
                    wait_s = attempt + 1
                    print(f"  [Tier 2 {model_name} busy (attempt {attempt + 1}/2); retrying in {wait_s}s...]")
                    time.sleep(wait_s)
                    continue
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
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"headers": {}}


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


def _tier1_map_header(raw_col: str, cache: Dict, schema: List[str]) -> Tuple[str, str, float]:
    norm = _clean_col_name(raw_col)
    if norm in schema:
        return norm, "exact", 1.0

    if norm not in NEVER_CACHE_HEADERS and norm in cache["headers"]:
        cached_t = cache["headers"][norm]
        if cached_t in schema:
            return cached_t, "cache", 0.95

    for pattern, target in HEADER_RULES:
        if target in schema and re.match(pattern, norm):
            return target, "rule", 0.98

    if len(norm) >= 5 and norm not in NEVER_CACHE_HEADERS:
        best_t, best_s = None, 0
        for target in schema:
            if target in ("dataset_id", "sample_id", "source_file", "platform"):
                continue
            sc = fuzz.ratio(norm, target)
            if sc > best_s:
                best_t, best_s = target, sc
        if best_s >= 88:
            return best_t, "fuzzy", round(best_s / 100.0, 2)

    return "", "unmapped", 0.0


def _tier2_llm_map_headers(
    unknown_cols: Dict[str, List[str]],
    study_info: Dict,
    schema: List[str],
    sample_titles_for_patient_id: List[str],
) -> Tuple[Dict[str, Dict], Optional[str], Optional[str], str, Optional[str]]:
    if not get_api_key() or (not unknown_cols and not sample_titles_for_patient_id):
        return {}, None, None, "", None

    allowed_targets = [
        c for c in schema
        if c not in ("dataset_id", "sample_id", "platform", "source_file")
    ]

    prompt = f"""You are a clinical bioinformatics metadata harmonizer.
Study title: {study_info.get("title", "")}
Study summary: {study_info.get("summary", "")[:500]}

Allowed target schema columns:
{json.dumps(allowed_targets)}

Tasks:
1. Map each incoming raw column below (shown with up to 5 unique non-missing values) to ONE allowed target column, OR "KEEP_EXTRA" if none fits cleanly.
   - Use BOTH the column name AND the example values (e.g., a column "condition" with ["Normal", "Tumor"] maps to "sample_type"; "group" with ["MRD+", "MRD-"] maps to "mrd_status").
   - Map anatomical locations (e.g. "Colon,Right,Cecum", "Left colon") to "tissue"; map disease names (e.g. "Colorectal cancer") to "disease"; map specimen states (e.g. "Normal", "Primary tumor", "Metastasis") to "sample_type".
   - Never force a bad match (molecular subtypes, gene mutations, or assay/molecule labels belong in "KEEP_EXTRA").
   - Never merge survival endpoints: map OS to os_*, DSS/CSS to dss_*, and PFS/DFS/RFS to pfs_*.
   - Never map individual T, N, or M sub-components (tnm.t, tnm.n, tnm.m, pT, pN, pM, pathologic_T/N/M) to "stage"; send them to "KEEP_EXTRA".
   - Never map batch, center, hospital, cohort, dataset, or plate columns to "patient_id"; send them to "KEEP_EXTRA".
2. Extract "study_disease": the standardized primary disease/condition studied (e.g., "colorectal cancer", "Alzheimer disease") from the title/summary, or null if unclear.
3. Inspect "sample_titles_for_patient_id" below. If they clearly encode a recurring patient/donor ID, return a Python regex with ONE capturing group in "patient_id_regex" that captures ONLY the patient stem (EXCLUDING trailing sample/tissue indices like -1, -2, _T, _N; e.g. for "AMC_2-1" return "(AMC_\\\\d+)"). Return null if no clear pattern exists.

Incoming columns:
{json.dumps(unknown_cols, indent=2)}

sample_titles_for_patient_id:
{json.dumps(sample_titles_for_patient_id, indent=2)}

Return ONLY valid JSON with this exact shape:
{{
  "column_mappings": {{
    "<raw_column>": {{"target": "<allowed_target_or_KEEP_EXTRA>", "confidence": 0.0, "reason": "<short reason>"}}
  }},
  "study_disease": "<standardized disease or null>",
  "patient_id_regex": "<python regex with 1 capturing group or null>"
}}
"""
    data, model_name, err = _call_gemini_json(prompt)
    if err or not isinstance(data, dict):
        print(f"  [Tier 2 LLM failed across all models: {err}]")
        return {}, None, None, "", err
    return (
        data.get("column_mappings", {}),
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
) -> Tuple[pd.DataFrame, List[Dict], List[Dict], str]:
    dataset_id = study_info["dataset_id"]
    schema = PROFILES.get(profile, CORE_SCHEMA)
    cache = _load_cache()
    mapping_log = []
    review_items = []
    model_used = ""

    skip_meta_cols = {
        "dataset_id", "sample_id", "platform", "source_file", "_geo_title", "_geo_description",
    }
    candidate_cols = [c for c in raw_df.columns if c not in skip_meta_cols]

    col_decisions = {}
    unknown_for_llm = {}

    for col in candidate_cols:
        target, method, conf = _tier1_map_header(col, cache, schema)
        samples = raw_df[col].dropna().astype(str).unique()[:5].tolist()

        if target == "tissue" and samples:
            joined = " ".join(samples).lower()
            if re.search(r"\b(cancer|carcinoma|leukemia|lymphoma|melanoma|sarcoma|disease|syndrome)\b", joined):
                target = ""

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
                target, method, conf = "tissue", "rule_site_guard", 0.95

        if target == "patient_id" and raw_df[col].notna().mean() < 0.50:
            col_decisions[col] = (col, "kept_raw_sparse_patient_guard", 0.0)
            continue
        if target:
            col_decisions[col] = (target, method, conf)
        elif samples:
            unknown_for_llm[col] = samples

    mapped_targets = {t for t, _, _ in col_decisions.values()}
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
        llm_cols, study_disease, patient_id_regex, model_used, llm_err = _tier2_llm_map_headers(
            unknown_for_llm, study_info, schema, sample_titles_probe
        )
        if study_disease:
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
            target = info.get("target", "KEEP_EXTRA")
            conf = float(info.get("confidence", 0.0))
            norm = _clean_col_name(col)
            if target in schema and conf >= 0.75:
                if target == "tissue":
                    joined_u = " ".join(unknown_for_llm.get(col, [])).lower()
                    has_dis = bool(re.search(r"\b(cancer|carcinoma|leukemia|lymphoma|melanoma|sarcoma|disease|syndrome)\b", joined_u))
                    has_org = bool(re.search(r"\b(colon|cecum|sigmoid|rectum|liver|lung|brain|breast|mucosa|blood|plasma)\b", joined_u))
                    if has_dis and not has_org:
                        target = "disease"

                # Deterministic guards against T/N/M -> stage and batch/center -> patient_id
                if target == "stage" and re.match(r"^(?:tnm|pathologic|clinical|ajcc|p|c)?_?[tnm](?:_stage|_status|_category)?$", norm):
                    col_decisions[col] = (col, "kept_raw_tnm_guard", conf)
                    continue
                if target == "patient_id" and re.search(r"(?:^|_)(batch|center|centre|hospital|cohort|dataset|plate|chip|cluster|subtype|series)(?:$|_)", norm):
                    col_decisions[col] = (col, "kept_raw_patient_guard", conf)
                    continue
                if target == "patient_id" and raw_df[col].notna().mean() < 0.50:
                    col_decisions[col] = (col, "kept_raw_sparse_patient_guard_t2", conf)
                    continue
                col_decisions[col] = (target, f"llm:{model_used}", conf)
                if norm not in NEVER_CACHE_HEADERS and conf >= 0.85:
                    cache["headers"][norm] = target
                    cache_dirty = True
                if conf < 0.85:
                    review_items.append({
                        "dataset_id": dataset_id,
                        "source_file": str(raw_df["source_file"].iloc[0]),
                        "issue_type": "low_confidence_llm_mapping",
                        "raw_column": col,
                        "details": f"Mapped to '{target}' (conf={conf:.2f}): {info.get('reason', '')}",
                    })
            else:
                # Keep exact original raw header untouched
                col_decisions[col] = (col, "kept_raw", conf)
        if cache_dirty:
            _save_cache(cache)

    out = pd.DataFrame(index=raw_df.index)
    out["dataset_id"] = raw_df["dataset_id"]
    out["sample_id"] = raw_df["sample_id"]
    # Always preserve the exact untouched sample title for downstream joins (matrices/FASTQ/chemo files)
    if "_geo_title" in raw_df.columns:
        out["raw_sample_title"] = raw_df["_geo_title"]
    out["platform"] = raw_df["platform"]
    out["source_file"] = raw_df["source_file"]

    target_sources: Dict[str, List[str]] = {}
    for col in candidate_cols:
        target, method, conf = col_decisions.get(col, (col, "kept_raw", 0.0))
        mapping_log.append({
            "dataset_id": dataset_id,
            "source_file": str(raw_df["source_file"].iloc[0]),
            "raw_column": col,
            "target_column": target,
            "method": method,
            "confidence": conf,
        })

        if target in out.columns:
            prev_cols = target_sources.get(target, [])
            if target in MULTI_VALUE_TARGETS:
                out[target] = _merge_multi_value(
                    out[target], raw_df[col], prev_cols[0], col, already_labeled=(len(prev_cols) > 1)
                )
            else:
                both_present = out[target].notna() & raw_df[col].notna()
                has_conflict = bool((out.loc[both_present, target].astype(str) != raw_df.loc[both_present, col].astype(str)).any())
                if has_conflict and prev_cols:
                    # Preserve the colliding source column verbatim rather than dropping/silently overwriting it
                    if col != target and col not in out.columns:
                        out[col] = raw_df[col]
                    # Never mix conflicting patient_id namespaces; keep primary only and flag
                    if target != "patient_id":
                        out[target] = out[target].combine_first(raw_df[col])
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

    for c in schema:
        if c not in out.columns:
            out[c] = pd.NA

    # Additive inferred_patient_id (never overwrites raw sample/patient IDs)
    if out["patient_id"].isna().all() and patient_id_regex and "_geo_title" in raw_df.columns:
        extracted_pts = _extract_patient_id_by_regex(raw_df["_geo_title"], patient_id_regex)
        if extracted_pts is not None:
            out["inferred_patient_id"] = extracted_pts
            mapping_log.append({
                "dataset_id": dataset_id,
                "source_file": str(raw_df["source_file"].iloc[0]),
                "raw_column": f"_geo_title (regex: {patient_id_regex})",
                "target_column": "inferred_patient_id",
                "method": f"llm_title_regex:{model_used}",
                "confidence": 0.85,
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
                "method": "rule_composite_backfill",
                "confidence": 0.90,
            })

    # Clean missing tokens on clinical/extra columns, NEVER touching raw IDs or raw_sample_title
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
                    "method": "rule_generic_sample_type_refined",
                    "confidence": 0.90,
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

    for surv_col in ("os_months", "dss_months", "pfs_months"):
        if surv_col in out.columns and out[surv_col].notna().any():
            out[surv_col] = _normalize_survival_time(
                out[surv_col], target_sources.get(surv_col, [surv_col])[0], surv_col, dataset_id, review_items
            )

    for stat_col in ("os_status", "dss_status", "pfs_status"):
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

    # Clean front-to-back column ordering
    front = [c for c in ("dataset_id", "sample_id", "raw_sample_title", "patient_id", "inferred_patient_id") if c in out.columns]
    core_mid = [c for c in schema if c not in front and c not in ("platform", "source_file")]
    tail_meta = [c for c in ("platform", "source_file") if c in out.columns]
    extra_cols = sorted([c for c in out.columns if c not in front + core_mid + tail_meta])
    out = out[front + core_mid + extra_cols + tail_meta]
    return out, mapping_log, review_items, model_used


def _is_id_like_column(col: str, series: pd.Series) -> bool:
    """Hard guard: prevents Pass 2 cross-cohort harmonizer from ever touching ID columns."""
    norm = _clean_col_name(col)
    if col in PROTECTED_ID_COLS or ID_NAME_RE.search(norm):
        return True
    non_null = series.dropna().astype(str)
    if len(non_null) >= 10 and (non_null.nunique() / len(non_null)) > 0.85:
        # Allow numeric measurements (like expression scores), block high-cardinality string IDs
        if pd.to_numeric(non_null, errors="coerce").notna().mean() < 0.80:
            return True
    return False


def harmonize_cross_cohort_extras(
    project_results: List[Dict],
    profile: str = "oncology",
    use_llm: bool = True,
) -> List[str]:
    """
    Pass 2 (Cross-Cohort Non-Core Harmonizer):
    Inspects non-core, non-ID columns across >= 2 projects in the batch.
    ONLY unifies headers that represent the exact same biological/clinical variable
    across >= 2 projects; single-project columns stay 100% untouched.
    Never modifies cell values. Returns list of newly unified cross-cohort column names.
    """
    if not use_llm or len(project_results) < 2 or not get_api_key():
        return []

    schema_set = set(PROFILES.get(profile, CORE_SCHEMA)) | PROTECTED_ID_COLS | TECHNICAL_BOILERPLATE_COLS
    batch_extras: Dict[str, Dict[str, List[str]]] = {}

    for res in project_results:
        pid = res["project_id"]
        df = res["harm_df"]
        p_extras = {}
        for col in df.columns:
            if col in schema_set or col.strip().lower() in TECHNICAL_BOILERPLATE_COLS or _clean_col_name(col) in TECHNICAL_BOILERPLATE_COLS or _is_id_like_column(col, df[col]):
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
Identify ONLY columns that represent the EXACT SAME biological/clinical concept across AT LEAST 2 DIFFERENT projects under different column names (for example: "kras.mutation" in Project A and "KRAS_status" in Project B -> canonical_name "kras_mutation"; or "tnm.t" and "pathologic_T" -> "tnm_t").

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
        if not cname or cname in schema_set or ID_NAME_RE.search(cname):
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

        # Enforce >= 2 distinct projects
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
                    "method": f"cross_cohort_llm:{model_used}",
                    "confidence": 0.90,
                })
            applied += 1

        if applied >= 2:
            unified_names.append(cname)

    if unified_names:
        print(f"\n[Pass 2 Cross-Cohort] Unified {len(unified_names)} shared non-core column(s): {unified_names}")
    return unified_names
