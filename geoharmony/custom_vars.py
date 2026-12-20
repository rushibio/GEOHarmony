import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from rapidfuzz import fuzz


@dataclass
class CustomVarSpec:
    name: str
    description: str = ""
    synonyms: List[str] = field(default_factory=list)


def normalize_var_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def custom_vars_signature(specs: Sequence[CustomVarSpec]) -> str:
    if not specs:
        return "none"
    payload = [
        {"name": s.name, "description": s.description, "synonyms": sorted(s.synonyms)}
        for s in sorted(specs, key=lambda x: x.name)
    ]
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _parse_entry(name: str, description: str = "", synonyms: Optional[Sequence[str]] = None) -> Optional[CustomVarSpec]:
    clean_name = normalize_var_name(name)
    if not clean_name:
        return None
    syns = [normalize_var_name(s) for s in (synonyms or []) if normalize_var_name(s)]
    return CustomVarSpec(
        name=clean_name,
        description=str(description or "").strip(),
        synonyms=list(dict.fromkeys(s for s in syns if s != clean_name)),
    )


def load_custom_vars(
    source: Optional[Union[str, Path, Sequence[Union[str, Dict, CustomVarSpec]], Dict[str, str]]]
) -> List[CustomVarSpec]:
    """
    Loads researcher-defined custom variables from:
      - None -> []
      - Path to .json, .csv, or .txt file
      - Comma-separated string (e.g., "braak_stage, apoe_genotype")
      - Python list of strings, dicts ({name, description, synonyms}), or CustomVarSpec
      - Python dict ({var_name: description})
    """
    if not source:
        return []

    specs: List[CustomVarSpec] = []

    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.exists() and p.is_file():
            ext = p.suffix.lower()
            if ext == ".json":
                raw = json.loads(p.read_text(encoding="utf-8"))
                return load_custom_vars(raw)
            if ext == ".csv":
                with p.open("r", encoding="utf-8-sig", newline="") as f:
                    reader = csv.DictReader(f)
                    if reader.fieldnames:
                        fmap = {c.strip().lower(): c for c in reader.fieldnames}
                        name_col = fmap.get("name") or fmap.get("variable") or fmap.get("field") or reader.fieldnames[0]
                        desc_col = fmap.get("description") or fmap.get("desc")
                        syn_col = fmap.get("synonyms") or fmap.get("aliases")
                        for row in reader:
                            syns = re.split(r"[;|,]", row.get(syn_col, "") or "") if syn_col else []
                            sp = _parse_entry(row.get(name_col, ""), row.get(desc_col, "") if desc_col else "", syns)
                            if sp:
                                specs.append(sp)
            else:
                # TXT format: one variable per line; supports "name", "name: desc", or "name | desc | syn1, syn2"
                for line in p.read_text(encoding="utf-8").splitlines():
                    ln = line.strip()
                    if not ln or ln.startswith("#"):
                        continue
                    if "|" in ln:
                        parts = [x.strip() for x in ln.split("|")]
                        syns = re.split(r"[;,]", parts[2]) if len(parts) > 2 else []
                        sp = _parse_entry(parts[0], parts[1] if len(parts) > 1 else "", syns)
                    elif ":" in ln:
                        k, v = ln.split(":", 1)
                        sp = _parse_entry(k, v)
                    else:
                        sp = _parse_entry(ln)
                    if sp:
                        specs.append(sp)
        else:
            # Inline comma-separated string
            for token in re.split(r"[,;\n]+", str(source)):
                sp = _parse_entry(token)
                if sp:
                    specs.append(sp)
    elif isinstance(source, dict):
        for k, v in source.items():
            if isinstance(v, dict):
                sp = _parse_entry(k, v.get("description", ""), v.get("synonyms", []))
            else:
                sp = _parse_entry(k, str(v or ""))
            if sp:
                specs.append(sp)
    else:
        for item in source:
            if isinstance(item, CustomVarSpec):
                specs.append(item)
            elif isinstance(item, dict):
                syns = item.get("synonyms", [])
                if isinstance(syns, str):
                    syns = re.split(r"[;|,]", syns)
                sp = _parse_entry(item.get("name", ""), item.get("description", ""), syns)
                if sp:
                    specs.append(sp)
            else:
                sp = _parse_entry(str(item))
                if sp:
                    specs.append(sp)

    # Deduplicate by normalized name preserving order
    dedup: Dict[str, CustomVarSpec] = {}
    for sp in specs:
        if sp.name not in dedup:
            dedup[sp.name] = sp
    return list(dedup.values())


def match_custom_var_tier1(raw_col: str, specs: Sequence[CustomVarSpec]) -> Tuple[str, str, float, str]:
    """Deterministic Tier-1 matcher for researcher-defined variables (exact -> synonym -> fuzzy >= 88)."""
    if not specs:
        return "", "unmapped", 0.0, ""
    norm = normalize_var_name(re.sub(r"__supp$", "", str(raw_col).strip()))
    if not norm:
        return "", "unmapped", 0.0, ""

    for sp in specs:
        if norm == sp.name:
            return sp.name, "custom_exact", 1.0, f"Exact match to custom variable '{sp.name}'"
        if norm in sp.synonyms:
            return sp.name, "custom_synonym", 0.98, f"Matched custom synonym for '{sp.name}'"

    if len(norm) >= 5:
        best_sp, best_sc = None, 0
        for sp in specs:
            for cand in [sp.name] + sp.synonyms:
                sc = fuzz.ratio(norm, cand)
                if sc > best_sc:
                    best_sp, best_sc = sp, sc
        if best_sp is not None and best_sc >= 88:
            return best_sp.name, "custom_fuzzy", round(best_sc / 100.0, 2), f"Fuzzy match ({best_sc}%) to '{best_sp.name}'"

    return "", "unmapped", 0.0, ""
