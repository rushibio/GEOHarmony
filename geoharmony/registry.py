import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Sequence, Tuple


@lru_cache(maxsize=1)
def get_registry() -> Dict:
    reg_path = Path(__file__).with_name("registry.json")
    return json.loads(reg_path.read_text(encoding="utf-8"))


def get_ontology_info(target_col: str) -> Tuple[str, str, str]:
    """Returns (ontology_id, ontology_label, ontology_relation) for a canonical target."""
    info = get_registry().get("variables", {}).get(target_col, {})
    return (
        str(info.get("ontology_id") or ""),
        str(info.get("ontology_label") or ""),
        str(info.get("ontology_relation") or ""),
    )


def get_ontology_id(target_col: str) -> str:
    return get_ontology_info(target_col)[0]


def get_prompt_definitions(targets: Sequence[str]) -> Dict[str, str]:
    vars_map = get_registry().get("variables", {})
    out = {}
    for t in targets:
        info = vars_map.get(t)
        if info and info.get("definition"):
            dt = "/".join(info.get("expected_dtype", []))
            out[t] = f"{info['definition']} [expected: {dt}]" if dt else info["definition"]
    return out


def is_dtype_compatible(target_col: str, dtype_bucket: str) -> bool:
    if not dtype_bucket or dtype_bucket == "empty":
        return True
    info = get_registry().get("variables", {}).get(target_col)
    if not info or not info.get("expected_dtype"):
        return True
    return dtype_bucket in info["expected_dtype"]


def is_anti_pattern(norm_col: str, target_col: str) -> bool:
    info = get_registry().get("variables", {}).get(target_col)
    if not info:
        return False
    return any(ap in norm_col for ap in info.get("anti_patterns", []))


def match_registry_synonym(
    norm_col: str, dtype_bucket: str, allowed_schema: Sequence[str]
) -> Tuple[str, str, float, str]:
    vars_map = get_registry().get("variables", {})
    allowed_set = set(allowed_schema)
    for target, info in vars_map.items():
        if target not in allowed_set:
            continue
        if is_anti_pattern(norm_col, target):
            continue
        if norm_col in info.get("synonyms", []):
            if not is_dtype_compatible(target, dtype_bucket):
                continue
            return (
                target,
                "registry_synonym",
                0.99,
                f"Matched curated registry synonym for '{target}' ({dtype_bucket})",
            )
    return "", "unmapped", 0.0, ""
