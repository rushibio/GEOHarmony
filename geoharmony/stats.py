import re
from typing import Dict, List, Sequence, Tuple

import pandas as pd

from .config import TECHNICAL_BOILERPLATE_COLS

SKIP_STAT_NORMS = {
    re.sub(r"[^a-z0-9]+", "_", x.strip().lower()).strip("_")
    for x in TECHNICAL_BOILERPLATE_COLS
} | {"raw_sample_type"}


def _norm_name(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")


def compute_project_column_stats(
    df: pd.DataFrame,
    project_id: str,
    priority_cols: Sequence[str] = (),
) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Computes deterministic per-column key statistics for a single harmonized cohort.
    Returns (flat_stats_df, rich_card_records_for_html).
    """
    total = len(df)
    priority_set = set(priority_cols or ())
    flat_rows: List[Dict] = []
    rich_cards: List[Dict] = []

    if total == 0:
        cols = [
            "project_id", "column", "dtype", "filled", "total", "missing_pct",
            "n_unique", "min", "q25", "median", "mean", "q75", "max", "summary",
        ]
        return pd.DataFrame(columns=cols), rich_cards

    # Order priority/core/custom columns first, then populated extra columns
    ordered_cols = [c for c in priority_cols if c in df.columns] + [
        c for c in df.columns if c not in priority_set
    ]

    for col in ordered_cols:
        if _norm_name(col) in SKIP_STAT_NORMS and col not in priority_set:
            continue
        series = df[col]
        non_null = series.dropna()
        if non_null.empty:
            continue
        if non_null.dtype == object or pd.api.types.is_string_dtype(non_null):
            non_null = non_null.astype(str).str.strip()
            non_null = non_null[non_null != ""]
            if non_null.empty:
                continue

        filled = int(len(non_null))
        missing_pct = round((1.0 - filled / total) * 100.0, 1)
        n_unique = int(non_null.nunique())

        num = pd.to_numeric(non_null, errors="coerce")
        is_numeric = (num.notna().mean() >= 0.90) and (n_unique > 2)

        if is_numeric:
            v = num.dropna()
            vmin = round(float(v.min()), 2)
            q25 = round(float(v.quantile(0.25)), 2)
            med = round(float(v.median()), 2)
            mean = round(float(v.mean()), 2)
            q75 = round(float(v.quantile(0.75)), 2)
            vmax = round(float(v.max()), 2)
            summary = f"median {med} (IQR {q25}-{q75}, range {vmin}-{vmax})"

            flat_rows.append({
                "project_id": project_id,
                "column": col,
                "dtype": "numeric",
                "filled": filled,
                "total": total,
                "missing_pct": missing_pct,
                "n_unique": n_unique,
                "min": vmin,
                "q25": q25,
                "median": med,
                "mean": mean,
                "q75": q75,
                "max": vmax,
                "summary": summary,
            })
            rich_cards.append({
                "column": col,
                "dtype": "numeric",
                "filled": filled,
                "total": total,
                "fill_pct": round((filled / total) * 100.0, 1),
                "n_unique": n_unique,
                "min": vmin,
                "q25": q25,
                "median": med,
                "mean": mean,
                "q75": q75,
                "max": vmax,
                "summary": summary,
            })
        else:
            vc = non_null.astype(str).value_counts()
            top_items = [
                {
                    "label": str(k)[:48],
                    "count": int(cnt),
                    "pct": round((int(cnt) / filled) * 100.0, 1),
                }
                for k, cnt in vc.head(5).items()
            ]
            other_cnt = int(vc.iloc[5:].sum()) if len(vc) > 5 else 0
            if other_cnt > 0:
                top_items.append({
                    "label": f"Other ({len(vc) - 5} values)",
                    "count": other_cnt,
                    "pct": round((other_cnt / filled) * 100.0, 1),
                })

            summary = " | ".join(f"{it['label']}: {it['count']} ({it['pct']}%)" for it in top_items[:4])

            flat_rows.append({
                "project_id": project_id,
                "column": col,
                "dtype": "categorical",
                "filled": filled,
                "total": total,
                "missing_pct": missing_pct,
                "n_unique": n_unique,
                "min": pd.NA,
                "q25": pd.NA,
                "median": pd.NA,
                "mean": pd.NA,
                "q75": pd.NA,
                "max": pd.NA,
                "summary": summary,
            })
            rich_cards.append({
                "column": col,
                "dtype": "categorical",
                "filled": filled,
                "total": total,
                "fill_pct": round((filled / total) * 100.0, 1),
                "n_unique": n_unique,
                "top_items": top_items,
                "summary": summary,
            })

    cols = [
        "project_id", "column", "dtype", "filled", "total", "missing_pct",
        "n_unique", "min", "q25", "median", "mean", "q75", "max", "summary",
    ]
    return pd.DataFrame(flat_rows, columns=cols), rich_cards


def compute_batch_column_stats(
    project_results: List[Dict],
    priority_cols: Sequence[str] = (),
) -> Tuple[pd.DataFrame, Dict[str, List[Dict]]]:
    frames: List[pd.DataFrame] = []
    cards_by_project: Dict[str, List[Dict]] = {}
    for res in project_results:
        pid = res["project_id"]
        sdf, cards = compute_project_column_stats(res["harm_df"], pid, priority_cols=priority_cols)
        if not sdf.empty:
            frames.append(sdf)
        cards_by_project[pid] = cards

    if frames:
        return pd.concat(frames, ignore_index=True), cards_by_project
    cols = [
        "project_id", "column", "dtype", "filled", "total", "missing_pct",
        "n_unique", "min", "q25", "median", "mean", "q75", "max", "summary",
    ]
    return pd.DataFrame(columns=cols), cards_by_project
