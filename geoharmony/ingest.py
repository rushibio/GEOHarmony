import csv
import gzip
import io
import json
import os
import re
import tarfile
import warnings
import zipfile
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import GEOparse
import pandas as pd
import requests

from .config import MAX_SUPP_FILE_MB, MATRIX_NAME_HINTS, MISSING_TOKENS, SKIP_EXTENSIONS


def clean_missing(val):
    if pd.isna(val):
        return pd.NA
    s = str(val).strip()
    if s.lower() in MISSING_TOKENS:
        return pd.NA
    return s


def clean_df_missing(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].map(clean_missing)
    return out


def normalize_id(val: str) -> str:
    if pd.isna(val):
        return ""
    return re.sub(r"[^a-z0-9]+", "", str(val).strip().lower())


def strip_sample_suffix(val: str) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    s = re.sub(
        r"([_\-\s](tumor|normal|primary|met|metastasis|liver|colon|pre|post|baseline|rep\d+|t\d+|n\d+|t|n)|-\d{2}[a-z]?)$",
        "",
        s,
        flags=re.IGNORECASE,
    )
    return normalize_id(s)


def fetch_gse_record(gse_id: str, raw_dir: str = "geoharmony_raw"):
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=pd.errors.DtypeWarning)
        return GEOparse.get_GEO(geo=gse_id, destdir=raw_dir, silent=True)


def _split_packed_kv(item: str) -> List[Tuple[str, str]]:
    kv_pattern = r"(?:^|;\s*)[A-Za-z0-9_.\-\s/()]{1,45}\s*:"
    if len(re.findall(kv_pattern, item)) >= 2:
        parts = [p.strip() for p in item.split(";") if p.strip()]
    else:
        parts = [item.strip()]

    pairs = []
    for part in parts:
        if ":" in part:
            k, v = part.split(":", 1)
            k = k.strip().lower()
            v = v.strip()
            if k:
                pairs.append((k, v))
        elif part:
            pairs.append(("", part))
    return pairs


def extract_layout_a_and_links(gse) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    gse_id = gse.name
    meta = gse.metadata
    study_info = {
        "dataset_id": gse_id,
        "source_type": "GEO",
        "title": " ".join(meta.get("title", [])),
        "summary": " ".join(meta.get("summary", []))[:1200],
        "pubmed_id": "; ".join(meta.get("pubmed_id", [])),
        "supplementary_files": meta.get("supplementary_file", []),
    }

    clin_rows = []
    link_rows = []

    for gsm_id, gsm in gse.gsms.items():
        gm = gsm.metadata
        title = " ".join(gm.get("title", [])).strip()
        source_name = " ".join(gm.get("source_name_ch1", [])).strip()
        platform = "; ".join(gm.get("platform_id", [])).strip()

        row = {
            "dataset_id": gse_id,
            "sample_id": gsm_id,
            "_geo_title": title,
            "source_name_ch1": source_name,
            "platform": platform,
            "_geo_description": " | ".join(gm.get("description", [])).strip(),
            "source_file": f"{gse_id}_series_matrix",
        }

        for ch_key in ("characteristics_ch1", "characteristics_ch2"):
            unlabeled_idx = 1
            for item in gm.get(ch_key, []):
                for k, v in _split_packed_kv(item):
                    if k:
                        if k in row and row[k] != v:
                            row[k] = f"{row[k]}; {v}"
                        else:
                            row[k] = v
                    else:
                        row[f"{ch_key}_note_{unlabeled_idx}"] = v
                        unlabeled_idx += 1

        for extra_k in ("molecule_ch1", "treatment_protocol_ch1"):
            vals = gm.get(extra_k, [])
            if vals:
                row[extra_k] = " | ".join(vals).strip()

        clin_rows.append(row)

        supp_urls = []
        for k, v in gm.items():
            if k.startswith("supplementary_file"):
                for u in v:
                    if u and u.strip().lower() != "none":
                        supp_urls.append(u.strip())

        sra_urls = [r.strip() for r in gm.get("relation", []) if "sra" in r.lower()]
        biosample_urls = [r.strip() for r in gm.get("relation", []) if "biosample" in r.lower()]

        link_rows.append({
            "dataset_id": gse_id,
            "sample_id": gsm_id,
            "sample_title": title,
            "platform": platform,
            "sra_links": " | ".join(sra_urls),
            "biosample_links": " | ".join(biosample_urls),
            "supplementary_file_urls": " | ".join(supp_urls),
            "pubmed_id": study_info["pubmed_id"],
        })

    return clean_df_missing(pd.DataFrame(clin_rows)), pd.DataFrame(link_rows), study_info


def _ftp_to_https(url: str) -> str:
    return url.replace("ftp://ftp.ncbi.nlm.nih.gov", "https://ftp.ncbi.nlm.nih.gov", 1)


def _should_skip_url(url: str) -> Tuple[bool, str]:
    fname = os.path.basename(urlparse(url).path).lower()
    if not fname or fname == "none":
        return True, "empty url"
    base = re.sub(r"\.(gz|bz2|zip)$", "", fname)
    if any(fname.endswith(ext) or base.endswith(ext) for ext in SKIP_EXTENSIONS):
        return True, f"raw genomic extension ({fname})"
    if any(hint in fname for hint in MATRIX_NAME_HINTS) and not any(
        clin_hint in fname for clin_hint in ("clin", "meta", "pheno", "patient", "sample", "surv", "cohort", "annot")
    ):
        return True, f"likely expression/count matrix by name ({fname})"
    return False, ""


def _stream_peek_lines(url: str, max_bytes: int = 65536) -> str:
    """
    Fast 64KB Range peek: reads the first 5 lines of remote .gz or text files
    without downloading the full archive.
    """
    try:
        r = requests.get(url, headers={"Range": f"bytes=0-{max_bytes - 1}"}, timeout=15)
        if r.status_code not in (200, 206) or not r.content:
            return ""
        chunk = r.content
        if chunk.startswith(b"\x1f\x8b"):
            # Streaming gzip decompression tolerates truncated Range chunks
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            try:
                text_bytes = decomp.decompress(chunk)
            except Exception:
                text_bytes = b""
        elif chunk.startswith((b"PK\x03\x04", b"\xd0\xcf\x11\xe0")):
            return "[binary Excel/zip archive]"
        else:
            text_bytes = chunk
        lines = text_bytes.decode("utf-8", errors="replace").splitlines()[:6]
        return "\n".join(ln[:220] for ln in lines)
    except Exception:
        return ""


def _llm_triage_supplementary_files(
    candidates_meta: List[Dict], study_title: str, llm_fn=None
) -> Dict[str, str]:
    """
    Optional tiny single-shot LLM gate over (filename, size_mb, 5-line preview).
    Returns {filename: 'KEEP' | 'SKIP'}. Never crashes if LLM is off or busy.
    """
    if not llm_fn or not candidates_meta:
        return {c["file"]: "KEEP" for c in candidates_meta}
    try:
        return llm_fn(candidates_meta, study_title)
    except Exception:
        return {c["file"]: "KEEP" for c in candidates_meta}


def _sniff_file_type(raw_bytes: bytes) -> str:
    if raw_bytes.startswith(b"\x1f\x8b"):
        return "gz"
    if raw_bytes.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                if any(n.startswith("xl/") for n in zf.namelist()):
                    return "xlsx"
            return "zip"
        except Exception:
            return "zip"
    if raw_bytes.startswith(b"\xd0\xcf\x11\xe0"):
        return "xls"
    if len(raw_bytes) > 265 and raw_bytes[257:262] == b"ustar":
        return "tar"
    return "text"


def _detect_header_and_read_text(raw_bytes: bytes) -> pd.DataFrame:
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith(("#", "!"))]
    if len(lines) < 2:
        return pd.DataFrame()

    sample_block = "\n".join(lines[:30])
    try:
        sep = csv.Sniffer().sniff(sample_block, delimiters="\t,;|").delimiter
    except Exception:
        ref = lines[min(5, len(lines) - 1)]
        sep = "\t" if ref.count("\t") >= ref.count(",") else ","

    widths = [len(ln.split(sep)) for ln in lines[:25]]
    modal_w = max(set(widths), key=widths.count)
    if modal_w < 2:
        return pd.DataFrame()

    header_idx = next((i for i, w in enumerate(widths) if w == modal_w), 0)
    return pd.read_csv(io.StringIO("\n".join(lines[header_idx:])), sep=sep, low_memory=False)


def _maybe_transpose_clinical_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or df.shape[0] > 120 or df.shape[1] < 4:
        return df
    cols_str = [str(c).strip() for c in df.columns[1:]]
    gsm_col_hits = sum(bool(re.match(r"^GSM\d+$", c, re.IGNORECASE)) for c in cols_str)
    if gsm_col_hits / max(1, len(cols_str)) >= 0.5:
        t = df.set_index(df.columns[0]).T.reset_index()
        return t.rename(columns={"index": "sample_id"})
    return df


def _looks_like_expression_matrix(df: pd.DataFrame) -> Tuple[bool, str]:
    if df.empty or df.shape[1] < 2:
        return True, "empty or single-column"
    if df.shape[1] > 150:
        num_cols = sum(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns[1:50])
        if num_cols / min(49, df.shape[1] - 1) > 0.85:
            return True, f"wide numeric matrix ({df.shape[0]}x{df.shape[1]})"

    first_vals = df.iloc[:30, 0].dropna().astype(str).tolist()
    if first_vals:
        gene_hits = sum(
            bool(re.match(r"^(ENSG\d+|ENST\d+|cg\d{6,}|ILMN_\d+|NM_\d+|A_\d+_P\d+)", v))
            for v in first_vals
        )
        if gene_hits / len(first_vals) > 0.5:
            return True, "gene/probe IDs in first column"
    return False, ""


def _parse_bytes_to_tables(raw_bytes: bytes, source_label: str) -> List[Tuple[str, pd.DataFrame]]:
    ftype = _sniff_file_type(raw_bytes)
    tables = []

    if ftype == "gz":
        try:
            return _parse_bytes_to_tables(gzip.decompress(raw_bytes), source_label)
        except Exception:
            return []

    if ftype == "zip":
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                for name in zf.namelist():
                    if name.endswith("/") or name.startswith("__MACOSX"):
                        continue
                    skip, _ = _should_skip_url(name)
                    if skip or zf.getinfo(name).file_size > MAX_SUPP_FILE_MB * 1024 * 1024:
                        continue
                    tables.extend(_parse_bytes_to_tables(zf.read(name), f"{source_label}::{name}"))
        except Exception:
            return []
        return tables

    if ftype == "tar":
        try:
            with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile() or member.size > MAX_SUPP_FILE_MB * 1024 * 1024:
                        continue
                    skip, _ = _should_skip_url(member.name)
                    if skip:
                        continue
                    fobj = tf.extractfile(member)
                    if fobj:
                        tables.extend(_parse_bytes_to_tables(fobj.read(), f"{source_label}::{member.name}"))
        except Exception:
            return []
        return tables

    if ftype in ("xlsx", "xls"):
        try:
            xls = pd.ExcelFile(io.BytesIO(raw_bytes))
            for sheet in xls.sheet_names:
                df = _maybe_transpose_clinical_table(xls.parse(sheet))
                is_mat, _ = _looks_like_expression_matrix(df)
                if not is_mat:
                    tables.append((f"{source_label}::sheet={sheet}", clean_df_missing(df)))
        except Exception:
            return []
        return tables

    try:
        df = _maybe_transpose_clinical_table(_detect_header_and_read_text(raw_bytes))
        is_mat, _ = _looks_like_expression_matrix(df)
        if not is_mat:
            tables.append((source_label, clean_df_missing(df)))
    except Exception:
        pass
    return tables


def fetch_layout_b_tables(
    study_info: Dict, local_supp_root: str = "local_supplements", llm_triage_fn=None
) -> Tuple[List[Tuple[str, pd.DataFrame]], List[Dict]]:
    candidates = []
    triage_notes = []
    to_peek = []

    for raw_url in study_info.get("supplementary_files", []):
        url = _ftp_to_https(raw_url.strip())
        skip, reason = _should_skip_url(url)
        fname = os.path.basename(urlparse(url).path)
        if skip:
            triage_notes.append({"file": fname, "action": "skipped", "reason": reason})
            continue
        try:
            head = requests.head(url, timeout=15, allow_redirects=True)
            size_mb = int(head.headers.get("Content-Length", 0)) / (1024 * 1024)
            if size_mb > MAX_SUPP_FILE_MB:
                triage_notes.append({"file": fname, "action": "skipped", "reason": f"too large ({size_mb:.1f} MB)"})
                continue
            preview = _stream_peek_lines(url)
            to_peek.append({"file": fname, "url": url, "size_mb": round(size_mb, 2), "preview": preview})
        except Exception as e:
            triage_notes.append({"file": fname, "action": "error", "reason": str(e)[:120]})

    # Single-shot LLM triage gate on file names + 64KB streamed previews
    llm_decisions = _llm_triage_supplementary_files(to_peek, study_info.get("title", ""), llm_fn=llm_triage_fn)

    for item in to_peek:
        fname = item["file"]
        if llm_decisions.get(fname, "KEEP") == "SKIP":
            triage_notes.append({"file": fname, "action": "skipped", "reason": "LLM peek triage rejected non-clinical file"})
            continue
        try:
            resp = requests.get(item["url"], timeout=45)
            resp.raise_for_status()
            parsed = _parse_bytes_to_tables(resp.content, fname)
            if parsed:
                candidates.extend(parsed)
                triage_notes.append({"file": fname, "action": "parsed", "reason": f"{len(parsed)} candidate table(s)"})
            else:
                triage_notes.append({"file": fname, "action": "rejected", "reason": "expression matrix or unreadable"})
        except Exception as e:
            triage_notes.append({"file": fname, "action": "error", "reason": str(e)[:120]})

    local_dir = Path(local_supp_root) / study_info["dataset_id"]
    if local_dir.exists() and local_dir.is_dir():
        for fpath in sorted(local_dir.iterdir()):
            if not fpath.is_file():
                continue
            parsed = _parse_bytes_to_tables(fpath.read_bytes(), f"local::{fpath.name}")
            if parsed:
                candidates.extend(parsed)
                triage_notes.append({"file": f"local::{fpath.name}", "action": "parsed", "reason": f"{len(parsed)} local table(s)"})

    return candidates, triage_notes


def _collapse_multirow_to_sample_level(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """
    For scRNA-seq / cell-level tables (e.g., 49,859 cells -> 23 samples),
    groups by id_col and retains ONLY columns that are sample-constant (>=95% dominant
    or 1 unique non-null value per sample), dropping barcode/cell-level noise.
    """
    work = df.dropna(subset=[id_col]).copy()
    grouped = work.groupby(id_col, sort=False)

    keep_cols = [id_col]
    for col in work.columns:
        if col == id_col or str(col).lower().startswith("unnamed"):
            continue
        nunique_per_sample = grouped[col].nunique(dropna=True)
        non_empty_groups = nunique_per_sample[nunique_per_sample > 0]
        if non_empty_groups.empty:
            continue
        # Sample-level clinical attribute: constant (1 unique value) within >= 90% of samples
        if (non_empty_groups == 1).mean() >= 0.90:
            keep_cols.append(col)

    if len(keep_cols) <= 1:
        return pd.DataFrame()

    collapsed = grouped[keep_cols[1:]].agg(
        lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else pd.NA
    ).reset_index()
    return collapsed


def _find_sample_id_col_in_multirow(df: pd.DataFrame) -> Optional[str]:
    """Heuristic to find the sample/patient grouping column inside an unjoined multi-row supplement."""
    id_hints = ("sample", "patient", "subject", "case", "donor", "orig.ident", "gsm", "id")
    n_rows = len(df)
    for col in df.columns[:12]:
        cname = str(col).strip().lower()
        if cname.startswith("unnamed"):
            continue
        nunq = df[col].nunique(dropna=True)
        if 2 <= nunq <= max(200, n_rows // 10) and any(h in cname for h in id_hints):
            return col
    return None


def _best_id_match(merged: pd.DataFrame, df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], float, Optional[Dict[str, str]]]:
    """Searches sample_id, _geo_title, _geo_description, and characteristics columns for ID overlap."""
    candidate_left_cols = [c for c in ("sample_id", "_geo_title", "_geo_description") if c in merged.columns]
    # Also include any characteristic column with high uniqueness (potential sample/patient code)
    for c in merged.columns:
        if c not in candidate_left_cols and c not in ("dataset_id", "platform", "source_file"):
            if merged[c].nunique(dropna=True) >= max(2, int(len(merged) * 0.5)):
                candidate_left_cols.append(c)

    best_col, best_mode, best_score, token_map = None, None, 0.0, None

    for lcol in candidate_left_cols:
        l_norm_set = set(merged[lcol].dropna().map(normalize_id)) - {""}
        l_pt_set = set(merged[lcol].dropna().map(strip_sample_suffix)) - {""}
        if not l_norm_set:
            continue

        for rcol in df.columns[:12]:
            if str(rcol).lower().startswith("unnamed"):
                continue
            r_norm_set = set(df[rcol].dropna().map(normalize_id)) - {""}
            if not r_norm_set or len(r_norm_set) > max(5000, len(merged) * 10):
                continue

            exact_ov = len(r_norm_set & l_norm_set) / max(1, min(len(r_norm_set), len(l_norm_set)))
            r_pt_set = set(df[rcol].dropna().map(strip_sample_suffix)) - {""}
            pt_ov = len(r_pt_set & l_pt_set) / max(1, min(len(r_pt_set), len(l_pt_set)))

            for mode, sc in ((f"exact::{lcol}", exact_ov), (f"stripped::{lcol}", pt_ov)):
                if sc > best_score:
                    best_col, best_mode, best_score, token_map = rcol, mode, sc, None

            # Substring token match (e.g. 'B_cac10' embedded inside _geo_description or _geo_title)
            if best_score < 0.65 and len(r_norm_set) <= len(merged) * 3:
                tmap = {}
                for rv in r_norm_set:
                    if len(rv) < 4:
                        continue
                    hits = [lv for lv in l_norm_set if rv in lv or lv in rv]
                    if len(hits) == 1:
                        tmap[rv] = hits[0]
                tok_ov = len(tmap) / max(1, min(len(r_norm_set), len(l_norm_set)))
                if tok_ov > best_score:
                    best_col, best_mode, best_score, token_map = rcol, f"substring::{lcol}", tok_ov, tmap

    return best_col, best_mode, best_score, token_map


def club_split_tables(
    layout_a_df: pd.DataFrame,
    supp_tables: List[Tuple[str, pd.DataFrame]],
    min_overlap: float = 0.65,
) -> Tuple[pd.DataFrame, List[Dict], List[Tuple[str, pd.DataFrame]]]:
    """Returns (merged_df, review_items, unjoined_collapsed_tables)."""
    merged = layout_a_df.copy()
    review_items = []
    unjoined_tables: List[Tuple[str, pd.DataFrame]] = []

    for src_name, raw_df in supp_tables:
        df = raw_df
        best_col, best_mode, best_score, token_map = _best_id_match(merged, df)
        is_multirow = len(df) > max(len(merged) * 2, 100)

        if best_score < min_overlap or best_col is None:
            # Do NOT discard clinical metadata: collapse multi-row table and preserve as separate workbook tab
            saved_df = df
            extra_note = ""
            if is_multirow:
                guess_col = _find_sample_id_col_in_multirow(df)
                if guess_col:
                    collapsed = _collapse_multirow_to_sample_level(df, guess_col)
                    if not collapsed.empty:
                        saved_df = collapsed
                        extra_note = f" Collapsed {len(df)} -> {len(collapsed)} rows by '{guess_col}' and saved to Unjoined_Supplements tab."
                        print(f"  [Unjoined but preserved] {src_name}: collapsed {len(df)} -> {len(collapsed)} rows ({list(collapsed.columns)})")
            if len(saved_df) <= 5000:
                unjoined_tables.append((src_name, saved_df))

            review_items.append({
                "dataset_id": merged["dataset_id"].iloc[0],
                "source_file": src_name,
                "issue_type": "unjoined_supplementary_table",
                "raw_column": str(best_col),
                "details": f"Best ID overlap was {best_score:.0%} via {best_mode}; skipped auto-merge.{extra_note}",
            })
            continue

        if is_multirow:
            collapsed = _collapse_multirow_to_sample_level(df, best_col)
            if collapsed.empty:
                review_items.append({
                    "dataset_id": merged["dataset_id"].iloc[0],
                    "source_file": src_name,
                    "issue_type": "multirow_no_sample_constant_cols",
                    "raw_column": str(best_col),
                    "details": f"Collapsed {len(df)} rows by '{best_col}' but found no sample-constant clinical columns.",
                })
                continue
            print(f"  Collapsed multi-row supplement ({len(df)} -> {len(collapsed)} samples, kept {list(collapsed.columns[1:])})")
            df = collapsed
            src_name = f"{src_name} [collapsed_from_{len(raw_df)}_rows]"

        match_kind, lcol = best_mode.split("::", 1)
        right = df.copy()
        if match_kind == "exact":
            left_key = merged[lcol].map(normalize_id)
            right["_join_key"] = right[best_col].map(normalize_id)
        elif match_kind == "substring" and token_map:
            left_key = merged[lcol].map(normalize_id)
            right["_join_key"] = right[best_col].map(lambda x: token_map.get(normalize_id(x), ""))
        else:
            left_key = merged[lcol].map(strip_sample_suffix)
            right["_join_key"] = right[best_col].map(strip_sample_suffix)

        right = right[right["_join_key"] != ""].drop_duplicates(subset=["_join_key"])
        rename_map = {c: f"{c}__supp" for c in right.columns if c in merged.columns and c != "_join_key"}
        right = right.rename(columns=rename_map)

        merged["_join_key"] = left_key
        merged = merged.merge(right, on="_join_key", how="left").drop(columns=["_join_key"])
        merged["source_file"] = merged["source_file"].astype(str) + f" | {src_name}"

    return merged, review_items, unjoined_tables
