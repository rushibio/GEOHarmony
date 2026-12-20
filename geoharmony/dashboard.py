import base64
import html
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

MAX_INLINE_XLSX_BYTES = 5 * 1024 * 1024  # 5 MB total limit for self-contained Blob downloads

SURVIVAL_PAIRS = [
    ("Overall Survival (OS)", "os_months", "os_status"),
    ("Disease-Specific Survival (DSS)", "dss_months", "dss_status"),
    ("Progression-Free Survival (PFS)", "pfs_months", "pfs_status"),
    ("Disease-Free Survival (DFS)", "dfs_months", "dfs_status"),
    ("Recurrence-Free Survival (RFS)", "rfs_months", "rfs_status"),
]
SURVIVAL_COLS = {c for _, t, s in SURVIVAL_PAIRS for c in (t, s)}
KEY_VISUAL_COLS = ["age", "sex", "stage", "msi_status", "tmb_value"]
CORE_CLINICAL_ORDER = {
    "disease", "tissue", "sample_type", "age", "sex", "stage", "grade",
    "histology", "treatment", "treatment_response", "outcome",
    "msi_status", "tmb_value", "pd_l1_status", "hrd_status", "mrd_status", "ctdna_status",
}


def _esc(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return html.escape(str(val))


def _badge_class(status: str) -> str:
    s = str(status or "").upper()
    if s in ("AVAILABLE", "RECOGNISED"):
        return "badge-green"
    if s in ("RESTRICTED", "POSSIBLE MATCH"):
        return "badge-amber"
    if s in ("FETCH_FAILED",):
        return "badge-red"
    return "badge-gray"


def _repo_class(src: str) -> str:
    s = str(src or "").lower()
    if "cbio" in s:
        return "repo-cbio"
    if "sra" in s or "ena" in s:
        return "repo-sra"
    return "repo-geo"


def _render_value_chips(sample_vals: str) -> str:
    raw = str(sample_vals or "").strip()
    if not raw or raw == "-":
        return '<span class="muted">—</span>'
    parts = [p.strip() for p in raw.split(";") if p.strip()]
    if not parts:
        return '<span class="muted">—</span>'
    chips = "".join(
        f'<span class="val-chip" title="{_esc(p)}">{_esc(p[:36])}{"…" if len(p) > 36 else ""}</span>'
        for p in parts[:4]
    )
    if len(parts) > 4 or any(len(p) > 36 for p in parts):
        return (
            f'<div class="val-chips">{chips}</div>'
            f'<details class="inline-det"><summary>all values</summary>'
            f'<div class="det-body">{_esc("; ".join(parts))}</div></details>'
        )
    return f'<div class="val-chips">{chips}</div>'


def _render_key_visual_card(card: Dict, is_custom: bool = False) -> str:
    col_name = _esc(card["column"])
    filled = card["filled"]
    total = card["total"]
    fill_pct = card["fill_pct"]
    dtype = card["dtype"]
    tag = '<span class="tag-custom">custom</span>' if is_custom else ""

    if dtype == "numeric":
        vmin, q25, med, q75, vmax = card["min"], card["q25"], card["median"], card["q75"], card["max"]
        span = max(vmax - vmin, 1e-9)
        iqr_left = max(0.0, min(100.0, ((q25 - vmin) / span) * 100.0))
        iqr_width = max(2.0, min(100.0 - iqr_left, ((q75 - q25) / span) * 100.0))
        med_pos = max(0.0, min(99.0, ((med - vmin) / span) * 100.0))
        body = f"""
        <div class="num-kpi">
          <div><span>Median</span><strong>{med}</strong></div>
          <div><span>Mean</span><strong>{card['mean']}</strong></div>
          <div><span>IQR</span><strong>{q25} – {q75}</strong></div>
          <div><span>Range</span><strong>{vmin} – {vmax}</strong></div>
        </div>
        <div class="range-track" title="Min {vmin} | Q25 {q25} | Median {med} | Q75 {q75} | Max {vmax}">
          <div class="range-iqr" style="left:{iqr_left:.1f}%;width:{iqr_width:.1f}%;"></div>
          <div class="range-med" style="left:{med_pos:.1f}%;"></div>
        </div>
        <div class="range-ends"><span>{vmin}</span><span>{vmax}</span></div>
        """
    else:
        items = card.get("top_items", [])
        # Distinct 2-segment split bar for binary fields (e.g. sex, msi_status, kras_mutation)
        if len(items) == 2 and card.get("n_unique", 0) == 2:
            a, b = items[0], items[1]
            wa = max(3.0, min(97.0, float(a["pct"])))
            wb = max(3.0, 100.0 - wa)
            body = f"""
            <div class="split-bar">
              <div class="split-a" style="width:{wa:.1f}%;" title="{_esc(a['label'])}: {a['count']} ({a['pct']}%)"></div>
              <div class="split-b" style="width:{wb:.1f}%;" title="{_esc(b['label'])}: {b['count']} ({b['pct']}%)"></div>
            </div>
            <div class="split-legend">
              <div class="leg-item"><span class="dot dot-a"></span><strong>{_esc(a['label'])}</strong> <span>{a['count']} ({a['pct']}%)</span></div>
              <div class="leg-item"><span class="dot dot-b"></span><strong>{_esc(b['label'])}</strong> <span>{b['count']} ({b['pct']}%)</span></div>
            </div>
            """
        else:
            palette = ["bar-c0", "bar-c1", "bar-c2", "bar-c3", "bar-c4", "bar-c5"]
            bars = []
            for idx, it in enumerate(items):
                w = max(2.0, min(100.0, float(it["pct"])))
                bcls = palette[idx % len(palette)]
                bars.append(f"""
                <div class="cat-row">
                  <div class="cat-meta">
                    <span class="cat-label" title="{_esc(it['label'])}">{_esc(it['label'])}</span>
                    <span class="cat-val">{it['count']} ({it['pct']}%)</span>
                  </div>
                  <div class="bar-bg"><div class="bar-fill {bcls}" style="width:{w:.1f}%;"></div></div>
                </div>
                """)
            body = "".join(bars)

    return f"""
    <div class="stat-card">
      <div class="stat-head">
        <span class="stat-col">{col_name} {tag}</span>
        <span class="stat-meta">{filled}/{total} ({fill_pct}%)</span>
      </div>
      {body}
    </div>
    """


def _render_survival_table(cards_by_col: Dict[str, Dict]) -> str:
    rows = []
    for label, t_col, s_col in SURVIVAL_PAIRS:
        tc = cards_by_col.get(t_col)
        sc = cards_by_col.get(s_col)
        if not tc and not sc:
            continue
        filled_txt = f"{tc['filled']}/{tc['total']} ({tc['fill_pct']}%)" if tc else f"{sc['filled']}/{sc['total']} ({sc['fill_pct']}%)"
        med_txt = str(tc["median"]) if tc and tc["dtype"] == "numeric" else "—"
        iqr_txt = f"{tc['q25']} – {tc['q75']}" if tc and tc["dtype"] == "numeric" else "—"
        rng_txt = f"{tc['min']} – {tc['max']}" if tc and tc["dtype"] == "numeric" else "—"
        if sc:
            ev_chips = "".join(
                f'<span class="val-chip">{_esc(it["label"])}: <strong>{it["count"]}</strong> ({it["pct"]}%)</span>'
                for it in sc.get("top_items", [])[:3]
            )
            ev_html = f'<div class="val-chips">{ev_chips}</div>'
        else:
            ev_html = '<span class="muted">—</span>'
        rows.append(f"""
        <tr>
          <td><strong>{_esc(label)}</strong></td>
          <td>{filled_txt}</td>
          <td><strong>{med_txt}</strong></td>
          <td>{iqr_txt}</td>
          <td>{rng_txt}</td>
          <td>{ev_html}</td>
        </tr>
        """)
    if not rows:
        return ""
    return f"""
    <div class="sub-block">
      <h3>Survival Endpoints Summary</h3>
      <div class="table-wrap">
        <table class="clean-tbl">
          <thead>
            <tr><th>Endpoint</th><th>Filled</th><th>Median (mo)</th><th>IQR (mo)</th><th>Range (mo)</th><th>Event Status Breakdown</th></tr>
          </thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
    </div>
    """


def _render_stats_table(cards: List[Dict], title: str, collapsible: bool = False) -> str:
    if not cards:
        return ""
    trs = []
    for c in cards:
        pct = float(c["fill_pct"])
        bar_cls = "cov-bar-hi" if pct >= 80 else ("cov-bar-mid" if pct > 0 else "cov-bar-zero")
        if c["dtype"] == "numeric":
            dist_html = (
                f'Median <strong>{c["median"]}</strong> · '
                f'Mean {c["mean"]} · IQR {c["q25"]}–{c["q75"]} · '
                f'Range {c["min"]}–{c["max"]}'
            )
        else:
            chips = "".join(
                f'<span class="val-chip" title="{_esc(it["label"])}">{_esc(it["label"][:30])}{"…" if len(it["label"]) > 30 else ""}: <strong>{it["count"]}</strong> ({it["pct"]}%)</span>'
                for it in c.get("top_items", [])[:4]
            )
            dist_html = f'<div class="val-chips">{chips}</div>'
        trs.append(f"""
        <tr>
          <td><code class="hdr-code">{_esc(c["column"])}</code></td>
          <td><span class="type-pill">{_esc(c["dtype"])}</span></td>
          <td>
            <div class="cov-cell">
              <div class="cov-track"><div class="{bar_cls}" style="width:{pct:.0f}%;"></div></div>
              <span class="cov-txt">{c["filled"]}/{c["total"]}</span>
            </div>
          </td>
          <td>{c["n_unique"]}</td>
          <td>{dist_html}</td>
        </tr>
        """)

    table_html = f"""
    <div class="table-wrap">
      <table class="clean-tbl">
        <thead>
          <tr><th>Column</th><th>Type</th><th>Completeness</th><th>Unique</th><th>Distribution / Key Statistics</th></tr>
        </thead>
        <tbody>{"".join(trs)}</tbody>
      </table>
    </div>
    """
    if collapsible:
        return f"""
        <details class="more-stats">
          <summary>{_esc(title)} ({len(cards)} columns)</summary>
          {table_html}
        </details>
        """
    return f'<div class="sub-block"><h3>{_esc(title)}</h3>{table_html}</div>'


def _build_embedded_workbooks(project_results: List[Dict]) -> Tuple[str, bool]:
    """
    Embeds dataset-wise .xlsx workbooks as base64 in-page when total size <= 5 MB
    so Download buttons work inside Colab iframes, Jupyter, and offline HTML files.
    """
    files_to_read: List[Tuple[str, Path]] = []
    total_bytes = 0
    for r in project_results:
        wb = r.get("xlsx_path")
        if wb:
            p = Path(wb)
            if p.exists() and p.is_file():
                total_bytes += p.stat().st_size
                files_to_read.append((p.name, p))

    if not files_to_read or total_bytes > MAX_INLINE_XLSX_BYTES:
        return json.dumps({"__EMBEDDED_OK__": False}), False

    payload: Dict[str, object] = {"__EMBEDDED_OK__": True}
    for fname, p in files_to_read:
        payload[fname] = base64.b64encode(p.read_bytes()).decode("ascii")
    return json.dumps(payload), True


DASHBOARD_CSS = """
  :root {
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --border: #e2e8f0; --accent: #0f766e; --accent-soft: #ccfbf1;
    --blue: #1d4ed8; --indigo: #4f46e5; --amber: #b45309; --red: #b91c1c;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 22px; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    font-size: 14px; line-height: 1.45;
  }
  .wrap { max-width: 1320px; margin: 0 auto; }
  header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #fff; padding: 20px 24px; border-radius: 12px; margin-bottom: 18px;
  }
  .hdr-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; }
  header h1 { margin: 0 0 4px; font-size: 21px; letter-spacing: -0.01em; }
  .hdr-sub { color: #cbd5e1; font-size: 12.5px; }
  .save-rep-btn {
    background: rgba(255,255,255,0.14); color: #fff; border: 1px solid rgba(255,255,255,0.28);
    padding: 6px 12px; border-radius: 8px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .save-rep-btn:hover { background: rgba(255,255,255,0.24); }
  .kpi-strip { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 14px; }
  .kpi { background: rgba(255,255,255,0.09); padding: 8px 14px; border-radius: 8px; }
  .kpi span { display: block; font-size: 11px; color: #94a3b8; text-transform: uppercase; }
  .kpi strong { font-size: 16px; color: #fff; }
  .kpi small { display: block; font-size: 11px; color: #cbd5e1; margin-top: 2px; }
  .cv-bar { margin-top: 12px; display: flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: 12px; color: #cbd5e1; }
  .chip { background: #0f766e; color: #fff; padding: 2px 9px; border-radius: 999px; font-weight: 500; }
  .panel {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
  }
  .panel h2 { margin: 0 0 6px; font-size: 16px; color: var(--ink); }
  .panel h3 { margin: 0 0 10px; font-size: 13.5px; color: #1e293b; text-transform: uppercase; letter-spacing: 0.03em; }
  .sub { margin: 0 0 14px; color: var(--muted); font-size: 12.5px; }
  .sub-block { margin-top: 16px; }
  .muted { color: #64748b; font-weight: 500; }
  .study-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 14px; }
  .study-card { border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; background: #fff; }
  .study-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .study-ids { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .study-id, .proj-link { font-weight: 700; color: var(--blue); text-decoration: none; cursor: pointer; }
  .study-id { font-size: 15px; }
  .study-id:hover, .proj-link:hover { text-decoration: underline; }
  .study-links { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .study-links a { font-size: 12px; color: var(--accent); text-decoration: none; font-weight: 600; }
  .dl-btn {
    background: var(--accent); color: #fff !important; padding: 4px 10px; border-radius: 6px;
    font-size: 11.5px; font-weight: 600; text-decoration: none; cursor: pointer; display: inline-block;
  }
  .dl-btn:hover { background: #115e59; }
  .study-title { margin: 8px 0 10px; font-weight: 600; font-size: 13.5px; color: #1e293b; }
  .study-meta-grid {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px 10px;
    border-top: 1px solid #f1f5f9; padding-top: 10px;
  }
  .study-meta-grid span { display: block; font-size: 11px; color: var(--muted); }
  .study-meta-grid strong { font-size: 12.5px; color: var(--ink); }
  .inline-det summary { cursor: pointer; list-style: none; color: var(--ink); font-size: 12.5px; }
  .inline-det summary::-webkit-details-marker { display: none; }
  .inline-det summary::after { content: " ▾"; color: var(--accent); font-size: 11px; }
  .inline-det[open] summary::after { content: " ▴"; }
  .det-body {
    margin-top: 4px; padding: 6px 8px; background: #f8fafc; border: 1px solid var(--border);
    border-radius: 6px; font-size: 11.5px; color: #334155; word-break: break-word;
  }
  .study-alerts { margin-top: 10px; display: flex; flex-wrap: wrap; gap: 6px; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 11px; font-weight: 600; letter-spacing: 0.02em; white-space: nowrap;
  }
  .badge-green { background: #dcfce7; color: #166534; }
  .badge-amber { background: #fef3c7; color: #92400e; }
  .badge-red { background: #fee2e2; color: #991b1b; }
  .badge-gray { background: #f1f5f9; color: #475569; }
  .repo-geo { background: #e0f2fe; color: #075985; }
  .repo-sra { background: #ede9fe; color: #5b21b6; }
  .repo-cbio { background: #fae8ff; color: #86198f; }
  .pill { font-size: 11px; padding: 2px 8px; border-radius: 6px; }
  .pill-info { background: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; }
  .pill-warn { background: #fffbeb; color: #b45309; border: 1px solid #fde68a; }
  .type-pill { background: #f1f5f9; color: #475569; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }
  .tag-custom { background: #ccfbf1; color: #0f766e; padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 700; margin-left: 4px; }
  .disc-controls { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; }
  .filter-btns { display: flex; flex-wrap: wrap; gap: 6px; }
  .fbtn {
    border: 1px solid var(--border); background: #fff; color: #334155;
    padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .fbtn.active, .fbtn:hover { background: var(--accent); color: #fff; border-color: var(--accent); }
  .disc-search { border: 1px solid var(--border); border-radius: 8px; padding: 6px 11px; font-size: 12.5px; min-width: 260px; outline: none; }
  .disc-search:focus { border-color: var(--accent); }
  .hdr-code { background: #f1f5f9; color: #0f172a; padding: 2px 6px; border-radius: 4px; font-size: 12px; white-space: nowrap; }
  .val-chips { display: flex; flex-wrap: wrap; gap: 4px; }
  .val-chip { background: #f8fafc; border: 1px solid #cbd5e1; color: #334155; padding: 1px 6px; border-radius: 5px; font-size: 11.5px; }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }
  th { background: #f8fafc; font-weight: 600; color: #334155; white-space: nowrap; }
  .clean-tbl tbody tr:hover { background: #f8fafc; }
  .cov-meta-row td { background: #f8fafc; }
  .var-custom { font-weight: 700; color: var(--accent); }
  .cov-cell { display: flex; align-items: center; gap: 8px; min-width: 110px; }
  .cov-track { flex: 1; height: 7px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .cov-bar-hi { height: 100%; background: #0f766e; }
  .cov-bar-mid { height: 100%; background: #f59e0b; }
  .cov-bar-zero { height: 100%; background: transparent; }
  .cov-txt { font-size: 11.5px; color: var(--muted); white-space: nowrap; min-width: 52px; text-align: right; }
  code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
  .cohort-tabs { display: flex; flex-wrap: wrap; gap: 8px; border-bottom: 2px solid var(--border); padding-bottom: 10px; margin-bottom: 14px; }
  .ctab {
    border: 1px solid var(--border); background: #f8fafc; color: #334155;
    padding: 7px 13px; border-radius: 8px; font-size: 12.5px; font-weight: 600; cursor: pointer;
  }
  .ctab.active { background: #0f172a; color: #fff; border-color: #0f172a; }
  .ctab:hover:not(.active) { background: #e2e8f0; }
  .cohort-pane { display: none; }
  .cohort-pane.active { display: block; }
  .pane-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; flex-wrap: wrap; margin-bottom: 14px; }
  .pane-head h3 { margin: 0 0 3px; text-transform: none; font-size: 15.5px; color: #0f172a; }
  .stats-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 12px; margin-bottom: 14px; }
  .stat-card { border: 1px solid var(--border); border-radius: 8px; padding: 12px 13px; background: #fcfcfd; }
  .stat-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 9px; }
  .stat-col { font-weight: 700; font-size: 13px; color: #0f172a; word-break: break-word; }
  .stat-meta { font-size: 11px; color: var(--muted); white-space: nowrap; }
  .split-bar { display: flex; height: 12px; border-radius: 999px; overflow: hidden; margin-bottom: 10px; background: #e2e8f0; }
  .split-a { background: #0f766e; height: 100%; }
  .split-b { background: #6366f1; height: 100%; }
  .split-legend { display: flex; flex-direction: column; gap: 5px; font-size: 12px; }
  .leg-item { display: flex; align-items: center; gap: 6px; }
  .leg-item span:last-child { margin-left: auto; color: var(--muted); }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
  .dot-a { background: #0f766e; }
  .dot-b { background: #6366f1; }
  .cat-row { margin-bottom: 6px; }
  .cat-meta { display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 2px; gap: 6px; }
  .cat-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 175px; color: #1e293b; }
  .cat-val { color: var(--muted); white-space: nowrap; }
  .bar-bg { height: 6px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; }
  .bar-c0 { background: #0f766e; }
  .bar-c1 { background: #0284c7; }
  .bar-c2 { background: #4f46e5; }
  .bar-c3 { background: #d97706; }
  .bar-c4 { background: #059669; }
  .bar-c5 { background: #64748b; }
  .num-kpi { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; margin-bottom: 10px; }
  .num-kpi span { display: block; font-size: 10.5px; color: var(--muted); }
  .num-kpi strong { font-size: 12.5px; }
  .range-track { position: relative; height: 8px; background: #e2e8f0; border-radius: 999px; margin: 4px 0; }
  .range-iqr { position: absolute; top: 0; bottom: 0; background: #5eead4; border-radius: 999px; }
  .range-med { position: absolute; top: -3px; width: 3px; height: 14px; background: #0f766e; border-radius: 2px; }
  .range-ends { display: flex; justify-content: space-between; font-size: 10.5px; color: var(--muted); }
  .more-stats { margin-top: 14px; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; background: #fcfcfd; }
  .more-stats summary { cursor: pointer; color: var(--accent); font-weight: 600; font-size: 12.5px; }
  .more-stats[open] summary { margin-bottom: 10px; }
  footer { text-align: center; color: var(--muted); font-size: 12px; margin-top: 12px; }
"""

DASHBOARD_JS = """
  var activeDiscStatus = 'ALL';
  function filterDisc(status, btn) {
    activeDiscStatus = status;
    document.querySelectorAll('.fbtn').forEach(function(b) { b.classList.remove('active'); });
    if (btn) btn.classList.add('active');
    applyDiscFilters();
  }
  function applyDiscFilters() {
    var q = (document.getElementById('discSearch') ? document.getElementById('discSearch').value : '').trim().toLowerCase();
    document.querySelectorAll('#discTable tbody tr.disc-row').forEach(function(tr) {
      var st = tr.getAttribute('data-status') || '';
      var blob = tr.getAttribute('data-search') || '';
      var matchSt = (activeDiscStatus === 'ALL' || st === activeDiscStatus);
      var matchQ = (!q || blob.indexOf(q) !== -1);
      tr.style.display = (matchSt && matchQ) ? '' : 'none';
    });
  }
  function selectCohortTab(pid, scrollToSec) {
    document.querySelectorAll('.ctab').forEach(function(b) {
      b.classList.toggle('active', b.getAttribute('data-pid') === pid);
    });
    document.querySelectorAll('.cohort-pane').forEach(function(p) {
      p.classList.toggle('active', p.getAttribute('data-pid') === pid);
    });
    if (scrollToSec) {
      var sec = document.getElementById('cohort-analysis');
      if (sec) sec.scrollIntoView({behavior: 'smooth', block: 'start'});
    }
    return false;
  }
  function downloadWb(evt, filename) {
    var store = window.__GEOHARMONY_FILES__ || {};
    var b64 = store[filename];
    if (!b64) { return true; }
    if (evt) evt.preventDefault();
    var bin = atob(b64);
    var arr = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) { arr[i] = bin.charCodeAt(i); }
    var blob = new Blob([arr], {type: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'});
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(function() { URL.revokeObjectURL(url); a.remove(); }, 1000);
    return false;
  }
  function saveCurrentReport() {
    var htmlStr = '<!DOCTYPE html>\\n' + document.documentElement.outerHTML;
    var blob = new Blob([htmlStr], {type: 'text/html;charset=utf-8'});
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = 'GEOHarmony_Report.html';
    document.body.appendChild(a);
    a.click();
    setTimeout(function() { URL.revokeObjectURL(url); a.remove(); }, 1000);
  }
"""


def build_html_dashboard(
    summary_df: pd.DataFrame,
    coverage_df: pd.DataFrame,
    discovery_df: pd.DataFrame,
    review_df: pd.DataFrame,
    project_results: List[Dict],
    stats_by_project: Dict[str, List[Dict]],
    out_path: Path,
    custom_vars_requested: Sequence[str] = (),
    runtime_seconds: Optional[float] = None,
    run_timing: Optional[Dict] = None,
) -> Path:
    by_pid = {r["project_id"]: r for r in project_results}
    total_samples = int(summary_df["samples"].sum()) if (not summary_df.empty and "samples" in summary_df.columns) else 0
    repos = sorted(set(summary_df["source_type"].dropna().astype(str))) if (not summary_df.empty and "source_type" in summary_df.columns) else []
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    custom_set = set(custom_vars_requested or ())
    embedded_json, _ = _build_embedded_workbooks(project_results)

    tm = run_timing or {}
    run_mode = str(tm.get("run_mode") or "fresh")
    fresh_n = int(tm.get("fresh_projects", len(summary_df)))
    cached_n = int(tm.get("cached_projects", 0))
    total_s = tm.get("total_seconds", runtime_seconds)
    rep_s = tm.get("report_seconds")

    if run_mode == "cached":
        rt_label = "Cached Report Build"
        rt_val = f"{total_s:.2f}s" if total_s is not None else "-"
        rt_note = f"{cached_n}/{cached_n + fresh_n} from checkpoints"
    elif run_mode == "mixed":
        rt_label = "Mixed Run (Fresh + Cached)"
        rt_val = f"{total_s:.1f}s" if total_s is not None else "-"
        rt_note = f"{fresh_n} fresh, {cached_n} cached"
    else:
        rt_label = "Fresh Ingestion Runtime"
        rt_val = f"{total_s:.1f}s" if total_s is not None else "-"
        rt_note = f"{fresh_n}/{fresh_n + cached_n} fresh" + (f" (report {rep_s:.2f}s)" if rep_s is not None else "")

    # 1. Cohort Overview Cards
    cohort_cards_html = []
    for _, row in summary_df.iterrows():
        pid = str(row["project_id"])
        info = by_pid.get(pid, {}).get("study_info", {})
        title = str(info.get("title") or pid)
        doi = str(row.get("doi") or "").strip()
        pmid = str(info.get("pubmed_id") or "").strip().split(";")[0].strip()
        year = str(row.get("pub_year") or "").strip()
        country = str(row.get("country") or "").strip() or "N/A"
        disease = str(row.get("study_disease") or "").strip() or "Unspecified"
        src = str(row.get("source_type") or "")
        access = str(row.get("data_access_status") or "UNRESOLVED")
        assay_short = str(row.get("assay_or_platform") or "N/A")
        assay_full = str(row.get("assay_details") or assay_short)
        fq_disp = str(row.get("fastq_resolved") or "N/A")
        unjoined = str(row.get("unjoined_supp_cols") or "").strip()
        ev_cnt = int(row.get("event_tables_count") or 0)
        flags = int(row.get("review_flags") or 0)
        wb_fname = str(row.get("workbook_file") or f"{pid}.xlsx")

        if assay_full and assay_full != assay_short:
            assay_html = (
                f'<details class="inline-det"><summary title="{_esc(assay_full)}">'
                f'<strong>{_esc(assay_short)}</strong></summary>'
                f'<div class="det-body">{_esc(assay_full)}</div></details>'
            )
        else:
            assay_html = f"<strong>{_esc(assay_short)}</strong>"

        fq_cls = "muted" if fq_disp.startswith("N/A") else ""
        links_html = []
        if doi:
            href = doi if doi.startswith("http") else f"https://doi.org/{doi}"
            links_html.append(f'<a href="{_esc(href)}" target="_blank">DOI</a>')
        if pmid and pmid.isdigit():
            links_html.append(f'<a href="https://pubmed.ncbi.nlm.nih.gov/{_esc(pmid)}/" target="_blank">PMID {_esc(pmid)}</a>')
        if src == "GEO":
            links_html.append(f'<a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={_esc(pid)}" target="_blank">GEO</a>')
        elif src == "cBioPortal":
            links_html.append(f'<a href="https://www.cbioportal.org/study/summary?id={_esc(pid)}" target="_blank">cBioPortal</a>')
        elif src == "SRA/ENA":
            links_html.append(f'<a href="https://www.ebi.ac.uk/ena/browser/view/{_esc(pid)}" target="_blank">ENA</a>')

        dl_btn = (
            f'<a class="dl-btn" href="{_esc(wb_fname)}" download="{_esc(wb_fname)}" '
            f'onclick="return downloadWb(event, \'{_esc(wb_fname)}\')">↓ {_esc(wb_fname)}</a>'
        )

        extra_alerts = []
        if unjoined:
            extra_alerts.append(f'<span class="pill pill-info">Unjoined supplement preserved ({_esc(unjoined[:65])})</span>')
        if ev_cnt > 0:
            extra_alerts.append(f'<span class="pill pill-info">{ev_cnt} Longitudinal Event table(s)</span>')
        if flags > 0:
            extra_alerts.append(f'<span class="pill pill-warn">{flags} QA flag(s) in Review_Queue</span>')

        cohort_cards_html.append(f"""
        <div class="study-card">
          <div class="study-top">
            <div class="study-ids">
              <a class="study-id" href="#cohort-analysis" onclick="return selectCohortTab('{_esc(pid)}', true)">{_esc(pid)}</a>
              <span class="badge {_repo_class(src)}">{_esc(src)}</span>
              <span class="badge {_badge_class(access)}">{_esc(access)}</span>
            </div>
            <div class="study-links">{' · '.join(links_html)} {dl_btn}</div>
          </div>
          <div class="study-title">{_esc(title)}</div>
          <div class="study-meta-grid">
            <div><span>Disease</span><strong>{_esc(disease)}</strong></div>
            <div><span>Samples / Patients</span><strong>{row['samples']} / {_esc(row['resolved_patients'])}</strong></div>
            <div><span>Year / Country</span><strong>{_esc(year or 'N/A')} · {_esc(country)}</strong></div>
            <div><span>Assay / Platform</span>{assay_html}</div>
            <div><span>Clinical Vars</span><strong>{row['clinical_vars_count']} core / {row['custom_vars_count']} custom</strong></div>
            <div><span>FASTQ Availability</span><strong class="{fq_cls}">{_esc(fq_disp)}</strong></div>
          </div>
          {('<div class="study-alerts">' + ' '.join(extra_alerts) + '</div>') if extra_alerts else ''}
        </div>
        """)

    # 2. Cross-Cohort Variable Availability Table
    proj_ids = [c for c in coverage_df.columns if c != "variable"]
    cov_trs = []
    for _, crow in coverage_df.iterrows():
        vname = str(crow["variable"])
        if vname in ("samples (total)", "resolved_patients"):
            cells = "".join(f'<td><strong>{_esc(crow[p])}</strong></td>' for p in proj_ids)
            cov_trs.append(f'<tr class="cov-meta-row"><td><strong>{_esc(vname)}</strong></td>{cells}</tr>')
            continue

        any_hit = False
        tds = []
        for p in proj_ids:
            val_str = str(crow[p])
            pct = 0.0
            if "/" in val_str:
                a, b = val_str.split("/", 1)
                try:
                    num_a, num_b = int(a.strip()), max(1, int(b.strip()))
                    pct = (num_a / num_b) * 100.0
                    if num_a > 0:
                        any_hit = True
                except ValueError:
                    pass
            cls = "cov-bar-hi" if pct >= 80 else ("cov-bar-mid" if pct > 0 else "cov-bar-zero")
            tds.append(f"""
            <td>
              <div class="cov-cell">
                <div class="cov-track"><div class="{cls}" style="width:{pct:.0f}%;"></div></div>
                <span class="cov-txt">{_esc(val_str)}</span>
              </div>
            </td>
            """)
        if any_hit or "[custom]" in vname:
            v_cls = "var-custom" if "[custom]" in vname else ""
            cov_trs.append(f'<tr><td class="{v_cls}">{_esc(vname)}</td>{"".join(tds)}</tr>')

    cov_headers = "".join(f"<th>{_esc(p)}</th>" for p in proj_ids)

    # 3. Variable Discovery Dictionary
    discovery_section = ""
    if discovery_df is not None and not discovery_df.empty:
        n_rec = int((discovery_df["status"] == "Recognised").sum())
        n_pos = int((discovery_df["status"] == "Possible match").sum())
        n_unr = int((discovery_df["status"] == "Unresolved").sum())
        d_rows = []
        for _, dr in discovery_df.iterrows():
            st = str(dr.get("status") or "Unresolved")
            req_v = str(dr.get("requested_variable") or "")
            proj_v = str(dr.get("project_id") or "")
            raw_h = str(dr.get("raw_header") or "").strip()
            hdr_cell = f'<code class="hdr-code">{_esc(raw_h)}</code>' if raw_h else '<span class="muted">—</span>'
            vals_cell = _render_value_chips(str(dr.get("sample_values") or ""))
            interp = str(dr.get("proposed_interpretation") or "")
            conf = dr.get("confidence", 0.0)
            conf_txt = f" ({float(conf):.2f})" if raw_h and pd.notna(conf) and float(conf) > 0 else ""
            search_blob = f"{req_v} {proj_v} {raw_h} {interp} {st}".lower()
            d_rows.append(f"""
            <tr class="disc-row" data-status="{_esc(st)}" data-search="{_esc(search_blob)}">
              <td><strong>{_esc(req_v)}</strong></td>
              <td><a class="proj-link" href="#cohort-analysis" onclick="return selectCohortTab('{_esc(proj_v)}', true)">{_esc(proj_v)}</a></td>
              <td>{hdr_cell}</td>
              <td>{_esc(dr.get('dtype') or '—')}</td>
              <td>{vals_cell}</td>
              <td>{_esc(interp)}{_esc(conf_txt)}</td>
              <td><span class="badge {_badge_class(st)}">{_esc(st)}</span></td>
            </tr>
            """)
        discovery_section = f"""
        <section class="panel" id="variable-discovery">
          <h2>Researcher Variable Discovery Dictionary</h2>
          <p class="sub">Inspect original headers and representative values for each requested variable. <strong>Possible match</strong> columns remain untouched under their raw headers.</p>
          <div class="disc-controls">
            <div class="filter-btns">
              <button type="button" class="fbtn active" onclick="filterDisc('ALL', this)">All ({len(discovery_df)})</button>
              <button type="button" class="fbtn" onclick="filterDisc('Recognised', this)">Recognised ({n_rec})</button>
              <button type="button" class="fbtn" onclick="filterDisc('Possible match', this)">Possible match ({n_pos})</button>
              <button type="button" class="fbtn" onclick="filterDisc('Unresolved', this)">Unresolved ({n_unr})</button>
            </div>
            <input type="text" id="discSearch" class="disc-search" placeholder="Filter by variable, project, or raw header..." oninput="applyDiscFilters()" />
          </div>
          <div class="table-wrap">
            <table id="discTable" class="clean-tbl">
              <thead>
                <tr>
                  <th>Requested Variable</th><th>Project</th><th>Original Header</th>
                  <th>Type</th><th>Representative Values</th><th>Interpretation</th><th>Status</th>
                </tr>
              </thead>
              <tbody>{"".join(d_rows)}</tbody>
            </table>
          </div>
        </section>
        """

    # 4. Structured Tabbed Cohort Analysis (Visual Highlights + Survival Table + Clinical Table + Collapsible Raw Table)
    tab_buttons = []
    tab_panes = []
    for idx, res in enumerate(project_results):
        pid = res["project_id"]
        info = res["study_info"]
        n_samp = len(res["harm_df"]) if "harm_df" in res else ""
        cards = stats_by_project.get(pid, [])
        cards_by_col = {c["column"]: c for c in cards}
        active_cls = "active" if idx == 0 else ""
        wb_fname = f"{pid}.xlsx"

        tab_buttons.append(
            f'<button type="button" class="ctab {active_cls}" data-pid="{_esc(pid)}" '
            f'onclick="selectCohortTab(\'{_esc(pid)}\', false)">{_esc(pid)}'
            f'{f" ({n_samp})" if n_samp != "" else ""}</button>'
        )

        # Partition columns cleanly:
        # (a) Key Visual Highlights (up to 6: age, sex, stage, msi_status, tmb_value + populated custom vars)
        visual_order = KEY_VISUAL_COLS + [v for v in custom_vars_requested if v not in KEY_VISUAL_COLS and v not in SURVIVAL_COLS]
        visual_cards = []
        used_cols = set(SURVIVAL_COLS)
        for vcol in visual_order:
            if vcol in cards_by_col and len(visual_cards) < 6:
                visual_cards.append(_render_key_visual_card(cards_by_col[vcol], is_custom=(vcol in custom_set)))
                used_cols.add(vcol)

        # (b) Dedicated Survival Endpoints Table
        surv_html = _render_survival_table(cards_by_col)

        # (c) Remaining Core Clinical Columns -> clean structured table
        core_table_cards = [c for c in cards if c["column"] not in used_cols and c["column"] in CORE_CLINICAL_ORDER]
        for c in core_table_cards:
            used_cols.add(c["column"])

        # (d) Remaining Extra / Raw Dataset Columns -> collapsible clean table
        extra_table_cards = [c for c in cards if c["column"] not in used_cols]

        dl_btn_pane = (
            f'<a class="dl-btn" href="{_esc(wb_fname)}" download="{_esc(wb_fname)}" '
            f'onclick="return downloadWb(event, \'{_esc(wb_fname)}\')">↓ Download {_esc(wb_fname)}</a>'
        )

        visuals_block = (
            f'<div class="sub-block"><h3>Key Clinical Highlights</h3><div class="stats-grid">{"".join(visual_cards)}</div></div>'
            if visual_cards else ""
        )
        core_tbl_html = _render_stats_table(core_table_cards, "Clinical & Specimen Variables (Tabular Summary)", collapsible=False)
        extra_tbl_html = _render_stats_table(extra_table_cards, "Show additional dataset-specific raw columns", collapsible=True)

        tab_panes.append(f"""
        <div class="cohort-pane {active_cls}" data-pid="{_esc(pid)}">
          <div class="pane-head">
            <div>
              <h3>{_esc(pid)} — Structured Cohort Profile</h3>
              <div class="sub" style="margin-bottom:0;">{_esc(info.get('title') or '')[:140]}</div>
            </div>
            {dl_btn_pane}
          </div>
          {visuals_block}
          {surv_html}
          {core_tbl_html}
          {extra_tbl_html}
        </div>
        """)

    cohort_analysis_section = f"""
    <section class="panel" id="cohort-analysis">
      <h2>Cohort Analysis & Key Column Statistics</h2>
      <p class="sub">Switch cohorts using the tabs below. Key demographics and biomarkers appear as compact visuals; survival endpoints and detailed clinical fields are organized in structured tables.</p>
      <div class="cohort-tabs">{"".join(tab_buttons)}</div>
      {"".join(tab_panes) or '<p class="sub">No cohorts available.</p>'}
    </section>
    """

    # 5. Review Queue
    review_section = ""
    if review_df is not None and not review_df.empty:
        r_rows = []
        for _, rr in review_df.iterrows():
            r_rows.append(f"""
            <tr>
              <td><strong>{_esc(rr.get('dataset_id'))}</strong></td>
              <td><code>{_esc(rr.get('issue_type'))}</code></td>
              <td><code>{_esc(rr.get('raw_column') or '-')}</code></td>
              <td>{_esc(rr.get('details'))}</td>
            </tr>
            """)
        review_section = f"""
        <section class="panel">
          <h2>Quality Control & Review Queue ({len(review_df)})</h2>
          <div class="table-wrap">
            <table class="clean-tbl">
              <thead><tr><th>Project</th><th>Issue Type</th><th>Column</th><th>Details</th></tr></thead>
              <tbody>{"".join(r_rows)}</tbody>
            </table>
          </div>
        </section>
        """

    cv_chips = "".join(f'<span class="chip">{_esc(v)}</span>' for v in custom_vars_requested)
    cv_bar = f'<div class="cv-bar"><span>Requested Variables:</span> {cv_chips}</div>' if cv_chips else ""

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GEOHarmony Study Summary Report</title>
<style>{DASHBOARD_CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="hdr-top">
      <div>
        <h1>GEOHarmony v1.4 — Clinical Cohort Study Summary</h1>
        <div class="hdr-sub">Generated {ts} · Repositories: {_esc(', '.join(repos) or 'N/A')}</div>
      </div>
      <button type="button" class="save-rep-btn" onclick="saveCurrentReport()">↓ Save Report (.html)</button>
    </div>
    <div class="kpi-strip">
      <div class="kpi"><span>Cohorts</span><strong>{len(summary_df)}</strong></div>
      <div class="kpi"><span>Total Samples</span><strong>{total_samples:,}</strong></div>
      <div class="kpi"><span>{_esc(rt_label)}</span><strong>{_esc(rt_val)}</strong><small>{_esc(rt_note)}</small></div>
      <div class="kpi"><span>Review Flags</span><strong>{len(review_df)}</strong></div>
    </div>
    {cv_bar}
  </header>

  <section class="panel">
    <h2>Cohort Overview & Dataset Downloads</h2>
    <p class="sub">Click any project ID to inspect its structured profile below, or click <strong>↓ <ID>.xlsx</strong> to download its self-contained multi-sheet workbook.</p>
    <div class="study-grid">{"".join(cohort_cards_html)}</div>
  </section>

  <section class="panel">
    <h2>Cross-Cohort Variable Availability</h2>
    <p class="sub">Showing variables populated in at least one cohort plus all requested custom variables. OS, DSS, PFS, DFS, and RFS are kept strictly separate.</p>
    <div class="table-wrap">
      <table class="clean-tbl">
        <thead><tr><th>Variable</th>{cov_headers}</tr></thead>
        <tbody>{"".join(cov_trs)}</tbody>
      </table>
    </div>
  </section>

  {discovery_section}
  {cohort_analysis_section}
  {review_section}

  <footer>GEOHarmony v1.4 · Offline static report (0 extra LLM tokens) · Dataset-wise multi-sheet Excel workbooks (<ID>.xlsx) — no cross-dataset file merging; raw IDs & SSSOM provenance preserved.</footer>
</div>
<script>
window.__GEOHARMONY_FILES__ = {embedded_json};
{DASHBOARD_JS}
</script>
</body>
</html>
"""

    tmp = out_path.with_suffix(".tmp.html")
    tmp.write_text(html_doc, encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path
