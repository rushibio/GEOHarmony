import html
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional


def _in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return False


def render_notebook_download_bar(workbooks: Dict[str, Path], report_html: Path) -> None:
    """
    Renders clickable per-dataset `.xlsx` download buttons directly inside Colab/Jupyter
    (since sandboxed notebook HTML cells cannot trigger relative-path file downloads).
    """
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except Exception:
        return

    btns = []

    def _make_btn(label: str, fpath: Path, style: str = ""):
        b = widgets.Button(description=label, button_style=style, layout=widgets.Layout(width="auto"))

        def _on_click(_):
            if _in_colab():
                from google.colab import files
                files.download(str(fpath))
            else:
                print(f"Saved at: {fpath.resolve()}")

        b.on_click(_on_click)
        return b

    for pid, wb_path in workbooks.items():
        if Path(wb_path).exists():
            btns.append(_make_btn(f"Download {pid}.xlsx", Path(wb_path), style="info"))
    if report_html and Path(report_html).exists():
        btns.append(_make_btn("Download GEOHarmony_Report.html", Path(report_html), style=""))

    if btns:
        header = widgets.HTML(
            "<div style='font-family:sans-serif;font-size:13px;font-weight:600;color:#0f172a;margin:6px 0 4px;'>"
            "Dataset-Wise Multi-Sheet Workbooks (click to download):</div>"
        )
        display(widgets.VBox([header, widgets.HBox(btns, layout=widgets.Layout(flex_flow="row wrap", gap="6px"))]))


def launch(
    out_dir: str = "geoharmony_out",
    raw_dir: str = "geoharmony_raw",
    local_supp_root: str = "local_supplements",
):
    """
    Zero-code interactive input window for Google Colab and Jupyter notebooks.
    Researchers type Dataset Accessions and comma-separated Variables of Interest,
    click Run, view the comparison dashboard inline, and download each dataset's .xlsx.
    """
    import ipywidgets as widgets
    from IPython.display import clear_output, display
    import geoharmony

    banner = widgets.HTML(
        "<div style='background:linear-gradient(135deg,#0f172a,#1e293b);color:#fff;padding:14px 18px;"
        "border-radius:10px;font-family:sans-serif;margin-bottom:10px;'>"
        "<div style='font-size:18px;font-weight:700;'>GEOHarmony v1.4 — Interactive Cohort Harmonizer</div>"
        "<div style='font-size:12.5px;color:#cbd5e1;margin-top:3px;'>Enter GEO (GSE*), SRA/ENA (PRJNA*/SRP*), or cBioPortal study IDs and any variables you want to inspect. Each dataset is exported to its own multi-sheet Excel workbook.</div>"
        "</div>"
    )

    acc_box = widgets.Textarea(
        value="",
        placeholder="Paste comma or newline-separated IDs (e.g. GSE39582, SRP613026, coadread_dfci_2016)",
        description="Accessions:",
        layout=widgets.Layout(width="95%", height="70px"),
        style={"description_width": "105px"},
    )
    vars_box = widgets.Text(
        value="",
        placeholder="Optional comma-separated variables (e.g. blood_group, MSI, survival, age, kras_mutation)",
        description="Variables:",
        layout=widgets.Layout(width="95%"),
        style={"description_width": "105px"},
    )
    profile_dd = widgets.Dropdown(
        options=["oncology", "general"],
        value="oncology",
        description="Profile:",
        layout=widgets.Layout(width="240px"),
        style={"description_width": "105px"},
    )
    llm_chk = widgets.Checkbox(value=True, description="Use LLM semantic mapping", indent=False)
    force_chk = widgets.Checkbox(value=False, description="Force fresh download", indent=False)
    run_btn = widgets.Button(
        description="Run GEOHarmony",
        button_style="success",
        icon="play",
        layout=widgets.Layout(width="180px", height="36px"),
    )
    out_area = widgets.Output()

    def _on_run(_):
        with out_area:
            clear_output(wait=True)
            acc_val = acc_box.value.strip()
            if not acc_val:
                print("Please enter at least one GEO, SRA/ENA, or cBioPortal accession ID.")
                return
            run_btn.disabled = True
            run_btn.description = "Running..."
            try:
                res = geoharmony.run(
                    acc_val,
                    out_dir=out_dir,
                    raw_dir=raw_dir,
                    local_supp_root=local_supp_root,
                    profile=profile_dd.value,
                    custom_vars=vars_box.value.strip() or None,
                    use_llm=llm_chk.value,
                    force_refresh=force_chk.value,
                )
                res.show_report()
            except Exception as e:
                print(f"[ERROR] {e}")
            finally:
                run_btn.disabled = False
                run_btn.description = "Run GEOHarmony"

    run_btn.on_click(_on_run)
    controls = widgets.HBox([profile_dd, llm_chk, force_chk, run_btn], layout=widgets.Layout(gap="14px", align_items="center"))
    ui = widgets.VBox([banner, acc_box, vars_box, controls, out_area])
    display(ui)
    return None


def _render_web_home(out_path: Path, err_msg: str = "") -> str:
    existing_wbs = sorted(p.name for p in out_path.glob("*.xlsx")) if out_path.exists() else []
    has_report = (out_path / "GEOHarmony_Report.html").exists()

    prev_html = ""
    if existing_wbs or has_report:
        links = "".join(
            f'<a class="dl-chip" href="/files/{html.escape(w)}" download="{html.escape(w)}">↓ {html.escape(w)}</a>'
            for w in existing_wbs
        )
        rep_link = '<a class="rep-chip" href="/files/GEOHarmony_Report.html" target="_blank">Open Last Comparison Report →</a>' if has_report else ""
        prev_html = f"""
        <div class="card">
          <h3>Existing Dataset Workbooks in <code>{html.escape(str(out_path))}</code></h3>
          <div class="chips">{rep_link}{links}</div>
        </div>
        """

    err_html = f'<div class="err">{html.escape(err_msg)}</div>' if err_msg else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GEOHarmony Local UI</title>
<style>
  body {{ margin:0; padding:28px; background:#f8fafc; color:#0f172a; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
  .wrap {{ max-width:820px; margin:0 auto; }}
  .hero {{ background:linear-gradient(135deg,#0f172a,#1e293b); color:#fff; padding:22px 26px; border-radius:12px; margin-bottom:18px; }}
  .hero h1 {{ margin:0 0 6px; font-size:22px; }}
  .hero p {{ margin:0; color:#cbd5e1; font-size:13.5px; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:20px 22px; margin-bottom:16px; }}
  label {{ display:block; font-weight:600; font-size:13px; margin:12px 0 5px; color:#1e293b; }}
  textarea, input[type=text], select {{ width:100%; box-sizing:border-box; padding:9px 11px; border:1px solid #cbd5e1; border-radius:8px; font-size:13.5px; font-family:inherit; }}
  .row {{ display:flex; gap:16px; align-items:center; flex-wrap:wrap; margin-top:14px; }}
  .chk {{ display:flex; align-items:center; gap:6px; font-size:13px; color:#334155; }}
  button {{ margin-top:16px; background:#0f766e; color:#fff; border:none; padding:10px 20px; border-radius:8px; font-size:14px; font-weight:600; cursor:pointer; }}
  button:hover {{ background:#115e59; }}
  .err {{ background:#fee2e2; color:#991b1b; padding:10px 14px; border-radius:8px; margin-bottom:12px; font-size:13px; }}
  .chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }}
  .dl-chip {{ background:#f0fdfa; border:1px solid #99f6e4; color:#0f766e; padding:5px 10px; border-radius:6px; text-decoration:none; font-size:12.5px; font-weight:600; }}
  .rep-chip {{ background:#0f766e; color:#fff; padding:5px 12px; border-radius:6px; text-decoration:none; font-size:12.5px; font-weight:600; }}
  .hint {{ font-size:12px; color:#64748b; margin-top:3px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>GEOHarmony v1.4 — Local Study Harmonizer</h1>
    <p>Enter GEO (GSE*), SRA/ENA (PRJNA*/SRP*), or cBioPortal study IDs. Generates one self-contained Excel workbook per dataset plus an interactive comparison report.</p>
  </div>
  <div class="card">
    {err_html}
    <form method="POST" action="/run" onsubmit="document.getElementById('go').innerText='Running... please wait'; document.getElementById('go').disabled=true;">
      <label for="accessions">Dataset Accessions (comma or newline separated)</label>
      <textarea id="accessions" name="accessions" rows="3" placeholder="GSE39582, SRP613026, coadread_dfci_2016" required></textarea>
      <label for="variables">Variables of Interest (optional, comma-separated)</label>
      <input type="text" id="variables" name="variables" placeholder="blood_group, MSI, survival, age, kras_mutation, cms_subtype" />
      <div class="hint">Leave blank to harmonize the standard profile schema only.</div>
      <div class="row">
        <div style="min-width:180px;">
          <label for="profile" style="margin-top:0;">Schema Profile</label>
          <select id="profile" name="profile">
            <option value="oncology" selected>oncology</option>
            <option value="general">general</option>
          </select>
        </div>
        <label class="chk" style="margin-top:18px;"><input type="checkbox" name="use_llm" value="1" checked /> Use LLM semantic mapping</label>
        <label class="chk" style="margin-top:18px;"><input type="checkbox" name="force_refresh" value="1" /> Force fresh download</label>
      </div>
      <button id="go" type="submit">Run GEOHarmony & Open Report</button>
    </form>
  </div>
  {prev_html}
</div>
</body>
</html>"""


def start_web_ui(
    host: str = "127.0.0.1",
    port: int = 8765,
    out_dir: str = "geoharmony_out",
    raw_dir: str = "geoharmony_raw",
    local_supp_root: str = "local_supplements",
    open_browser: bool = True,
) -> None:
    """Starts a zero-dependency local browser UI for GEOHarmony."""
    import geoharmony

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    run_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_html(self, body: str, code: int = 200):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_html(_render_web_home(out_path))
                return
            if parsed.path.startswith("/files/"):
                fname = Path(urllib.parse.unquote(parsed.path[len("/files/"):])).name
                target = (out_path / fname).resolve()
                if target.parent != out_path or not target.exists() or not target.is_file():
                    self._send_html("<h2>File not found</h2>", code=404)
                    return
                data = target.read_bytes()
                self.send_response(200)
                if target.suffix.lower() == ".html":
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                elif target.suffix.lower() == ".xlsx":
                    self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                    self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                else:
                    self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self._send_html("<h2>Not found</h2>", code=404)

        def do_POST(self):
            if self.path != "/run":
                self._send_html("<h2>Not found</h2>", code=404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            form = urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8"))
            accs = (form.get("accessions", [""])[0] or "").strip()
            cvars = (form.get("variables", [""])[0] or "").strip() or None
            prof = (form.get("profile", ["oncology"])[0] or "oncology").strip()
            use_llm = "use_llm" in form
            force = "force_refresh" in form

            if not accs:
                self._send_html(_render_web_home(out_path, err_msg="Please enter at least one accession ID."), code=400)
                return

            with run_lock:
                try:
                    geoharmony.run(
                        accs,
                        out_dir=str(out_path),
                        raw_dir=raw_dir,
                        local_supp_root=local_supp_root,
                        profile=prof,
                        custom_vars=cvars,
                        use_llm=use_llm,
                        force_refresh=force,
                    )
                except Exception as e:
                    self._send_html(_render_web_home(out_path, err_msg=f"Run failed: {e}"), code=500)
                    return

            self.send_response(303)
            self.send_header("Location", "/files/GEOHarmony_Report.html")
            self.end_headers()

    url = f"http://{host}:{port}"
    print(f"GEOHarmony Web UI running at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped GEOHarmony Web UI.")
    finally:
        server.server_close()
