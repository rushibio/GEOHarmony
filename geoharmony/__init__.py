"""GEOHarmony: Dataset-wise clinical metadata harmonizer for NCBI GEO, SRA/ENA, and cBioPortal."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import pandas as pd

from .cli import classify_accession, load_accessions_from_file, run_pipeline
from .custom_vars import CustomVarSpec, load_custom_vars
from .ui import launch, render_notebook_download_bar, start_web_ui

__version__ = "1.4.1"


@dataclass
class HarmonyRunResult:
    summary: pd.DataFrame
    coverage: pd.DataFrame
    reviews: pd.DataFrame
    discovery: pd.DataFrame
    column_stats: pd.DataFrame
    projects: Dict[str, Dict[str, Any]]
    workbooks: Dict[str, Path]
    report_html: Path

    def stats(self, project_id: Optional[str] = None) -> pd.DataFrame:
        if self.column_stats.empty or not project_id:
            return self.column_stats
        return self.column_stats[self.column_stats["project_id"].str.lower() == project_id.strip().lower()].reset_index(drop=True)

    def show_report(self):
        """Renders the HTML Comparison Dashboard inline with working per-dataset .xlsx downloads."""
        from IPython.display import HTML, display
        html_txt = self.report_html.read_text(encoding="utf-8")
        if '"__EMBEDDED_OK__": true' not in html_txt:
            render_notebook_download_bar(self.workbooks, self.report_html)
        display(HTML(html_txt))
        return None


def run(
    accessions: Union[str, Path, Sequence[str]],
    *,
    out_dir: str = "geoharmony_out",
    raw_dir: str = "geoharmony_raw",
    local_supp_root: str = "local_supplements",
    profile: str = "oncology",
    custom_vars: Optional[Union[str, Path, Sequence[Any], Dict[str, str]]] = None,
    resolve_fastq: bool = True,
    use_llm: bool = True,
    enrich_openalex: bool = True,
    align_cross_cohort: bool = True,
    export_csv: bool = False,
    force_refresh: bool = False,
) -> HarmonyRunResult:
    """
    Runs GEOHarmony and writes strictly dataset-wise multi-sheet Excel workbooks (`<ID>.xlsx`)
    plus `GEOHarmony_Report.html` (no master/merged Excel files).
    """
    if isinstance(accessions, (str, Path)):
        p = Path(accessions)
        if p.exists() and p.is_file():
            id_list = load_accessions_from_file(p)
        else:
            id_list = [x.strip() for x in str(accessions).replace("\n", ",").split(",") if x.strip()]
    else:
        id_list = [str(x).strip() for x in accessions if str(x).strip()]

    summary_df, coverage_df, discovery_df, stats_df, review_df, results, report_html = run_pipeline(
        id_list,
        out_dir=out_dir,
        raw_dir=raw_dir,
        local_supp_root=local_supp_root,
        resolve_fastq=resolve_fastq,
        use_llm=use_llm,
        force_refresh=force_refresh,
        export_csv=export_csv,
        profile=profile,
        enrich_openalex=enrich_openalex,
        align_cross_cohort=align_cross_cohort,
        custom_vars=custom_vars,
    )
    return HarmonyRunResult(
        summary=summary_df,
        coverage=coverage_df,
        reviews=review_df,
        discovery=discovery_df,
        column_stats=stats_df,
        projects={r["project_id"]: r for r in results},
        workbooks={r["project_id"]: Path(r["xlsx_path"]) for r in results},
        report_html=report_html,
    )


__all__ = [
    "__version__",
    "HarmonyRunResult",
    "CustomVarSpec",
    "run",
    "launch",
    "start_web_ui",
    "run_pipeline",
    "load_custom_vars",
    "load_accessions_from_file",
    "classify_accession",
]
