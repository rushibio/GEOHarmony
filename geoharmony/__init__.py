"""GEOHarmony: Clinical metadata harmonizer for NCBI GEO, SRA/ENA, and cBioPortal."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import pandas as pd

from .cli import classify_accession, load_accessions_from_file, run_pipeline
from .custom_vars import CustomVarSpec, load_custom_vars

__version__ = "1.4.0"


@dataclass
class HarmonyRunResult:
    summary: pd.DataFrame
    coverage: pd.DataFrame
    reviews: pd.DataFrame
    discovery: pd.DataFrame
    column_stats: pd.DataFrame
    projects: Dict[str, Dict[str, Any]]
    master_xlsx: Path
    report_html: Path
    run_summary_json: Path

    def stats(self, project_id: Optional[str] = None) -> pd.DataFrame:
        """Returns deterministic key column statistics (all projects or one specific project)."""
        if self.column_stats.empty or not project_id:
            return self.column_stats
        return self.column_stats[self.column_stats["project_id"].str.lower() == project_id.strip().lower()].reset_index(drop=True)

    def show_report(self):
        """Renders the static cBioPortal-style HTML Study Dashboard inline inside Jupyter/Colab."""
        from IPython.display import HTML, display
        html_str = self.report_html.read_text(encoding="utf-8")
        display(HTML(html_str))
        return self.report_html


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
    write_merged: bool = False,
    force_refresh: bool = False,
) -> HarmonyRunResult:
    """
    Public Python API for notebooks and pipelines.
    `accessions` accepts a single ID, a list of IDs, or a path to a TXT/CSV file.
    """
    if isinstance(accessions, (str, Path)):
        p = Path(accessions)
        if p.exists() and p.is_file():
            id_list = load_accessions_from_file(p)
        else:
            id_list = [x.strip() for x in str(accessions).replace("\n", ",").split(",") if x.strip()]
    else:
        id_list = [str(x).strip() for x in accessions if str(x).strip()]

    summary_df, coverage_df, review_df, results, master_xlsx = run_pipeline(
        id_list,
        out_dir=out_dir,
        raw_dir=raw_dir,
        local_supp_root=local_supp_root,
        resolve_fastq=resolve_fastq,
        use_llm=use_llm,
        force_refresh=force_refresh,
        write_merged=write_merged,
        profile=profile,
        enrich_openalex=enrich_openalex,
        align_cross_cohort=align_cross_cohort,
        custom_vars=custom_vars,
    )
    out_p = Path(out_dir)
    disc_csv = out_p / "MASTER_Variable_Discovery.csv"
    stats_csv = out_p / "MASTER_Column_Stats.csv"
    return HarmonyRunResult(
        summary=summary_df,
        coverage=coverage_df,
        reviews=review_df,
        discovery=pd.read_csv(disc_csv) if disc_csv.exists() else pd.DataFrame(),
        column_stats=pd.read_csv(stats_csv) if stats_csv.exists() else pd.DataFrame(),
        projects={r["project_id"]: r for r in results},
        master_xlsx=master_xlsx,
        report_html=out_p / "MASTER_Report.html",
        run_summary_json=out_p / "run_summary.json",
    )


__all__ = [
    "__version__",
    "HarmonyRunResult",
    "CustomVarSpec",
    "run",
    "run_pipeline",
    "load_custom_vars",
    "load_accessions_from_file",
    "classify_accession",
]
