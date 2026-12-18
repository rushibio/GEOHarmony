"""Offline regression checks for GEOHarmony v1.3."""
import pandas as pd
from geoharmony.cli import classify_accession
from geoharmony.harmonize import (
    harmonize_dataset,
    _extract_patient_id_by_regex,
    _infer_sample_type_from_text,
    _is_id_like_column,
    _normalize_stage,
)
from geoharmony.ingest import club_split_tables
from geoharmony.sra_ingest import _format_ftp_urls


def run_tests():
    # 1. Accession router
    assert classify_accession("GSE50760") == "GEO"
    assert classify_accession("PRJNA218851") == "SRA"
    assert classify_accession("SRR975551") == "SRA"
    assert classify_accession("BAD_ID_999") == "UNKNOWN"

    # 2. Dukes C & AJCC stage normalization
    stages = pd.Series(["A", "B", "C", "D", "Dukes' C", "cIIIA", "p2b", "0"])
    norm = list(_normalize_stage(stages, "dukesstage"))
    assert norm == ["I", "II", "III", "IV", "III", "IIIA", "IIB", "0"], f"Unexpected stages: {norm}"

    # 3. Paired patient stem guard
    titles = pd.Series([
        "primary colorectal cancer AMC_2-1",
        "normal colon AMC_2-2",
        "primary colorectal cancer AMC_3-1",
        "normal colon AMC_3-2",
    ])
    pts = _extract_patient_id_by_regex(titles, r"(AMC_\d+-\d+)")
    assert pts is not None and sorted(pts.unique().tolist()) == ["AMC_2", "AMC_3"], f"Unexpected pts: {list(pts)}"

    # 4. Composite sample_type priority
    st = list(_infer_sample_type_from_text(pd.Series([
        "Colorectal cancer Patient 1, Tumor, Right Side colon cancer",
        "Colorectal cancer Patient 10, Normal, Left Side colon cancer",
    ])))
    assert st == ["primary_tumor", "normal_control"], f"Unexpected sample_type: {st}"

    # 5. Pass 2 ID lock
    assert _is_id_like_column("raw_sample_title", pd.Series([f"S_{i}" for i in range(20)]))
    assert _is_id_like_column("custom_code", pd.Series([f"PT_{i}" for i in range(20)]))
    assert not _is_id_like_column("kras.mutation", pd.Series(["WT", "M"] * 10))

    # 6. Grain-aware event-level clinical table merge (zero silent row loss)
    layout_a = pd.DataFrame({
        "dataset_id": ["GSE_TEST", "GSE_TEST"],
        "sample_id": ["GSM1", "GSM2"],
        "_geo_title": ["Pt_1_T", "Pt_2_T"],
        "source_file": ["series_matrix", "series_matrix"],
    })
    chemo_events = pd.DataFrame({
        "patient": ["Pt_1", "Pt_1", "Pt_1", "Pt_2", "Pt_2"],
        "baseline_stage": ["III", "III", "III", "IV", "IV"],
        "line_of_therapy": [1, 2, 3, 1, 2],
        "regimen": ["FOLFOX", "FOLFIRI", "Regorafenib", "CAPOX", "Bevacizumab"],
    })
    merged_df, rev_items, unjoined, events = club_split_tables(
        layout_a, [("chemo_lines.xlsx", chemo_events)]
    )
    assert len(merged_df) == 2
    assert list(merged_df["baseline_stage"]) == ["III", "IV"]
    assert len(events) == 1 and len(events[0][1]) == 5


    # 7. Sparse patient_id completeness guard (<50% populated must stay raw, never map to patient_id)
    sparse_df = pd.DataFrame({
        "dataset_id": ["GSE_SPARSE"] * 20,
        "sample_id": [f"GSM{i}" for i in range(20)],
        "_geo_title": [f"Sample_{i}" for i in range(20)],
        "platform": ["GPL570"] * 20,
        "source_file": ["series_matrix"] * 20,
        "patient_id": ["PT1", "PT2"] + [pd.NA] * 18,
    })
    h_sparse, log_sparse, _, _ = harmonize_dataset(
        sparse_df, {"dataset_id": "GSE_SPARSE", "title": "", "summary": ""}, use_llm=False
    )
    assert any(m["method"] == "kept_raw_sparse_patient_guard" for m in log_sparse), f"sparse_patient_guard did not fire: {log_sparse}"


    # 8. Controlled-access dbGaP text must never be mangled with https://
    urls, notices = _format_ftp_urls(pd.Series(["Protected file(s). Go to dbGap", "ftp.sra.ebi.ac.uk/vol1/fastq/SRR1.fastq.gz"]))
    assert urls == "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR1.fastq.gz", f"Unexpected urls: {urls}"
    assert notices == "Protected file(s). Go to dbGap", f"Unexpected notices: {notices}"


    # 9. Patient ID collision preserves colliding raw column verbatim without silent overwrite
    coll_df = pd.DataFrame({
        "dataset_id": ["SRP_COLL"] * 4,
        "sample_id": ["S1", "S2", "S3", "S4"],
        "_geo_title": ["T1", "T2", "T3", "T4"],
        "platform": ["HiSeq"] * 4,
        "source_file": ["ena"] * 4,
        "patient_id": ["P1", "P2", "P3", "P4"],
        "subject_id": ["GAP_1", "GAP_2", "GAP_3", "GAP_4"],
    })
    h_coll, _, rev_coll, _ = harmonize_dataset(coll_df, {"dataset_id": "SRP_COLL", "title": "", "summary": ""}, use_llm=False)
    assert list(h_coll["patient_id"]) == ["P1", "P2", "P3", "P4"]
    assert "subject_id" in h_coll.columns and list(h_coll["subject_id"]) == ["GAP_1", "GAP_2", "GAP_3", "GAP_4"]
    assert any(r["issue_type"] == "scalar_column_collision" for r in rev_coll)

    # 10. Generic sample_type ('tissue sample') refined from specific tissue ('TIL', 'Tumor')
    gen_df = pd.DataFrame({
        "dataset_id": ["SRP_GEN"] * 2,
        "sample_id": ["S1", "S2"],
        "_geo_title": ["TIL sample", "Tumor sample"],
        "platform": ["NovaSeq"] * 2,
        "source_file": ["ena"] * 2,
        "tissue": ["TIL", "Tumor"],
        "sample_type": ["tissue sample", "tissue sample"],
    })
    h_gen, _, _, _ = harmonize_dataset(gen_df, {"dataset_id": "SRP_GEN", "title": "", "summary": ""}, use_llm=False)
    assert list(h_gen["sample_type"]) == ["TIL", "Tumor"], f"Unexpected refined sample_type: {list(h_gen['sample_type'])}"
    assert list(h_gen["raw_sample_type"]) == ["tissue sample", "tissue sample"]

    print("All v1.3 offline smoke tests passed.")


if __name__ == "__main__":
    run_tests()
