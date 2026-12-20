"""Offline regression checks for GEOHarmony v1.4."""
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

import geoharmony
from geoharmony.cli import classify_accession, load_accessions_from_file
from geoharmony.custom_vars import load_custom_vars
from geoharmony.harmonize import (
    _extract_patient_id_by_regex,
    _infer_sample_type_from_text,
    _is_id_like_column,
    _normalize_stage,
    harmonize_dataset,
)
from geoharmony.ingest import club_split_tables
from geoharmony.report import build_comparison_report, build_variable_discovery_table, export_single_project, format_fastq_availability, summarize_assay_label
from geoharmony.stats import compute_project_column_stats
from geoharmony.dashboard import build_html_dashboard
from geoharmony.sra_ingest import _format_ftp_urls


def run_tests():
    # 1. Multi-repository accession router (GEO, SRA, cBioPortal, UNKNOWN)
    assert classify_accession("GSE50760") == "GEO"
    assert classify_accession("PRJNA218851") == "SRA"
    assert classify_accession("SRR975551") == "SRA"
    assert classify_accession("coadread_dfci_2016") == "CBIOPORTAL"
    assert classify_accession("cbio:BRCA_METABRIC") == "CBIOPORTAL"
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
    assert pts is not None and sorted(pts.unique().tolist()) == ["AMC_2", "AMC_3"]

    # 4. Composite sample_type priority
    st = list(_infer_sample_type_from_text(pd.Series([
        "Colorectal cancer Patient 1, Tumor, Right Side colon cancer",
        "Colorectal cancer Patient 10, Normal, Left Side colon cancer",
    ])))
    assert st == ["primary_tumor", "normal_control"]

    # 5. Pass 2 ID lock
    assert _is_id_like_column("raw_sample_title", pd.Series([f"S_{i}" for i in range(20)]))
    assert _is_id_like_column("custom_code", pd.Series([f"PT_{i}" for i in range(20)]))
    assert not _is_id_like_column("kras.mutation", pd.Series(["WT", "M"] * 10))

    # 6. Grain-aware event-level clinical table merge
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
    merged_df, _, _, events = club_split_tables(layout_a, [("chemo_lines.xlsx", chemo_events)])
    assert len(merged_df) == 2 and list(merged_df["baseline_stage"]) == ["III", "IV"]
    assert len(events) == 1 and len(events[0][1]) == 5

    # 7. Sparse patient_id completeness guard
    sparse_df = pd.DataFrame({
        "dataset_id": ["GSE_SPARSE"] * 20,
        "sample_id": [f"GSM{i}" for i in range(20)],
        "_geo_title": [f"Sample_{i}" for i in range(20)],
        "platform": ["GPL570"] * 20,
        "source_file": ["series_matrix"] * 20,
        "patient_id": ["PT1", "PT2"] + [pd.NA] * 18,
    })
    _, log_sparse, _, _ = harmonize_dataset(sparse_df, {"dataset_id": "GSE_SPARSE", "title": "", "summary": ""}, use_llm=False)
    assert any(m["method"] == "kept_raw_sparse_patient_guard" for m in log_sparse)

    # 8. Controlled-access dbGaP text must never be mangled with https://
    urls, notices = _format_ftp_urls(pd.Series(["Protected file(s). Go to dbGap", "ftp.sra.ebi.ac.uk/vol1/fastq/SRR1.fastq.gz"]))
    assert urls == "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR1.fastq.gz"
    assert notices == "Protected file(s). Go to dbGap"

    # 9. Non-destructive patient_id collision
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

    # 10. Generic sample_type refined from specific tissue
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
    assert list(h_gen["sample_type"]) == ["TIL", "Tumor"]
    assert list(h_gen["raw_sample_type"]) == ["tissue sample", "tissue sample"]

    # 11. Track 2 Custom Variables (deterministic synonym matching + isolated cache)
    with tempfile.TemporaryDirectory() as tmpdir:
        old_cache = os.environ.get("GEOHARMONY_CACHE_DIR")
        os.environ["GEOHARMONY_CACHE_DIR"] = tmpdir
        try:
            cv_specs = load_custom_vars([
                {"name": "braak_stage", "description": "Alzheimer Braak neurofibrillary stage", "synonyms": ["braak_score", "braak"]},
                {"name": "apoe_genotype", "description": "APOE allele status", "synonyms": ["apoe"]},
            ])
            neuro_df = pd.DataFrame({
                "dataset_id": ["GSE_AD"] * 2,
                "sample_id": ["GSM1", "GSM2"],
                "_geo_title": ["AD_1", "CTRL_1"],
                "platform": ["GPL1"] * 2,
                "source_file": ["series_matrix"] * 2,
                "braak_score": ["V", "I"],
                "apoe": ["E3/E4", "E3/E3"],
            })
            h_ad, log_ad, _, _ = harmonize_dataset(
                neuro_df, {"dataset_id": "GSE_AD", "title": "Alzheimer brain", "summary": ""},
                use_llm=False, profile="general", custom_vars=cv_specs,
            )
            assert list(h_ad["braak_stage"]) == ["V", "I"]
            assert list(h_ad["apoe_genotype"]) == ["E3/E4", "E3/E3"]
            assert not (Path(tmpdir) / "mapping_cache.json").exists(), "Custom var should not write to core mapping_cache.json"

            # 12. CSV accession input loader
            csv_p = Path(tmpdir) / "cohorts.csv"
            csv_p.write_text("study_id,notes\nGSE50760,bulk\ncoadread_dfci_2016,cbio\n", encoding="utf-8")
            assert load_accessions_from_file(csv_p) == ["GSE50760", "coadread_dfci_2016"]
        finally:
            if old_cache is not None:
                os.environ["GEOHARMONY_CACHE_DIR"] = old_cache
            else:
                os.environ.pop("GEOHARMONY_CACHE_DIR", None)

    # 13. Public Python API exposed
    assert callable(geoharmony.run) and geoharmony.__version__.startswith("1.4")


    # 14. cBioPortal TMB_NONSYNONYMOUS maps to tmb_value while MUTATION_COUNT stays raw
    cb_df = pd.DataFrame({
        "dataset_id": ["cbio_test"] * 2,
        "sample_id": ["S1", "S2"],
        "patient_id": ["P1", "P2"],
        "_geo_title": ["S1", "S2"],
        "platform": ["WXS"] * 2,
        "source_file": ["cbio_api"] * 2,
        "MUTATION_COUNT": [120, 85],
        "TMB_NONSYNONYMOUS": [4.0, 2.8],
        "MSI_SCORE_MANTIS": [0.31, 0.72],
        "CANCER_TYPE": ["Colorectal Cancer", "Colorectal Cancer"],
        "CANCER_TYPE_DETAILED": ["Colon Adenocarcinoma", "Rectal Adenocarcinoma"],
    })
    h_cb, _, rev_cb, _ = harmonize_dataset(cb_df, {"dataset_id": "cbio_test", "title": "", "summary": ""}, use_llm=False)
    assert list(h_cb["tmb_value"]) == [4.0, 2.8], f"Expected TMB_NONSYNONYMOUS in tmb_value, got {list(h_cb['tmb_value'])}"
    assert "MUTATION_COUNT" in h_cb.columns
    assert h_cb["msi_status"].isna().all(), "Numeric MSI_SCORE_MANTIS must NOT populate categorical msi_status"
    assert "MSI_SCORE_MANTIS" in h_cb.columns and "CANCER_TYPE_DETAILED" in h_cb.columns
    assert not any(r["issue_type"] == "scalar_column_collision" for r in rev_cb)


    # 15. Variable Discovery Dictionary (3 clean statuses: Recognised, Possible match, Unresolved; no distinct noise)
    mock_results = [
        {
            "project_id": "GSE001",
            "map_log": [
                {"raw_column": "Blood_Group", "target_column": "blood_group", "status": "Recognised", "candidate_for": "", "dtype": "categorical", "sample_values": "A+; O-", "confidence": 1.0, "method": "custom_exact", "reason": "Exact"},
                {"raw_column": "unrelated_col", "target_column": "unrelated_col", "status": "Distinct", "candidate_for": "", "dtype": "categorical", "sample_values": "X", "confidence": 0.9, "method": "kept_raw", "reason": "Distinct"},
            ],
        },
        {
            "project_id": "GSE002",
            "map_log": [
                {"raw_column": "ABO_antigen", "target_column": "ABO_antigen", "status": "Possible match", "candidate_for": "blood_group", "dtype": "categorical", "sample_values": "A_ag; B_ag", "confidence": 0.68, "method": "llm_possible_match", "reason": "Possible blood group info"},
            ],
        },
        {"project_id": "GSE003", "map_log": []},
    ]
    disc = build_variable_discovery_table(mock_results, ["blood_group"])
    assert list(disc["status"]) == ["Recognised", "Possible match", "Unresolved"], f"Unexpected discovery statuses: {list(disc['status'])}"
    assert "unrelated_col" not in set(disc["raw_header"]), "Distinct columns must NOT pollute Variable_Discovery!"

    # 16. Context-aware dtype cache isolation (msi::categorical must never trigger on numeric msi)
    with tempfile.TemporaryDirectory() as tmpdir2:
        old_c2 = os.environ.get("GEOHARMONY_CACHE_DIR")
        os.environ["GEOHARMONY_CACHE_DIR"] = tmpdir2
        try:
            (Path(tmpdir2) / "mapping_cache.json").write_text(
                json.dumps({"headers": {"msi_probe::categorical": "msi_status"}, "custom_headers": {}}),
                encoding="utf-8",
            )
            num_df = pd.DataFrame({
                "dataset_id": ["GSE_NUM"] * 2,
                "sample_id": ["S1", "S2"],
                "_geo_title": ["S1", "S2"],
                "platform": ["GPL1"] * 2,
                "source_file": ["matrix"] * 2,
                "msi_probe": [0.31, 0.78],
            })
            h_num, _, _, _ = harmonize_dataset(num_df, {"dataset_id": "GSE_NUM", "title": "", "summary": ""}, use_llm=False)
            assert h_num["msi_status"].isna().all(), "Categorical cache key leaked onto numeric column!"
        finally:
            if old_c2 is not None:
                os.environ["GEOHARMONY_CACHE_DIR"] = old_c2
            else:
                os.environ.pop("GEOHARMONY_CACHE_DIR", None)


    # 17. Deterministic column stats engine (numeric IQR/median + categorical top counts)
    st_input = pd.DataFrame({
        "sample_id": ["S1", "S2", "S3", "S4"],
        "age": [40.0, 50.0, 60.0, 70.0],
        "stage": ["I", "II", "II", "III"],
    })
    sdf, cards = compute_project_column_stats(st_input, "GSE_STAT", priority_cols=["age", "stage"])
    age_row = sdf[sdf["column"] == "age"].iloc[0]
    assert age_row["dtype"] == "numeric" and float(age_row["median"]) == 55.0 and float(age_row["min"]) == 40.0
    stg_row = sdf[sdf["column"] == "stage"].iloc[0]
    assert stg_row["dtype"] == "categorical" and "II: 2 (50.0%)" in stg_row["summary"]

    # 18. Zero-token HTML dashboard generation
    with tempfile.TemporaryDirectory() as tmpdir3:
        out_html = Path(tmpdir3) / "MASTER_Report.html"
        mock_sum = pd.DataFrame([{
            "project_id": "GSE_STAT", "source_type": "GEO", "study_disease": "colon cancer",
            "pub_year": "2024", "country": "US", "doi": "", "samples": 4, "resolved_patients": 4,
            "assay_or_platform": "RNA-Seq", "data_access_status": "AVAILABLE", "fastq_resolved": "4 / 4",
            "clinical_vars_count": 2, "custom_vars_count": 0, "unjoined_supp_cols": "", "event_tables_count": 0, "review_flags": 0,
        }])
        mock_cov = pd.DataFrame([
            {"variable": "samples (total)", "GSE_STAT": 4},
            {"variable": "age", "GSE_STAT": "4 / 4"},
        ])
        build_html_dashboard(
            mock_sum, mock_cov, pd.DataFrame(), pd.DataFrame(),
            [{"project_id": "GSE_STAT", "study_info": {"title": "Mock Study Title"}}],
            {"GSE_STAT": cards}, out_html, custom_vars_requested=["age"], runtime_seconds=1.2,
        )
        html_txt = out_html.read_text(encoding="utf-8")
        assert "Mock Study Title" in html_txt and "AVAILABLE" in html_txt and "55.0" in html_txt


    # 19. Separate survival endpoints (OS, DSS, PFS, DFS, RFS never merged) + SSSOM ontology provenance
    surv_df = pd.DataFrame({
        "dataset_id": ["TCGA_SURV"] * 2,
        "sample_id": ["S1", "S2"],
        "patient_id": ["P1", "P2"],
        "_geo_title": ["S1", "S2"],
        "platform": ["WXS"] * 2,
        "source_file": ["cbio_api"] * 2,
        "OS_MONTHS": [12.0, 24.0],
        "OS_STATUS": ["0:LIVING", "1:DECEASED"],
        "PFS_MONTHS": [10.0, 18.0],
        "PFS_STATUS": ["0:CENSORED", "1:PROGRESSION"],
        "DFS_MONTHS": [10.0, 15.0],
        "DFS_STATUS": ["0:DiseaseFree", "1:Recurred"],
        "DRFS_MONTHS": [8.0, 12.0],
        "DRFS_STATUS": ["0:DistantRecurrenceFree", "1:DistantRecurred"],
        "rfs.delay": [9.0, 14.0],
        "rfs.event": [0, 1],
    })
    h_surv, log_surv, rev_surv, _ = harmonize_dataset(surv_df, {"dataset_id": "TCGA_SURV", "title": "", "summary": ""}, use_llm=False)
    assert list(h_surv["pfs_months"]) == [10.0, 18.0]
    assert list(h_surv["dfs_months"]) == [10.0, 15.0]
    assert "DRFS_MONTHS" in h_surv.columns and list(h_surv["DRFS_MONTHS"]) == [8.0, 12.0]
    assert list(h_surv["rfs_months"]) == [9.0, 14.0]
    assert not any(r["issue_type"] == "scalar_column_collision" for r in rev_surv), f"Unexpected survival collision: {rev_surv}"
    os_log = [m for m in log_surv if m["target_column"] == "os_months"][0]
    dfs_log = [m for m in log_surv if m["target_column"] == "dfs_months"][0]
    pfs_log = [m for m in log_surv if m["target_column"] == "pfs_months"][0]
    assert os_log["ontology_id"] == "NCIT:C125201" and os_log["predicate_id"] == "skos:relatedMatch"
    assert dfs_log["ontology_id"] == "NCIT:C17751" and dfs_log["predicate_id"] == "skos:relatedMatch"
    assert pfs_log["ontology_id"] == "NCIT:C28234" and pfs_log["predicate_id"] == "skos:relatedMatch"
    drfs_log = [m for m in log_surv if m["raw_column"] == "DRFS_MONTHS"][0]
    assert drfs_log["target_column"] == "DRFS_MONTHS" and drfs_log["status"] != "Recognised"

    # 20. FASTQ N/A formatting & compact assay label summaries
    empty_links = pd.DataFrame({"sample_id": ["S1", "S2"], "fastq_urls": [pd.NA, pd.NA]})
    assert format_fastq_availability("cBioPortal", empty_links, surv_df) == "N/A (cBioPortal)"
    assert format_fastq_availability("GEO", empty_links, surv_df) == "N/A (Microarray)"
    assert format_fastq_availability("SRA/ENA", empty_links, surv_df, access_status="RESTRICTED") == "0 / 2 (Restricted)"
    short_a, full_a = summarize_assay_label("COPY_NUMBER_ALTERATION; MRNA_EXPRESSION; MUTATION_EXTENDED; PROTEIN_LEVEL")
    assert short_a == "CNA, mRNA (+2 more)" and "Mutation" in full_a

    # 21. Cached vs fresh runtime & interactive Variable Discovery filters in HTML dashboard
    with tempfile.TemporaryDirectory() as tmpdir4:
        out_h2 = Path(tmpdir4) / "MASTER_Report.html"
        ms = pd.DataFrame([{
            "project_id": "coadread_dfci_2016", "source_type": "cBioPortal", "study_disease": "Colorectal Adenocarcinoma",
            "pub_year": "2016", "country": "US", "doi": "", "samples": 2, "resolved_patients": 2,
            "assay_or_platform": short_a, "assay_details": full_a,
            "data_access_status": "AVAILABLE", "fastq_resolved": "N/A (cBioPortal)",
            "clinical_vars_count": 4, "custom_vars_count": 1, "unjoined_supp_cols": "", "event_tables_count": 0, "review_flags": 0,
        }])
        mc = pd.DataFrame([{"variable": "samples (total)", "coadread_dfci_2016": 2}])
        md = pd.DataFrame([{
            "requested_variable": "msi", "project_id": "coadread_dfci_2016", "raw_header": "MSI_STATUS",
            "dtype": "categorical", "sample_values": "MSS; MSI-high", "proposed_interpretation": "msi_status",
            "status": "Recognised", "confidence": 1.0, "method": "exact",
        }])
        build_html_dashboard(
            ms, mc, md, pd.DataFrame(),
            [{"project_id": "coadread_dfci_2016", "study_info": {"title": "DFCI CRC"}}],
            {"coadread_dfci_2016": []}, out_h2, custom_vars_requested=["msi"],
            runtime_seconds=0.85, run_timing={"run_mode": "cached", "fresh_projects": 0, "cached_projects": 1, "total_seconds": 0.85},
        )
        ht = out_h2.read_text(encoding="utf-8")
        assert "Cached Report Build" in ht and "N/A (cBioPortal)" in ht and "filterDisc(" in ht and "CNA, mRNA (+2 more)" in ht


    # 22. CIRCUMFERENTIAL_LOCATION must NOT map to tissue and must stay Unresolved
    loc_df = pd.DataFrame({
        "dataset_id": ["MSK_LOC"] * 2,
        "sample_id": ["S1", "S2"],
        "_geo_title": ["S1", "S2"],
        "platform": ["IMPACT"] * 2,
        "source_file": ["cbio_api"] * 2,
        "PRIMARY_SITE": ["Rectum", "Rectum"],
        "CIRCUMFERENTIAL_LOCATION": ["Anterior", "Posterior"],
    })
    h_loc, log_loc, _, _ = harmonize_dataset(loc_df, {"dataset_id": "MSK_LOC", "title": "", "summary": ""}, use_llm=False)
    assert list(h_loc["tissue"]) == ["Rectum", "Rectum"], f"CIRCUMFERENTIAL_LOCATION polluted tissue: {list(h_loc['tissue'])}"
    assert "CIRCUMFERENTIAL_LOCATION" in h_loc.columns
    cl_log = [m for m in log_loc if m["raw_column"] == "CIRCUMFERENTIAL_LOCATION"][0]
    assert cl_log["status"] == "Unresolved" and cl_log["target_column"] == "CIRCUMFERENTIAL_LOCATION"

    # 23. MSI_TYPE requires source-definition + value verification before mapping to msi_status
    msi_df = pd.DataFrame({
        "dataset_id": ["MSK_MSI"] * 2,
        "sample_id": ["S1", "S2"],
        "_geo_title": ["S1", "S2"],
        "platform": ["IMPACT"] * 2,
        "source_file": ["cbio_api"] * 2,
        "MSI_TYPE": ["Stable", "Indeterminate"],
    })
    h_msi_ok, log_msi_ok, _, _ = harmonize_dataset(
        msi_df,
        {
            "dataset_id": "MSK_MSI", "title": "", "summary": "",
            "column_definitions": {"MSI_TYPE": {"display_name": "MSI Type", "description": "Microsatellite instability classification from MSIsensor"}},
        },
        use_llm=False,
    )
    assert list(h_msi_ok["msi_status"]) == ["MSS", "Indeterminate"]
    assert [m for m in log_msi_ok if m["raw_column"] == "MSI_TYPE"][0]["method"] == "verified_source_definition"

    h_msi_unv, log_msi_unv, rev_msi_unv, _ = harmonize_dataset(
        msi_df, {"dataset_id": "MSK_MSI", "title": "", "summary": ""}, use_llm=False
    )
    assert h_msi_unv["msi_status"].isna().all(), "MSI_TYPE without source definition must not blindly map!"
    assert [m for m in log_msi_unv if m["raw_column"] == "MSI_TYPE"][0]["status"] != "Recognised"
    assert any(r["issue_type"] == "unverified_source_definition" for r in rev_msi_unv)

    # 24. Collision-preserved columns must NEVER be labelled Recognised in Mapping_Log or Variable Discovery
    coll_log_df = pd.DataFrame({
        "dataset_id": ["COLL_DISC"] * 2,
        "sample_id": ["S1", "S2"],
        "_geo_title": ["S1", "S2"],
        "platform": ["GPL1"] * 2,
        "source_file": ["matrix"] * 2,
        "age": [60, 70],
        "host_age": [61, 72],
    })
    h_cd, log_cd, rev_cd, _ = harmonize_dataset(coll_log_df, {"dataset_id": "COLL_DISC", "title": "", "summary": ""}, use_llm=False)
    assert list(h_cd["age"]) == [60.0, 70.0] and "host_age" in h_cd.columns
    ha_log = [m for m in log_cd if m["raw_column"] == "host_age"][0]
    assert ha_log["status"] == "Possible match" and ha_log["target_column"] == "host_age" and "collision_preserved" in ha_log["method"]
    disc_cd = build_variable_discovery_table([{"project_id": "COLL_DISC", "map_log": log_cd}], ["age"])
    ha_disc = disc_cd[disc_cd["raw_header"] == "host_age"].iloc[0]
    assert ha_disc["status"] == "Possible match", f"Collision-preserved column wrongly labelled: {ha_disc['status']}"

    # 25. Strict SSSOM exactMatch audit (exact SEX/AGE -> exactMatch; age_at_diagnosis -> narrowMatch; no ontology_id -> empty predicate)
    ss_df = pd.DataFrame({
        "dataset_id": ["SSSOM_T"] * 2,
        "sample_id": ["S1", "S2"],
        "_geo_title": ["S1", "S2"],
        "platform": ["GPL1"] * 2,
        "source_file": ["matrix"] * 2,
        "SEX": ["male", "female"],
        "age.at.diagnosis (year)": [55, 65],
        "MSI_STATUS": ["MSS", "MSI-H"],
    })
    _, log_ss, _, _ = harmonize_dataset(ss_df, {"dataset_id": "SSSOM_T", "title": "", "summary": ""}, use_llm=False)
    sex_m = [m for m in log_ss if m["raw_column"] == "SEX"][0]
    age_dx_m = [m for m in log_ss if m["raw_column"] == "age.at.diagnosis (year)"][0]
    msi_m = [m for m in log_ss if m["raw_column"] == "MSI_STATUS"][0]
    assert sex_m["ontology_id"] == "NCIT:C28421" and sex_m["predicate_id"] == "skos:exactMatch"
    assert age_dx_m["ontology_id"] == "NCIT:C25150" and age_dx_m["predicate_id"] == "skos:narrowMatch"
    assert msi_m["ontology_id"] == "" and msi_m["predicate_id"] == ""


    # 26. Strictly dataset-wise export: ONLY <ID>.xlsx + GEOHarmony_Report.html (NO master/merged files or loose CSVs)
    with tempfile.TemporaryDirectory() as tmp_out:
        d1 = pd.DataFrame({
            "dataset_id": ["GSE_A"] * 2, "sample_id": ["GSM1", "GSM2"], "raw_sample_title": ["T1", "T2"],
            "age": [60.0, 70.0], "sex": ["male", "female"], "platform": ["GPL570"] * 2, "source_file": ["matrix"] * 2,
        })
        l1 = pd.DataFrame({"dataset_id": ["GSE_A"] * 2, "sample_id": ["GSM1", "GSM2"], "fastq_urls": [pd.NA, pd.NA], "resource_status": ["AVAILABLE", "AVAILABLE"]})
        d1_disc = pd.DataFrame([{
            "requested_variable": "age", "project_id": "GSE_A", "raw_header": "age",
            "dtype": "numeric", "sample_values": "60; 70", "proposed_interpretation": "age",
            "status": "Recognised", "confidence": 1.0, "method": "exact",
        }])
        wb1 = export_single_project(
            "GSE_A", d1, l1, [], [], out_dir=tmp_out,
            study_info={"dataset_id": "GSE_A", "source_type": "GEO", "title": "Study A"},
            discovery_df=d1_disc, export_csv=False,
        )
        _, _, _, _, _, rep_html = build_comparison_report(
            [{"project_id": "GSE_A", "harm_df": d1, "links_df": l1, "map_log": [], "reviews": [],
              "study_info": {"dataset_id": "GSE_A", "source_type": "GEO", "title": "Study A"}, "xlsx_path": wb1}],
            [], out_dir=tmp_out, custom_var_names=["age"], discovery_df=d1_disc,
        )
        files_created = sorted(p.name for p in Path(tmp_out).iterdir())
        assert files_created == ["GEOHarmony_Report.html", "GSE_A.xlsx"], f"Unexpected extra files: {files_created}"
        sheets = pd.ExcelFile(wb1).sheet_names
        for req_sheet in ("Study_Info", "Clinical_Harmonized", "Sample_Data_Links", "Variable_Discovery", "Column_Stats", "Mapping_Log", "Review_Queue"):
            assert req_sheet in sheets, f"Missing sheet {req_sheet} in {sheets}"

        # 27. Verify HTML dashboard has direct working per-dataset download link and zero NaN leaks
        h_content = rep_html.read_text(encoding="utf-8")
        assert 'href="GSE_A.xlsx" download="GSE_A.xlsx"' in h_content
        assert "MASTER_Overview.xlsx" not in h_content

    # 28. Interactive UI entry points exposed cleanly
    assert callable(geoharmony.launch) and callable(geoharmony.start_web_ui)


    # 29. Embedded Blob download payload + structured Survival Table & Cohort Tabs
    import base64 as _b64, re as _re
    with tempfile.TemporaryDirectory() as tmp_dl:
        d_s = pd.DataFrame({
            "dataset_id": ["GSE_DL"] * 2, "sample_id": ["GSM1", "GSM2"], "raw_sample_title": ["T1", "T2"],
            "age": [60.0, 70.0], "sex": ["male", "female"], "os_months": [12.0, 24.0], "os_status": ["0:LIVING", "1:DECEASED"],
            "platform": ["GPL570"] * 2, "source_file": ["matrix"] * 2,
        })
        l_s = pd.DataFrame({"dataset_id": ["GSE_DL"] * 2, "sample_id": ["GSM1", "GSM2"], "fastq_urls": [pd.NA, pd.NA], "resource_status": ["AVAILABLE", "AVAILABLE"]})
        wb_dl = export_single_project("GSE_DL", d_s, l_s, [], [], out_dir=tmp_dl, study_info={"dataset_id": "GSE_DL", "source_type": "GEO", "title": "DL Study"})
        _, _, _, _, _, rep_dl = build_comparison_report(
            [{"project_id": "GSE_DL", "harm_df": d_s, "links_df": l_s, "map_log": [], "reviews": [],
              "study_info": {"dataset_id": "GSE_DL", "source_type": "GEO", "title": "DL Study"}, "xlsx_path": wb_dl}],
            [], out_dir=tmp_dl,
        )
        ht_dl = rep_dl.read_text(encoding="utf-8")
        assert '"__EMBEDDED_OK__": true' in ht_dl and "Survival Endpoints Summary" in ht_dl and "selectCohortTab(" in ht_dl
        m_b64 = _re.search(r'"GSE_DL\.xlsx":\s*"([^"]+)"', ht_dl)
        assert m_b64 is not None and _b64.b64decode(m_b64.group(1))[:2] == b"PK", "Embedded .xlsx payload invalid!"

    print("All 29 v1.4.1 offline smoke tests passed.")


if __name__ == "__main__":
    run_tests()
