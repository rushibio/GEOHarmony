"""Offline regression checks for GEOHarmony v1.2."""
import pandas as pd
from geoharmony.cli import classify_accession
from geoharmony.harmonize import (
    _extract_patient_id_by_regex,
    _infer_sample_type_from_text,
    _is_id_like_column,
    _normalize_stage,
)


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

    # 3. Paired patient stem guard (must strip -1/-2 when collapsing to paired patients)
    titles = pd.Series([
        "primary colorectal cancer AMC_2-1",
        "normal colon AMC_2-2",
        "primary colorectal cancer AMC_3-1",
        "normal colon AMC_3-2",
    ])
    pts = _extract_patient_id_by_regex(titles, r"(AMC_\d+-\d+)")
    assert pts is not None and sorted(pts.unique().tolist()) == ["AMC_2", "AMC_3"], f"Unexpected pts: {list(pts)}"

    # 4. Composite sample_type priority (Normal beats cancer in same title)
    st = list(_infer_sample_type_from_text(pd.Series([
        "Colorectal cancer Patient 1, Tumor, Right Side colon cancer",
        "Colorectal cancer Patient 10, Normal, Left Side colon cancer",
    ])))
    assert st == ["primary_tumor", "normal_control"], f"Unexpected sample_type: {st}"

    # 5. Pass 2 ID lock (must protect ID columns while allowing low-cardinality mutation columns)
    assert _is_id_like_column("raw_sample_title", pd.Series([f"S_{i}" for i in range(20)]))
    assert _is_id_like_column("custom_code", pd.Series([f"PT_{i}" for i in range(20)]))
    assert not _is_id_like_column("kras.mutation", pd.Series(["WT", "M"] * 10))

    print("All v1.2 offline smoke tests passed.")


if __name__ == "__main__":
    run_tests()
