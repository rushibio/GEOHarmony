import os

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "")


def get_cache_dir() -> str:
    return os.getenv("GEOHARMONY_CACHE_DIR", "geoharmony_cache")


UNIVERSAL_CORE = [
    "dataset_id",
    "sample_id",
    "patient_id",
    "disease",
    "tissue",
    "sample_type",
    "age",
    "sex",
    "treatment",
    "outcome",
    "platform",
    "source_file",
]

ONCOLOGY_EXTRAS = [
    "histology",
    "stage",
    "grade",
    "msi_status",
    "tmb_value",
    "pd_l1_status",
    "hrd_status",
    "mrd_status",
    "ctdna_status",
    "treatment_response",
    "os_months",
    "os_status",
    "dss_months",
    "dss_status",
    "pfs_months",
    "pfs_status", "dfs_months", "dfs_status", "rfs_months", "rfs_status",
]

CORE_SCHEMA = (
    UNIVERSAL_CORE[:-2]
    + ONCOLOGY_EXTRAS
    + ["platform", "source_file"]
)

PROFILES = {
    "oncology": CORE_SCHEMA,
    "general": UNIVERSAL_CORE,
}

# Pure clinical fields counted in MASTER_Project_Summary (excludes boilerplate/IDs)
REAL_CLINICAL_FIELDS = {
    "age", "sex", "histology", "stage", "grade", "msi_status", "tmb_value",
    "pd_l1_status", "hrd_status", "mrd_status", "ctdna_status", "treatment",
    "treatment_response", "outcome", "os_months", "os_status",
    "dss_months", "dss_status", "pfs_months", "pfs_status", "dfs_months", "dfs_status", "rfs_months", "rfs_status",
}

MISSING_TOKENS = {
    "", "na", "n/a", "nan", "none", "null", "nd", "n.d.", "n/d",
    "not available", "not applicable", "not reported", "not determined",
    "not collected", "unknown", "unk", "missing", "-", "--", ".", "?",
}

NEVER_CACHE_HEADERS = {
    "group", "groups", "status", "type", "class", "value", "values",
    "label", "labels", "category", "factor", "condition", "characteristics",
    "description", "note", "notes", "info", "data", "cluster", "subtype",
    "outcome", "event", "time", "score", "level", "marker",
    "source_name", "source_name_ch1", "source_name_ch2",
}

MULTI_VALUE_TARGETS = {"treatment", "treatment_response", "histology", "tissue"}

HEADER_RULES = [
    (r"^(?:pfs|progression_free(?:_survival)?)_?(?:time|month|mo|day|year|yr|delay)s?$", "pfs_months"),
    (r"^(?:pfs|progression_free(?:_survival)?)_?(?:status|event|cens(?:or)?)$", "pfs_status"),
    (r"^(?:dfs|disease_free(?:_survival)?)_?(?:time|month|mo|day|year|yr|delay)s?$", "dfs_months"),
    (r"^(?:dfs|disease_free(?:_survival)?)_?(?:status|event|cens(?:or)?)$", "dfs_status"),
    (r"^(?:rfs|relapse_free(?:_survival)?|recurrence_free(?:_survival)?)_?(?:time|month|mo|day|year|yr|delay)s?$", "rfs_months"),
    (r"^(?:rfs|relapse_free(?:_survival)?|recurrence_free(?:_survival)?)_?(?:status|event|cens(?:or)?)$", "rfs_status"),

    (r"^(patient|subject|case|donor|individual)_(id|code|no|num|name|number)?$", "patient_id"),
    (r"^(disease|disease_state|diagnosis|cancer_type|tumor_type)$", "disease"),
    (r"^(tissue|organ|anatomical_site|biopsy_site|tumor_location|location|site|organism_part)$", "tissue"),
    (r"^(sample_type|specimen_type|tissue_type|tumor_normal|cell_type)$", "sample_type"),
    (r"^(histolog\w*|pathology|morphology|adenocarcinoma)$", "histology"),
    (r"^(age|age_diag|patient_age|host_age|age_at_(diagnosis|surgery|collection|baseline|enrollment))(_(year|years|yr|yrs))?$", "age"),
    (r"^(sex|gender|host_sex)$", "sex"),
    (r"^(stage|ajcc_stage|tnm_stage|clinical_stage|pathologic_stage|tumor_stage|dukes_?stage|disease_stage)$", "stage"),
    (r"^(grade|tumor_grade|histologic_grade|differentiation)$", "grade"),
    (r"^(msi|msi_status|microsatellite_(status|instability)|mmr_status|dmmr)$", "msi_status"),
    (r"^(tmb|tumor_mutational_burden|mutation_load)$", "tmb_value"),
    (r"^(pd_?l1|pd_?l1_status|cd274_status)$", "pd_l1_status"),
    (r"^(hrd|hrd_status|homologous_recombination_deficiency)$", "hrd_status"),
    (r"^(mrd|mrd_status|minimal_residual_disease)$", "mrd_status"),
    (r"^(ctdna|ctdna_status|circulating_tumor_dna)$", "ctdna_status"),
    (r"^(treatment|therapy|regimen|chemotherapy(_adjuvant|_neoadjuvant)?|adjchem|adjuvant_therapy|neoadjuvant_therapy|drug)$", "treatment"),
    (r"^(response|treatment_response|recist|pathologic_response|trg)$", "treatment_response"),
    (r"^(os|overall_survival)_(time|delay|months|days|years|duration|follow_up_time)(_(months|days|years))?$", "os_months"),
    (r"^(os|overall_survival|overall)_(status|event|censor|cens)(\w*)?$|^(vital_status)$", "os_status"),
    (r"^(dss|css|disease_specific_survival|cancer_specific_survival)_(time|delay|months|days|years|duration|follow_up_time)(_(months|days|years))?$", "dss_months"),
    (r"^(dss|css|disease_specific_survival|cancer_specific_survival)_(status|event|censor|cens)(\w*)?$", "dss_status"),
]

SEX_MAP = {
    "m": "male", "male": "male", "man": "male", "xy": "male",
    "f": "female", "female": "female", "woman": "female", "xx": "female",
}

MSI_MAP = {
    "msi-h": "MSI-H", "msih": "MSI-H", "msi high": "MSI-H", "msi-high": "MSI-H",
    "dmmr": "MSI-H", "instable": "MSI-H", "msi": "MSI",
    "msi-l": "MSI-L", "msil": "MSI-L", "msi low": "MSI-L", "msi-low": "MSI-L",
    "mss": "MSS", "pmmr": "MSS", "stable": "MSS", "microsatellite stable": "MSS",
}

MAX_SUPP_FILE_MB = 25.0
SKIP_EXTENSIONS = (
    ".bam", ".bai", ".fastq", ".fq", ".sra", ".idat", ".cel",
    ".h5", ".h5ad", ".mtx", ".bed", ".wig", ".bw", ".bigwig",
    ".vcf", ".bcf", ".maf", ".png", ".jpg", ".pdf", ".rds", ".rdata",
)
MATRIX_NAME_HINTS = (
    "count", "counts", "fpkm", "rpkm", "tpm", "cpm", "norm",
    "expression", "expr", "matrix", "beta", "signal", "intensity",
    "raw_data", "raw.tar", "abundance", "deg", "deseq", "umi",
)

TECHNICAL_BOILERPLATE_COLS = {
    "dataset_id", "sample_id", "raw_sample_title", "patient_id", "inferred_patient_id",
    "platform", "source_file", "molecule_ch1", "molecule_ch2", "treatment_protocol_ch1",
    "source_name_ch1", "biosamplemodel", "ncbi_submission_package", "submission_package",
    "package", "organism", "scientific_name", "taxon_id", "insdc secondary accession",
    "insdc center name", "insdc first public", "insdc last update", "insdc status",
    "submitter handle", "biospecimen repository", "biospecimen repository sample id",
    "submitted sample id", "gap_accession", "gap_consent_code", "gap_consent_short_name",
    "gap_sample_id", "gap_subject_id", "study name", "study design", "sample_count",
}
