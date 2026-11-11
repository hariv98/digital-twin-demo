import numpy as np
import pytest

from src.emr_pipeline.deidentify import (
    PHI_DEMOGRAPHIC_FIELDS,
    PHI_EXTENSION_URLS,
    known_identifier_strings,
)
from src.emr_pipeline.demographics_summary import age_in_years, extract_sex
from src.emr_pipeline.embedding import EMBEDDING_DIM
from src.emr_pipeline.fhir_loader import discover_patient_bundles, load_patient_bundle
from src.emr_pipeline.missing_data import detect_missing_emr_data
from src.emr_pipeline.models import ClinicalEvent, ClinicalNote
from src.emr_pipeline.pipeline import run_emr_pipeline_for_patient
from src.emr_pipeline.summary import summarize_clinical_events

RAW_DIR = "data/raw/emr"
NOTES_DIR = "data/raw/emr_notes"


@pytest.fixture(scope="module")
def bundle_paths():
    paths = discover_patient_bundles(RAW_DIR)
    assert len(paths) == 5, f"expected 5 synthetic patients in {RAW_DIR}, found {len(paths)}"
    return paths


@pytest.fixture(scope="module")
def pipeline_results(bundle_paths):
    return [run_emr_pipeline_for_patient(p, notes_dir=NOTES_DIR) for p in bundle_paths]


@pytest.fixture(scope="module")
def raw_records(bundle_paths):
    # Loaded separately, pre-de-identification, purely so the de-id assertions below have
    # ground-truth identifiers to check against.
    return {path: load_patient_bundle(path, "test-raw", notes_dir=NOTES_DIR) for path in bundle_paths}


@pytest.mark.slow
def test_five_patients_processed(pipeline_results):
    assert len(pipeline_results) == 5


@pytest.mark.slow
@pytest.mark.parametrize("index", range(5))
def test_clinical_state_vector_nonempty_and_correctly_shaped(pipeline_results, index):
    vector = pipeline_results[index]["clinical_state_vector"]
    assert vector.shape == (EMBEDDING_DIM,)
    assert np.any(vector != 0)


@pytest.mark.slow
@pytest.mark.parametrize("index", range(5))
def test_traceability_fields_present(pipeline_results, index):
    result = pipeline_results[index]
    assert result["patient_id"]
    assert result["pipeline_version"]
    for event in result["timeline"]:
        assert event.patient_id == result["patient_id"]
        assert event.pipeline_version == result["pipeline_version"]


@pytest.mark.slow
@pytest.mark.parametrize("index", range(5))
def test_no_phi_fields_remain_after_deidentification(pipeline_results, bundle_paths, raw_records, index):
    result = pipeline_results[index]
    raw = raw_records[bundle_paths[index]]

    demographics = result["demographics"]
    for field in PHI_DEMOGRAPHIC_FIELDS:
        assert field not in demographics
    extension_urls = {ext.get("url") for ext in demographics.get("extension", [])}
    assert extension_urls.isdisjoint(PHI_EXTENSION_URLS)

    deny_terms = known_identifier_strings(raw.demographics)
    combined_note_text = " ".join(note.text.lower() for note in result["notes"])
    for term in deny_terms:
        assert term.lower() not in combined_note_text, (
            f"PHI value {term!r} leaked into notes for patient {result['patient_id']}"
        )


# ---------------------------------------------------------------------------
# summary.py -- labeled clinical summary (diagnoses/medications/symptoms), not the opaque
# clinical_state_vector
# ---------------------------------------------------------------------------


def test_summarize_clinical_events_groups_and_dedupes_by_type():
    timeline = [
        ClinicalEvent("p1", "v1", "diagnosis", "Essential hypertension (disorder)", source="structured"),
        ClinicalEvent("p1", "v1", "diagnosis", "Essential hypertension (disorder)", source="structured"),  # exact dup
        ClinicalEvent("p1", "v1", "medication", "Metformin 500 MG Oral Tablet", source="structured"),
        ClinicalEvent("p1", "v1", "medication", "metformin", source="note"),  # case-insensitive dup
        ClinicalEvent("p1", "v1", "symptom", "back pain", source="note"),
        ClinicalEvent("p1", "v1", "lab", "Glucose [Mass/volume] in Blood: 104.98 mg/dL", source="structured"),
    ]

    summary = summarize_clinical_events(timeline)

    assert summary == {
        "diagnoses": ["Essential hypertension (disorder)"],
        "medications": ["Metformin 500 MG Oral Tablet"],  # kept the first-seen casing
        "symptoms": ["back pain"],
    }
    assert "labs" not in summary  # too verbose/numeric to compress into a label list


def test_summarize_clinical_events_excludes_note_derived_diagnoses_and_medications():
    """Note-derived diagnosis/medication matches come from a "first significant word" heuristic
    that occasionally produces a generic non-clinical word (see summary.py's docstring) --
    only structured (FHIR-coded) diagnosis/medication text should be surfaced."""
    timeline = [
        ClinicalEvent("p1", "v1", "diagnosis", "index", source="note"),  # the noisy heuristic artifact
        ClinicalEvent("p1", "v1", "diagnosis", "Body mass index 30+ - obesity (finding)", source="structured"),
        ClinicalEvent("p1", "v1", "symptom", "headache", source="note"),  # symptoms are exempt from the filter
    ]

    summary = summarize_clinical_events(timeline)

    assert summary["diagnoses"] == ["Body mass index 30+ - obesity (finding)"]
    assert "index" not in summary["diagnoses"]
    assert summary["symptoms"] == ["headache"]


@pytest.mark.slow
def test_run_emr_pipeline_for_patient_includes_labeled_clinical_summary(pipeline_results):
    """End-to-end, real pipeline output: clinical_summary sits alongside the opaque
    clinical_state_vector, and at least one real patient has non-trivial extracted content."""
    assert any(
        result["clinical_summary"]["diagnoses"] or result["clinical_summary"]["medications"]
        for result in pipeline_results
    )
    for result in pipeline_results:
        assert set(result["clinical_summary"].keys()) == {"diagnoses", "medications", "symptoms"}


# ---------------------------------------------------------------------------
# missing_data.py -- detection and flagging, never imputation (imputed is always False)
# ---------------------------------------------------------------------------


def test_detect_missing_emr_data_flags_each_absent_event_type_and_no_notes():
    timeline = [ClinicalEvent("p1", "v1", "medication", "Metformin", source="structured")]

    result = detect_missing_emr_data(timeline, notes=[])

    assert result["flagged"] is True
    assert result["imputed"] is False
    assert "no diagnosis events extracted" in result["missing"]
    assert "no symptom events extracted" in result["missing"]
    assert "no medication events extracted" not in result["missing"]  # one medication IS present
    assert "no free-text clinical notes found" in result["missing"]


def test_detect_missing_emr_data_flags_nothing_when_everything_present():
    timeline = [
        ClinicalEvent("p1", "v1", "diagnosis", "Essential hypertension (disorder)", source="structured"),
        ClinicalEvent("p1", "v1", "medication", "Metformin", source="structured"),
        ClinicalEvent("p1", "v1", "symptom", "back pain", source="note"),
    ]
    notes = [ClinicalNote(patient_id="p1", pipeline_version="v1", date=None, text="some note text")]

    result = detect_missing_emr_data(timeline, notes)

    assert result == {"missing": [], "flagged": False, "imputed": False}


@pytest.mark.slow
def test_run_emr_pipeline_for_patient_includes_missing_data(pipeline_results):
    """End-to-end, real pipeline output: every result carries a missing_data key, always with
    imputed=False (detection/flagging only, this project never fills in a missing EMR value)."""
    for result in pipeline_results:
        assert set(result["missing_data"].keys()) == {"missing", "flagged", "imputed"}
        assert result["missing_data"]["imputed"] is False


# ---------------------------------------------------------------------------
# demographics_summary.py -- age in years and sex, computed once from a raw birthDate that
# never gets persisted anywhere itself (see that module's own docstring).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "birth_date,as_of,expected_age",
    [
        ("1990-06-15", "2020-06-15", 30),  # exact birthday
        ("1990-06-15", "2020-06-14", 29),  # the day before their birthday this year
        ("1990-06-15", "2020-06-16", 30),  # the day after
        ("1990-06-15", "1990-06-15", 0),  # born on the reference date itself
        ("1990", "2020-06-15", 30),  # partial birthDate (year only, FHIR allows this)
        ("1990-06-15", "2020-06-15T08:23:13-04:00", 30),  # full datetime reference
        (None, "2020-06-15", None),  # no birthDate at all
        ("1990-06-15", None, None),  # no reference date at all
        ("not-a-date", "2020-06-15", None),  # malformed birthDate
        ("1990-06-15", "1980-01-01", None),  # reference date before birth -- nonsensical, not negative
    ],
)
def test_age_in_years(birth_date, as_of, expected_age):
    assert age_in_years(birth_date, as_of) == expected_age


def test_extract_sex_prefers_birthsex_extension_over_gender():
    demographics = {
        "gender": "female",
        "extension": [
            {"url": "http://hl7.org/fhir/us/core/StructureDefinition/us-core-birthsex", "valueCode": "F"}
        ],
    }
    assert extract_sex(demographics) == "F"


def test_extract_sex_falls_back_to_gender_when_no_birthsex_extension():
    assert extract_sex({"gender": "male", "extension": []}) == "male"
    assert extract_sex({"gender": "male"}) == "male"


def test_extract_sex_returns_none_when_neither_is_present():
    assert extract_sex({}) is None


# ---------------------------------------------------------------------------
# pipeline.py -- age/resource_id annotation and the demographics_summary that replaces needing
# a persisted birthDate anywhere downstream
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_run_emr_pipeline_for_patient_never_returns_a_birth_date(pipeline_results):
    """The actual privacy guarantee this phase is built on: birthDate is read once, used only
    for age math inside the pipeline function, and never appears in anything it returns."""
    for result in pipeline_results:
        assert "birthDate" not in result["demographics"]


@pytest.mark.slow
def test_run_emr_pipeline_for_patient_includes_demographics_summary(pipeline_results):
    for result in pipeline_results:
        summary = result["demographics_summary"]
        assert set(summary.keys()) == {"sex", "current_age_years"}
        assert summary["sex"] is not None  # every Synthea Patient resource has a gender
        assert isinstance(summary["current_age_years"], int)
        assert 0 <= summary["current_age_years"] <= 120


@pytest.mark.slow
def test_run_emr_pipeline_for_patient_annotates_event_ages_and_resource_ids(pipeline_results):
    for result in pipeline_results:
        dated_structured_events = [e for e in result["timeline"] if e.source == "structured" and e.date]
        assert dated_structured_events  # sanity: every real patient has at least one
        for event in dated_structured_events:
            assert event.age_at_event_years is not None
            assert 0 <= event.age_at_event_years <= 120
            assert event.resource_id  # every structured FHIR resource has an .id


@pytest.mark.slow
def test_run_emr_pipeline_for_patient_annotates_note_ages_and_resource_ids(pipeline_results):
    for result in pipeline_results:
        dated_notes = [n for n in result["notes"] if n.date]
        assert dated_notes  # sanity: every real patient has at least one dated note
        for note in dated_notes:
            assert note.age_at_note_years is not None
            assert 0 <= note.age_at_note_years <= 120
        # At least one note per patient came straight from a FHIR DocumentReference (not the
        # C-CDA merge, which has no resource_id to carry forward) and so has a resource_id.
        assert any(n.resource_id for n in result["notes"])
