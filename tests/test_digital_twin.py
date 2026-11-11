import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.base import Base
from src.digital_twin.assembly import assemble_and_store_twin
from src.digital_twin.clinical_evidence import (
    get_clean_clinical_events,
    get_clinical_event_by_id,
    get_clinical_events,
    get_clinical_note_by_id,
    get_clinical_notes,
    persist_clinical_events,
)
from src.digital_twin.patient_summary import (
    build_patient_summary,
    build_patient_timeline,
    summarize_conditions,
    summarize_data_gaps,
)
from src.digital_twin.retrieval import get_twin, get_twin_domain, search_twins
from src.emr_pipeline.models import ClinicalEvent, ClinicalNote


@pytest.fixture
def db():
    """A fresh in-memory SQLite database per test -- isolated from the project's real
    data/processed/twin.db."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


PATIENT_ID = "patient-001"

EMR_SUMMARY_V1 = {"diagnoses": ["Fibromyalgia"], "medications": ["Metformin"], "symptoms": ["back pain"]}
GENOMIC_SUMMARY_V1 = {"pathway_scores": {"Drug metabolism": 1.5}, "ancestry_pcs": [0.1, -0.2]}
WEARABLE_SUMMARY_V1 = {
    "mean_activation_score": 0.42,
    "max_activation_score": 0.6,
    "num_windows": 3,
    "interpretation": "moderate autonomic/stress activation",
}


def _twin_v1(db):
    return assemble_and_store_twin(
        db,
        patient_id=PATIENT_ID,
        emr_embedding=np.array([1.0, 2.0, 3.0]),
        emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY_V1,
        genomic_embedding=np.array([4.0, 5.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY_V1,
        wearable_embedding=np.array([6.0, 7.0, 8.0, 9.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY_V1,
    )


def test_stored_twin_contains_all_three_embeddings_labeled_by_source(db):
    twin = _twin_v1(db)

    assert twin.emr_embedding == [1.0, 2.0, 3.0]
    assert twin.emr_pipeline_version == "emr-v0.1.0"

    assert twin.genomic_embedding == [4.0, 5.0]
    assert twin.genomic_pipeline_version == "genomics-v0.1.0"

    assert twin.wearable_embedding == [6.0, 7.0, 8.0, 9.0]
    assert twin.wearable_pipeline_version == "wearable-v0.1.0"

    # Round-trip through storage and back via get_twin, not just the in-memory object.
    fetched = get_twin(db, PATIENT_ID)
    assert fetched.emr_embedding == [1.0, 2.0, 3.0]
    assert fetched.genomic_embedding == [4.0, 5.0]
    assert fetched.wearable_embedding == [6.0, 7.0, 8.0, 9.0]


def test_stored_twin_contains_labeled_clinical_summary_per_domain(db):
    twin = _twin_v1(db)

    assert twin.emr_summary == EMR_SUMMARY_V1
    assert twin.genomic_summary == GENOMIC_SUMMARY_V1
    assert twin.wearable_summary == WEARABLE_SUMMARY_V1

    # Round-trips through storage, not just the in-memory object.
    fetched = get_twin(db, PATIENT_ID)
    assert fetched.emr_summary == EMR_SUMMARY_V1
    assert fetched.genomic_summary == GENOMIC_SUMMARY_V1
    assert fetched.wearable_summary == WEARABLE_SUMMARY_V1


def test_second_version_does_not_delete_or_alter_first(db):
    v1 = _twin_v1(db)
    assert v1.version == 1

    v2 = assemble_and_store_twin(
        db,
        patient_id=PATIENT_ID,
        emr_embedding=np.array([10.0, 20.0, 30.0]),
        emr_pipeline_version="emr-v0.2.0",
        emr_summary={"diagnoses": ["Essential hypertension"], "medications": [], "symptoms": []},
        genomic_embedding=np.array([40.0, 50.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY_V1,
        wearable_embedding=np.array([60.0, 70.0, 80.0, 90.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY_V1,
    )
    assert v2.version == 2

    # The first version is still present and untouched.
    fetched_v1 = get_twin(db, PATIENT_ID, version=1)
    assert fetched_v1 is not None
    assert fetched_v1.emr_embedding == [1.0, 2.0, 3.0]
    assert fetched_v1.emr_pipeline_version == "emr-v0.1.0"
    assert fetched_v1.emr_summary == EMR_SUMMARY_V1

    fetched_v2 = get_twin(db, PATIENT_ID, version=2)
    assert fetched_v2.emr_embedding == [10.0, 20.0, 30.0]
    assert fetched_v2.emr_pipeline_version == "emr-v0.2.0"
    assert fetched_v2.emr_summary == {"diagnoses": ["Essential hypertension"], "medications": [], "symptoms": []}

    # Both rows genuinely exist side by side.
    assert db.query(type(v1)).filter_by(patient_id=PATIENT_ID).count() == 2

    # Default (no version given) retrieval returns the latest.
    assert get_twin(db, PATIENT_ID).version == 2


def test_domain_filtered_retrieval_returns_only_requested_domain(db):
    _twin_v1(db)

    genomic_only = get_twin_domain(db, PATIENT_ID, "genomic")
    assert genomic_only["domain"] == "genomic"
    assert genomic_only["embedding"] == [4.0, 5.0]
    assert genomic_only["pipeline_version"] == "genomics-v0.1.0"
    assert genomic_only["summary"] == GENOMIC_SUMMARY_V1
    assert "emr_embedding" not in genomic_only
    assert "wearable_embedding" not in genomic_only
    assert set(genomic_only.keys()) == {
        "patient_id",
        "version",
        "domain",
        "pipeline_version",
        "embedding",
        "summary",
        "source_id",
        "missing_data",
    }
    assert genomic_only["source_id"] is None  # _twin_v1() doesn't pass one
    assert genomic_only["missing_data"] is None  # _twin_v1() doesn't pass one

    emr_only = get_twin_domain(db, PATIENT_ID, "emr")
    assert emr_only["embedding"] == [1.0, 2.0, 3.0]
    assert emr_only["pipeline_version"] == "emr-v0.1.0"
    assert emr_only["summary"] == EMR_SUMMARY_V1

    wearable_only = get_twin_domain(db, PATIENT_ID, "wearable")
    assert wearable_only["embedding"] == [6.0, 7.0, 8.0, 9.0]
    assert wearable_only["pipeline_version"] == "wearable-v0.1.0"
    assert wearable_only["summary"] == WEARABLE_SUMMARY_V1


def test_domain_filtered_retrieval_includes_source_id_when_recorded(db):
    assemble_and_store_twin(
        db,
        patient_id=PATIENT_ID,
        emr_embedding=np.array([1.0, 2.0, 3.0]),
        emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY_V1,
        emr_source_id="synthea-uuid-123",
        genomic_embedding=np.array([4.0, 5.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY_V1,
        genomic_source_id="HG00096",
        wearable_embedding=np.array([6.0, 7.0, 8.0, 9.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY_V1,
        wearable_source_id="S1",
    )

    assert get_twin_domain(db, PATIENT_ID, "emr")["source_id"] == "synthea-uuid-123"
    assert get_twin_domain(db, PATIENT_ID, "genomic")["source_id"] == "HG00096"
    assert get_twin_domain(db, PATIENT_ID, "wearable")["source_id"] == "S1"


def test_domain_filtered_retrieval_includes_missing_data_when_recorded(db):
    emr_missing = {"missing": ["no free-text clinical notes found"], "flagged": True, "imputed": False}
    genomic_missing = {"missing": [], "flagged": False, "imputed": False}
    wearable_missing = {"missing": ["missing session(s): Midterm 2"], "flagged": True, "imputed": False}

    assemble_and_store_twin(
        db,
        patient_id=PATIENT_ID,
        emr_embedding=np.array([1.0, 2.0, 3.0]),
        emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY_V1,
        emr_missing_data=emr_missing,
        genomic_embedding=np.array([4.0, 5.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY_V1,
        genomic_missing_data=genomic_missing,
        wearable_embedding=np.array([6.0, 7.0, 8.0, 9.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY_V1,
        wearable_missing_data=wearable_missing,
    )

    assert get_twin_domain(db, PATIENT_ID, "emr")["missing_data"] == emr_missing
    assert get_twin_domain(db, PATIENT_ID, "genomic")["missing_data"] == genomic_missing
    assert get_twin_domain(db, PATIENT_ID, "wearable")["missing_data"] == wearable_missing


def test_domain_filtered_retrieval_rejects_unknown_domain(db):
    _twin_v1(db)
    with pytest.raises(ValueError):
        get_twin_domain(db, PATIENT_ID, "not_a_real_domain")


def test_get_twin_returns_none_for_unknown_patient(db):
    assert get_twin(db, "no-such-patient") is None
    assert get_twin_domain(db, "no-such-patient", "emr") is None


# ---------------------------------------------------------------------------
# search_twins() -- a narrow, whitelisted field search across the latest version of every
# stored twin (api/main.py's GET /patients/search is built directly on this).
# ---------------------------------------------------------------------------


SEARCH_PATIENT_B = "patient-002"
EMR_SUMMARY_B = {"diagnoses": ["Essential hypertension"], "medications": ["Lisinopril"], "symptoms": []}
GENOMIC_SUMMARY_B = {"pathway_scores": {"Drug metabolism": 0.2}, "ancestry_pcs": [0.0, 0.0]}
WEARABLE_SUMMARY_B = {
    "mean_activation_score": 0.1,
    "max_activation_score": 0.2,
    "num_windows": 2,
    "interpretation": "low autonomic/stress activation",
}


def _twin_b(db):
    return assemble_and_store_twin(
        db,
        patient_id=SEARCH_PATIENT_B,
        emr_embedding=np.array([1.0]),
        emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY_B,
        genomic_embedding=np.array([1.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY_B,
        wearable_embedding=np.array([1.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY_B,
    )


def test_search_twins_string_list_field_contains_matches_only_the_right_patient(db):
    _twin_v1(db)
    _twin_b(db)

    matches = search_twins(db, "emr", "diagnoses", contains="Fibromyalgia")
    assert matches == [{"patient_id": PATIENT_ID, "version": 1, "matched_value": "Fibromyalgia"}]


def test_search_twins_string_scalar_field_contains_is_case_insensitive(db):
    _twin_v1(db)
    _twin_b(db)

    matches = search_twins(db, "wearable", "interpretation", contains="MODERATE")
    assert [m["patient_id"] for m in matches] == [PATIENT_ID]


def test_search_twins_numeric_scalar_field_min_value(db):
    _twin_v1(db)
    _twin_b(db)

    matches = search_twins(db, "wearable", "mean_activation_score", min_value=0.3)
    assert [m["patient_id"] for m in matches] == [PATIENT_ID]
    assert matches[0]["matched_value"] == 0.42


def test_search_twins_numeric_scalar_field_equals_coerces_string(db):
    _twin_v1(db)
    matches = search_twins(db, "wearable", "num_windows", equals="3")
    assert [m["patient_id"] for m in matches] == [PATIENT_ID]


def test_search_twins_keyed_numeric_field_requires_and_uses_key(db):
    _twin_v1(db)
    _twin_b(db)

    matches = search_twins(db, "genomic", "pathway_scores", key="Drug metabolism", min_value=1.0)
    assert [m["patient_id"] for m in matches] == [PATIENT_ID]
    assert matches[0]["matched_value"] == 1.5


def test_search_twins_keyed_numeric_field_without_key_raises(db):
    _twin_v1(db)
    with pytest.raises(ValueError, match="requires `key`"):
        search_twins(db, "genomic", "pathway_scores", min_value=1.0)


def test_search_twins_only_searches_latest_version(db):
    _twin_v1(db)
    assemble_and_store_twin(
        db,
        patient_id=PATIENT_ID,
        emr_embedding=np.array([1.0]),
        emr_pipeline_version="emr-v0.2.0",
        emr_summary={"diagnoses": ["Essential hypertension"], "medications": [], "symptoms": []},
        genomic_embedding=np.array([1.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY_V1,
        wearable_embedding=np.array([1.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY_V1,
    )

    assert search_twins(db, "emr", "diagnoses", contains="Fibromyalgia") == []
    matches = search_twins(db, "emr", "diagnoses", contains="Essential hypertension")
    assert matches == [{"patient_id": PATIENT_ID, "version": 2, "matched_value": "Essential hypertension"}]


def test_search_twins_rejects_unknown_domain_field_combination(db):
    _twin_v1(db)
    with pytest.raises(ValueError, match="Unknown"):
        search_twins(db, "emr", "not_a_real_field", contains="x")


def test_search_twins_requires_at_least_one_operator(db):
    _twin_v1(db)
    with pytest.raises(ValueError, match="At least one of"):
        search_twins(db, "emr", "diagnoses")


def test_search_twins_rejects_min_max_against_a_string_field(db):
    _twin_v1(db)
    with pytest.raises(ValueError, match="text field"):
        search_twins(db, "emr", "diagnoses", min_value=1.0)


def test_search_twins_rejects_contains_against_a_numeric_field(db):
    _twin_v1(db)
    with pytest.raises(ValueError, match="numeric field"):
        search_twins(db, "wearable", "mean_activation_score", contains="0.4")


# ---------------------------------------------------------------------------
# demographics -- threaded through assemble_and_store_twin(), never a date of birth
# ---------------------------------------------------------------------------


def test_assemble_and_store_twin_persists_demographics(db):
    demographics = {"sex": "F", "current_age_years": 42}
    twin = assemble_and_store_twin(
        db,
        patient_id=PATIENT_ID,
        demographics=demographics,
        emr_embedding=np.array([1.0]),
        emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY_V1,
        genomic_embedding=np.array([1.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY_V1,
        wearable_embedding=np.array([1.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY_V1,
    )

    assert twin.demographics == demographics
    assert get_twin(db, PATIENT_ID).demographics == demographics


def test_twin_demographics_defaults_to_none_when_not_passed(db):
    twin = _twin_v1(db)
    assert twin.demographics is None


# ---------------------------------------------------------------------------
# clinical_evidence.py -- persisted EMR timeline/note evidence, append-only per twin version
# ---------------------------------------------------------------------------


def _event(
    event_type="diagnosis", text="Fibromyalgia", date="2018-01-01", age=34, resource_id="res-1", source="structured",
) -> ClinicalEvent:
    return ClinicalEvent(
        patient_id=PATIENT_ID, pipeline_version="emr-v0.1.0", event_type=event_type, text=text,
        source=source, date=date, age_at_event_years=age, resource_id=resource_id,
    )


def _note(date="2018-01-01", age=34, resource_id="note-1", text="de-identified excerpt text") -> ClinicalNote:
    return ClinicalNote(
        patient_id=PATIENT_ID, pipeline_version="emr-v0.1.0", date=date, text=text,
        resource_id=resource_id, age_at_note_years=age,
    )


def test_persist_and_get_clinical_events_round_trips_every_field(db):
    event = _event()
    persist_clinical_events(db, PATIENT_ID, twin_version=1, pipeline_version="emr-v0.1.0", timeline=[event], notes=[])

    rows = get_clinical_events(db, PATIENT_ID, version=1)
    assert len(rows) == 1
    row = rows[0]
    assert row.patient_id == PATIENT_ID
    assert row.twin_version == 1
    assert row.event_type == "diagnosis"
    assert row.text == "Fibromyalgia"
    assert row.source == "structured"
    assert row.event_date == "2018-01-01"
    assert row.age_at_event_years == 34
    assert row.resource_id == "res-1"


def test_persist_and_get_clinical_notes_round_trips_every_field(db):
    note = _note()
    persist_clinical_events(db, PATIENT_ID, twin_version=1, pipeline_version="emr-v0.1.0", timeline=[], notes=[note])

    rows = get_clinical_notes(db, PATIENT_ID, version=1)
    assert len(rows) == 1
    row = rows[0]
    assert row.patient_id == PATIENT_ID
    assert row.twin_version == 1
    assert row.note_date == "2018-01-01"
    assert row.age_at_note_years == 34
    assert row.resource_id == "note-1"
    assert row.excerpt == "de-identified excerpt text"


def test_clinical_events_are_append_only_across_twin_versions(db):
    persist_clinical_events(
        db, PATIENT_ID, twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[_event(text="old diagnosis")], notes=[],
    )
    persist_clinical_events(
        db, PATIENT_ID, twin_version=2, pipeline_version="emr-v0.2.0",
        timeline=[_event(text="new diagnosis")], notes=[],
    )

    v1_rows = get_clinical_events(db, PATIENT_ID, version=1)
    v2_rows = get_clinical_events(db, PATIENT_ID, version=2)
    assert [r.text for r in v1_rows] == ["old diagnosis"]
    assert [r.text for r in v2_rows] == ["new diagnosis"]


def test_get_clinical_events_default_version_is_the_latest_twin_version(db):
    """get_clinical_events()/get_clinical_notes() default to the patient's *current* twin
    version (DigitalTwin.version), not just "the highest twin_version with any rows" -- so a
    twin version assembled before this feature existed (no EMR evidence rows at all) doesn't
    accidentally fall back to stale older evidence."""
    _twin_v1(db)  # DigitalTwin version=1
    persist_clinical_events(
        db, PATIENT_ID, twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[_event(text="v1 diagnosis")], notes=[_note()],
    )

    assert [r.text for r in get_clinical_events(db, PATIENT_ID)] == ["v1 diagnosis"]
    assert len(get_clinical_notes(db, PATIENT_ID)) == 1


def test_get_clinical_events_and_notes_return_empty_list_for_unknown_patient(db):
    assert get_clinical_events(db, "no-such-patient") == []
    assert get_clinical_notes(db, "no-such-patient") == []


def test_get_clinical_events_sorts_chronologically_with_undated_last(db):
    persist_clinical_events(
        db, PATIENT_ID, twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[
            _event(text="later", date="2020-01-01"),
            _event(text="undated", date=None, age=None),
            _event(text="earlier", date="2010-01-01"),
        ],
        notes=[],
    )

    rows = get_clinical_events(db, PATIENT_ID, version=1)
    assert [r.text for r in rows] == ["earlier", "later", "undated"]


def test_get_clinical_event_by_id_and_note_by_id(db):
    persist_clinical_events(
        db, PATIENT_ID, twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[_event()], notes=[_note()],
    )
    event_row = get_clinical_events(db, PATIENT_ID, version=1)[0]
    note_row = get_clinical_notes(db, PATIENT_ID, version=1)[0]

    assert get_clinical_event_by_id(db, event_row.id).text == "Fibromyalgia"
    assert get_clinical_note_by_id(db, note_row.id).excerpt == "de-identified excerpt text"
    assert get_clinical_event_by_id(db, 999999) is None
    assert get_clinical_note_by_id(db, 999999) is None


def test_get_clean_clinical_events_excludes_note_derived_diagnosis_and_medication_noise(db):
    persist_clinical_events(
        db, PATIENT_ID, twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[
            _event(event_type="diagnosis", text="Fibromyalgia", source="structured", resource_id="c1"),
            _event(event_type="diagnosis", text="social", source="note", resource_id=None),
            _event(event_type="medication", text="Metformin", source="structured", resource_id="m1"),
            _event(event_type="medication", text="metformin", source="note", resource_id=None),
            _event(event_type="symptom", text="back pain", source="note", resource_id=None),
        ],
        notes=[],
    )

    clean_texts = {e.text for e in get_clean_clinical_events(db, PATIENT_ID, version=1)}

    assert clean_texts == {"Fibromyalgia", "Metformin", "back pain"}  # "social"/"metformin" (note-derived) excluded


# ---------------------------------------------------------------------------
# patient_summary.py -- the plain-language Summary card and Timeline
# ---------------------------------------------------------------------------


def test_summarize_conditions_keeps_the_earliest_dated_occurrence_of_each_distinct_text(db):
    """"When did this start" means the first time it was ever recorded, not a later encounter
    re-mentioning the same condition."""
    persist_clinical_events(
        db, PATIENT_ID, twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[
            _event(text="Fibromyalgia", date="2020-01-01", resource_id="later"),
            _event(text="Fibromyalgia", date="2015-01-01", resource_id="earlier"),
            _event(text="Fibromyalgia", date="2022-01-01", resource_id="latest"),
        ],
        notes=[],
    )

    conditions = summarize_conditions(db, PATIENT_ID, version=1)

    assert len(conditions) == 1
    assert conditions[0]["date"] == "2015-01-01"
    assert conditions[0]["evidence_id"] == "clinical_event:2"  # the "earlier" row, inserted second


def test_summarize_conditions_prefers_a_dated_occurrence_over_an_undated_one(db):
    persist_clinical_events(
        db, PATIENT_ID, twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[
            _event(text="Fibromyalgia", date=None, resource_id="undated"),
            _event(text="Fibromyalgia", date="2015-01-01", resource_id="dated"),
        ],
        notes=[],
    )

    conditions = summarize_conditions(db, PATIENT_ID, version=1)

    assert len(conditions) == 1
    assert conditions[0]["date"] == "2015-01-01"


def test_summarize_data_gaps_lists_every_flagged_domain(db):
    assemble_and_store_twin(
        db, patient_id=PATIENT_ID, emr_embedding=np.array([1.0]), emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY_V1, emr_missing_data={"missing": ["x"], "flagged": True, "imputed": False},
        genomic_embedding=np.array([1.0]), genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY_V1, genomic_missing_data={"missing": [], "flagged": False, "imputed": False},
        wearable_embedding=np.array([1.0]), wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY_V1, wearable_missing_data={"missing": ["y"], "flagged": True, "imputed": False},
    )

    assert summarize_data_gaps(db, PATIENT_ID) == "Some data may be incomplete for: emr, wearable. See Timeline for detail."


def test_summarize_data_gaps_returns_none_when_nothing_flagged(db):
    _twin_v1(db)  # no missing_data passed -- all None, never "flagged"
    assert summarize_data_gaps(db, PATIENT_ID) is None


def test_build_patient_summary_includes_sex_and_age(db):
    assemble_and_store_twin(
        db, patient_id=PATIENT_ID, demographics={"sex": "M", "current_age_years": 65},
        emr_embedding=np.array([1.0]), emr_pipeline_version="emr-v0.1.0", emr_summary=EMR_SUMMARY_V1,
        genomic_embedding=np.array([1.0]), genomic_pipeline_version="genomics-v0.1.0", genomic_summary=GENOMIC_SUMMARY_V1,
        wearable_embedding=np.array([1.0]), wearable_pipeline_version="wearable-v0.1.0", wearable_summary=WEARABLE_SUMMARY_V1,
    )

    summary = build_patient_summary(db, PATIENT_ID)

    assert summary["sex"] == "M"
    assert summary["current_age_years"] == 65


def test_build_patient_summary_returns_none_for_unknown_patient(db):
    assert build_patient_summary(db, "no-such-patient") is None


def test_build_patient_timeline_returns_none_for_unknown_patient(db):
    assert build_patient_timeline(db, "no-such-patient") is None


def test_build_patient_timeline_merges_events_and_notes_chronologically(db):
    _twin_v1(db)
    persist_clinical_events(
        db, PATIENT_ID, twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[_event(text="later event", date="2020-01-01")],
        notes=[_note(date="2010-01-01")],
    )

    entries = build_patient_timeline(db, PATIENT_ID, version=1)

    assert [e["text"] for e in entries] == ["de-identified excerpt text", "later event"]
