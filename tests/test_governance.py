from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.base import Base
from src.digital_twin.assembly import assemble_and_store_twin
from src.emr_pipeline.deidentify import known_identifier_strings
from src.emr_pipeline.fhir_loader import discover_patient_bundles, load_patient_bundle
from src.emr_pipeline.models import ClinicalNote
from src.emr_pipeline.pipeline import run_emr_pipeline_for_patient
from src.fusion_layer.formatting import embedding_id
from src.fusion_layer.reasoning import generate_and_store_hypothesis
from src.genomics_pipeline.pipeline import run_genomics_pipeline
from src.governance.audit import log_audit_event
from src.governance.fairness_check import check_subgroup_fairness
from src.governance.identity_mapping import (
    DEMO_CONVENTION_DISCLAIMER,
    build_id_mappings_for_orchestration,
    get_all_current_identity_mappings,
    get_current_identity_mapping,
    record_identity_mapping,
)
from src.governance.models import AuditLogEntry
from src.governance.phi_check import check_demographics_for_phi, check_notes_for_phi, check_patient_record_for_phi
from src.governance.redact import redact_source_file
from src.governance.retrieval import get_audit_log_entries, get_audit_log_entries_for_stage
from src.governance import time_display
from src.governance.time_display import format_event_date, relative_time, to_utc_aware
from src.wearable_pipeline.pipeline import run_wearable_pipeline


@pytest.fixture
def db():
    """A fresh in-memory SQLite database per test -- isolated from the project's real
    data/processed/twin.db, and includes every table registered on Base (digital_twins,
    hypotheses, audit_log, ...) since they all share the same declarative Base."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


def _audit_rows(db, pipeline_stage: str, patient_id: str) -> list[AuditLogEntry]:
    return db.query(AuditLogEntry).filter_by(pipeline_stage=pipeline_stage, patient_id=patient_id).all()


def _mock_client_returning(hypothesis: dict) -> MagicMock:
    client = MagicMock(spec=anthropic.Anthropic)
    tool_use_block = SimpleNamespace(type="tool_use", input=hypothesis, id="toolu_fake", name="record_hypothesis")
    client.messages.create.return_value = SimpleNamespace(content=[tool_use_block])
    return client


# ---------------------------------------------------------------------------
# Every Phase 1-5 pipeline run produces a corresponding audit log entry
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_emr_pipeline_run_produces_audit_log_entry(db):
    bundle_path = discover_patient_bundles("data/raw/emr")[0]
    result = run_emr_pipeline_for_patient(bundle_path, notes_dir="data/raw/emr_notes", db=db)

    rows = _audit_rows(db, "emr_pipeline", result["patient_id"])
    assert len(rows) == 1
    entry = rows[0]
    assert entry.action == "run_emr_pipeline_for_patient"
    assert entry.pipeline_version == result["pipeline_version"]
    assert entry.source_file == result["source_file"]
    assert entry.timestamp is not None


@pytest.mark.slow
def test_wearable_pipeline_run_produces_audit_log_entry_per_subject(db):
    # epochs=5, not the pipeline's default 150 -- audit logging doesn't depend on how well the
    # model trained, only that the pipeline ran, so a fast run is enough to test it.
    profiles = run_wearable_pipeline(raw_dir="data/raw/wearable", epochs=5, db=db)
    assert profiles  # sanity: the pipeline actually processed subjects

    for profile in profiles:
        rows = _audit_rows(db, "wearable_pipeline", profile.patient_id)
        assert len(rows) == 1
        assert rows[0].action == "run_wearable_pipeline"
        assert rows[0].pipeline_version == profile.pipeline_version


@pytest.mark.slow
def test_genomics_pipeline_run_produces_audit_log_entry_per_sample(db):
    profiles = run_genomics_pipeline(db=db)
    assert profiles

    for profile in profiles:
        rows = _audit_rows(db, "genomics_pipeline", profile.patient_id)
        assert len(rows) == 1
        assert rows[0].action == "run_genomics_pipeline"
        assert rows[0].pipeline_version == profile.pipeline_version


def test_digital_twin_assembly_produces_audit_log_entry(db):
    assemble_and_store_twin(
        db,
        patient_id="patient-1",
        emr_embedding=np.array([1.0, 2.0]),
        emr_pipeline_version="emr-v0.1.0",
        emr_summary={"diagnoses": [], "medications": [], "symptoms": []},
        genomic_embedding=np.array([3.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary={"pathway_scores": {}, "ancestry_pcs": []},
        wearable_embedding=np.array([4.0, 5.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary={"mean_activation_score": None, "max_activation_score": None, "num_windows": 0, "interpretation": "n/a"},
    )

    rows = _audit_rows(db, "digital_twin_assembly", "patient-1")
    assert len(rows) == 1
    assert rows[0].action == "assemble_and_store_twin"
    assert "emr=emr-v0.1.0" in rows[0].pipeline_version


def test_fusion_layer_hypothesis_generation_produces_audit_log_entry_per_patient(db):
    candidate_ids = [embedding_id("patient-1", 1, "emr"), embedding_id("patient-2", 1, "genomic")]
    hypothesis_payload = {
        "subgroup_trait": "test trait",
        "supporting_evidence": ["evidence 1"],
        "confidence": 0.5,
        "source_embedding_ids": candidate_ids,
    }
    client = _mock_client_returning(hypothesis_payload)

    generate_and_store_hypothesis(db, client, "cluster summary text", candidate_ids)

    for patient_id in ("patient-1", "patient-2"):
        rows = _audit_rows(db, "fusion_layer", patient_id)
        assert len(rows) == 1
        assert rows[0].action == "generate_and_store_hypothesis"


# ---------------------------------------------------------------------------
# PHI check: flags a deliberately-inserted PHI value, passes on clean data
# ---------------------------------------------------------------------------


def test_phi_check_flags_deliberately_inserted_phi_value():
    dirty_demographics = {"name": [{"given": ["Test"], "family": "Patient"}], "gender": "female"}
    demo_result = check_demographics_for_phi("patient-x", dirty_demographics)
    assert demo_result.passed is False
    assert any("name" in finding for finding in demo_result.findings)

    dirty_notes = [
        ClinicalNote(
            patient_id="patient-x",
            pipeline_version="test",
            date=None,
            text="Patient John Smith called on 555-123-4567 regarding a refill.",
        )
    ]
    notes_result = check_notes_for_phi("patient-x", dirty_notes)
    assert notes_result.passed is False
    assert notes_result.findings

    combined = check_patient_record_for_phi("patient-x", dirty_demographics, dirty_notes)
    assert combined.passed is False
    assert len(combined.findings) >= 2  # both the demographics leak and the notes leak


def test_phi_check_passes_on_clean_data():
    clean_demographics = {"gender": "female", "birthsex": "F"}  # no PHI_DEMOGRAPHIC_FIELDS keys
    demo_result = check_demographics_for_phi("patient-x", clean_demographics)
    assert demo_result.passed is True
    assert demo_result.findings == []

    clean_notes = [
        ClinicalNote(
            patient_id="patient-x",
            pipeline_version="test",
            date=None,
            text="Patient reports mild headache, prescribed ibuprofen 200mg as needed.",
        )
    ]
    notes_result = check_notes_for_phi("patient-x", clean_notes)
    assert notes_result.passed is True
    assert notes_result.findings == []

    combined = check_patient_record_for_phi("patient-x", clean_demographics, clean_notes)
    assert combined.passed is True
    assert combined.findings == []


@pytest.mark.slow
def test_phi_check_on_real_deidentified_emr_output_finds_no_actual_patient_identifiers(db):
    """End-to-end: run the real EMR pipeline for one patient and confirm none of governance's
    PHI check findings correspond to this patient's *actual* known identifiers (name, phone,
    SSN, address, birth date -- Phase 1's own deny-list, see deidentify.known_identifier_strings).

    This deliberately does not assert zero findings: Presidio's re-scan of already-anonymized
    text can flag benign false positives that the anonymization pass itself introduced (e.g. a
    literal `http://snomed.info/sct` coding-system URL sometimes gets misclassified as PERSON
    once a neighboring `<US_SSN>`/`<DATE_TIME>` placeholder tag changes the surrounding
    context) -- that's the independent post-hoc check correctly re-verifying output, not a
    real PHI leak. What matters is that no flagged snippet is one of this patient's real
    identifiers.
    """
    bundle_path = discover_patient_bundles("data/raw/emr")[0]
    raw = load_patient_bundle(bundle_path, "test-raw", notes_dir="data/raw/emr_notes")
    result = run_emr_pipeline_for_patient(bundle_path, notes_dir="data/raw/emr_notes", db=db)

    check = check_patient_record_for_phi(result["patient_id"], result["demographics"], result["notes"])

    deny_terms = {term.lower() for term in known_identifier_strings(raw.demographics)}
    for finding in check.findings:
        assert not any(term in finding.lower() for term in deny_terms), (
            f"PHI check finding references a real patient identifier: {finding!r}"
        )


# ---------------------------------------------------------------------------
# Fairness check stub
# ---------------------------------------------------------------------------


def test_fairness_check_stub_runs_and_flags_small_sample():
    result = check_subgroup_fairness(
        y_pred=[0.8, 0.6, 0.3, 0.2, 0.5], sensitive_features=["A", "A", "B", "B", "B"]
    )
    assert set(result.metric_by_group.keys()) == {"A", "B"}
    assert result.n_per_group == {"A": 2, "B": 3}
    assert result.small_sample_warning is True  # 5 patients is always far below the real-world floor


# ---------------------------------------------------------------------------
# time_display.py -- Safe-Harbor-style display: exact UTC timestamp always kept, but a
# person-facing relative-time string is computed fresh (never persisted) alongside it.
# ---------------------------------------------------------------------------


def test_to_utc_aware_attaches_utc_to_a_naive_datetime():
    """Confirmed via direct query against the real DB that SQLite drops the tzinfo marker on
    round-trip even though every write path uses datetime.now(timezone.utc) -- this is the fix
    applied at the display boundary, not a general-purpose timezone converter."""
    naive = datetime(2026, 1, 1, 12, 0, 0)
    aware = to_utc_aware(naive)
    assert aware.tzinfo == timezone.utc
    assert aware.replace(tzinfo=None) == naive


def test_to_utc_aware_leaves_an_already_aware_datetime_unchanged():
    aware = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    assert to_utc_aware(aware) == aware


@pytest.mark.parametrize(
    "delta,expected",
    [
        (timedelta(seconds=5), "just now"),
        (timedelta(seconds=30), "30 seconds ago"),
        (timedelta(minutes=1), "1 minute ago"),
        (timedelta(minutes=5), "5 minutes ago"),
        (timedelta(hours=1), "1 hour ago"),
        (timedelta(hours=3), "3 hours ago"),
        (timedelta(days=1), "1 day ago"),
        (timedelta(days=5), "5 days ago"),
        (timedelta(days=60), "2 months ago"),
        (timedelta(days=400), "1 year ago"),
    ],
)
def test_relative_time_past_deltas_at_each_unit_boundary(delta, expected):
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    assert relative_time(now - delta, now=now) == expected


def test_relative_time_future_timestamp_reads_in_the_future():
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    assert relative_time(now + timedelta(hours=2), now=now) == "in 2 hours"


def test_relative_time_accepts_a_naive_datetime_as_utc():
    """The exact failure mode this module was built for: a value read back from SQLite with no
    tzinfo, despite having been written as UTC."""
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    naive_one_hour_ago = (now - timedelta(hours=1)).replace(tzinfo=None)
    assert relative_time(naive_one_hour_ago, now=now) == "1 hour ago"


# ---------------------------------------------------------------------------
# governance/retrieval.py -- read access to the audit log, the mechanism api/main.py's
# /patient/{id}/audit-log and /patient/{id}/trace/{domain} endpoints are built on.
# ---------------------------------------------------------------------------


def test_get_audit_log_entries_returns_only_this_patients_rows_newest_first(db):
    log_audit_event(
        db=db, patient_id="patient-1", pipeline_stage="emr_pipeline",
        action="run_emr_pipeline_for_patient", pipeline_version="emr-v0.1.0",
    )
    log_audit_event(
        db=db, patient_id="patient-1", pipeline_stage="digital_twin_assembly",
        action="assemble_and_store_twin", pipeline_version="emr=emr-v0.1.0",
    )
    log_audit_event(
        db=db, patient_id="patient-2", pipeline_stage="emr_pipeline",
        action="run_emr_pipeline_for_patient", pipeline_version="emr-v0.1.0",
    )

    rows = get_audit_log_entries(db, "patient-1")
    assert len(rows) == 2
    assert {row.pipeline_stage for row in rows} == {"emr_pipeline", "digital_twin_assembly"}
    assert all(row.patient_id == "patient-1" for row in rows)
    assert rows[0].timestamp >= rows[1].timestamp  # newest first


def test_get_audit_log_entries_returns_empty_list_for_a_patient_with_no_history(db):
    assert get_audit_log_entries(db, "no-such-patient") == []


def test_get_audit_log_entries_for_stage_filters_to_just_that_pipeline_stage(db):
    # Logged under the raw genomic sample ID, exactly as the real genomics pipeline does -- not
    # under a digital twin's own unified patient_id (see this module's own docstring).
    log_audit_event(
        db=db, patient_id="HG00096", pipeline_stage="genomics_pipeline",
        action="run_genomics_pipeline", pipeline_version="genomics-v0.1.0",
    )
    log_audit_event(
        db=db, patient_id="HG00096", pipeline_stage="fusion_layer",
        action="generate_and_store_hypothesis", pipeline_version="claude-sonnet-5",
    )

    rows = get_audit_log_entries_for_stage(db, "HG00096", "genomics_pipeline")
    assert len(rows) == 1
    assert rows[0].pipeline_stage == "genomics_pipeline"
    assert rows[0].action == "run_genomics_pipeline"


def test_get_audit_log_entries_for_stage_returns_empty_list_when_no_match(db):
    log_audit_event(
        db=db, patient_id="HG00096", pipeline_stage="genomics_pipeline",
        action="run_genomics_pipeline", pipeline_version="genomics-v0.1.0",
    )
    assert get_audit_log_entries_for_stage(db, "HG00096", "wearable_pipeline") == []


# ---------------------------------------------------------------------------
# redact.py -- strips Synthea's name-bearing EMR bundle filename prefix before a source_file
# value is ever served through a read endpoint (found while adding the query/trace layer: this
# is the real bug that test_api.py's end-to-end identifier-leak test caught).
# ---------------------------------------------------------------------------


def test_redact_source_file_strips_the_name_prefix_before_a_uuid():
    path = "data/raw/emr/Del587_Abernathy524_d98c0bff-46fc-7b08-a6a6-2fca67f0ab0b.json"
    assert redact_source_file(path) == "data/raw/emr/d98c0bff-46fc-7b08-a6a6-2fca67f0ab0b.json"


def test_redact_source_file_is_case_insensitive_about_the_uuid():
    path = "data/raw/emr/Jane_Doe_D98C0BFF-46FC-7B08-A6A6-2FCA67F0AB0B.json"
    assert redact_source_file(path) == "data/raw/emr/D98C0BFF-46FC-7B08-A6A6-2FCA67F0AB0B.json"


def test_redact_source_file_leaves_a_path_with_no_uuid_unchanged():
    # Genomics'/wearable's own source_file values -- no embedded real name to strip.
    assert redact_source_file("data/raw/genomics/5patients_test.vcf.gz") == "data/raw/genomics/5patients_test.vcf.gz"
    assert redact_source_file("data/raw/wearable/S1") == "data/raw/wearable/S1"


def test_redact_source_file_passes_through_none_and_empty_string():
    assert redact_source_file(None) is None
    assert redact_source_file("") == ""


def test_redact_source_file_handles_a_bare_filename_with_no_directory():
    assert redact_source_file("Del587_Abernathy524_d98c0bff-46fc-7b08-a6a6-2fca67f0ab0b.json") == (
        "d98c0bff-46fc-7b08-a6a6-2fca67f0ab0b.json"
    )


# ---------------------------------------------------------------------------
# identity_mapping.py -- the persisted, append-only record of how digital twins correspond to
# the three source datasets' own raw IDs (replaces the ad hoc positional list).
# ---------------------------------------------------------------------------


def test_record_identity_mapping_persists_the_mapping_and_logs_an_audit_row(db):
    mapping = record_identity_mapping(
        db,
        patient_id="patient-1",
        emr_patient_id="emr-uuid-1",
        wearable_subject_id="S1",
        genomic_sample_id="HG00096",
        mapping_method="demo-convention",
        mapped_by="test-suite",
    )

    assert mapping.id is not None
    assert mapping.patient_id == "patient-1"
    assert mapping.emr_patient_id == "emr-uuid-1"
    assert mapping.wearable_subject_id == "S1"
    assert mapping.genomic_sample_id == "HG00096"
    assert mapping.mapping_method == "demo-convention"
    assert mapping.mapped_by == "test-suite"
    assert mapping.mapped_at is not None

    rows = _audit_rows(db, "identity_mapping", "patient-1")
    assert len(rows) == 1
    assert rows[0].action == "record_identity_mapping"
    assert rows[0].pipeline_version == "demo-convention"


def test_get_current_identity_mapping_returns_none_when_never_recorded(db):
    assert get_current_identity_mapping(db, "no-such-patient") is None


def test_get_current_identity_mapping_returns_the_latest_row_append_only(db):
    """Append-only: recording a second mapping for the same patient_id never updates or deletes
    the first -- both rows coexist, and "current" means the most recent by mapped_at."""
    first = record_identity_mapping(
        db, patient_id="patient-1", emr_patient_id="emr-old", wearable_subject_id="S1",
        genomic_sample_id="HG00096", mapping_method="demo-convention",
    )
    second = record_identity_mapping(
        db, patient_id="patient-1", emr_patient_id="emr-new", wearable_subject_id="S1",
        genomic_sample_id="HG00096", mapping_method="demo-convention-corrected",
    )

    current = get_current_identity_mapping(db, "patient-1")
    assert current.id == second.id
    assert current.emr_patient_id == "emr-new"

    # The first row still exists, untouched -- this is append-only, not an update in place.
    all_rows = db.query(type(first)).filter_by(patient_id="patient-1").all()
    assert len(all_rows) == 2
    assert {row.id for row in all_rows} == {first.id, second.id}
    assert any(row.emr_patient_id == "emr-old" for row in all_rows)


def test_get_all_current_identity_mappings_returns_latest_per_patient_sorted(db):
    record_identity_mapping(
        db, patient_id="patient-2", emr_patient_id="emr-2", wearable_subject_id="S2",
        genomic_sample_id="HG00097", mapping_method="demo-convention",
    )
    record_identity_mapping(
        db, patient_id="patient-1", emr_patient_id="emr-1-old", wearable_subject_id="S1",
        genomic_sample_id="HG00096", mapping_method="demo-convention",
    )
    record_identity_mapping(
        db, patient_id="patient-1", emr_patient_id="emr-1-new", wearable_subject_id="S1",
        genomic_sample_id="HG00096", mapping_method="demo-convention",
    )

    mappings = get_all_current_identity_mappings(db)

    assert [m.patient_id for m in mappings] == ["patient-1", "patient-2"]  # sorted
    assert mappings[0].emr_patient_id == "emr-1-new"  # the latest for patient-1, not the first


def test_build_id_mappings_for_orchestration_matches_orchestrate_twins_for_cohort_shape(db):
    record_identity_mapping(
        db, patient_id="patient-1", emr_patient_id="emr-1", wearable_subject_id="S1",
        genomic_sample_id="HG00096", mapping_method="demo-convention",
    )
    record_identity_mapping(
        db, patient_id="patient-2", emr_patient_id="emr-2", wearable_subject_id="S2",
        genomic_sample_id="HG00097", mapping_method="demo-convention",
    )

    id_mappings = build_id_mappings_for_orchestration(db)

    assert id_mappings == [
        {
            "patient_id": "patient-1", "emr_patient_id": "emr-1",
            "wearable_subject_id": "S1", "genomic_sample_id": "HG00096",
        },
        {
            "patient_id": "patient-2", "emr_patient_id": "emr-2",
            "wearable_subject_id": "S2", "genomic_sample_id": "HG00097",
        },
    ]


def test_demo_convention_disclaimer_is_prominent_and_explicit():
    """Not a precise wording test -- just confirms the disclaimer actually says the thing it's
    supposed to say, so this doesn't quietly become a vague, hedged sentence over time."""
    disclaimer = DEMO_CONVENTION_DISCLAIMER.lower()
    assert "independent public datasets" in disclaimer
    assert "not" in disclaimer and "same real person" in disclaimer
    assert "not real linked patient data" in disclaimer


# ---------------------------------------------------------------------------
# format_event_date() -- DISPLAY_DATES-driven clinical event date display: "age N (about M
# years ago)" by default, a real calendar date only when explicitly opted into.
# ---------------------------------------------------------------------------


def test_format_event_date_relative_mode_with_age_and_date(monkeypatch):
    monkeypatch.setattr(time_display, "DISPLAY_DATES", "relative")
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert format_event_date("2018-01-01T00:00:00+00:00", age_at_event_years=34, now=now) == (
        "age 34 (8 years ago)"
    )


def test_format_event_date_relative_mode_with_age_but_no_parseable_date(monkeypatch):
    monkeypatch.setattr(time_display, "DISPLAY_DATES", "relative")
    assert format_event_date(None, age_at_event_years=34) == "age 34"
    assert format_event_date("not-a-date", age_at_event_years=34) == "age 34"


def test_format_event_date_relative_mode_with_date_but_no_age(monkeypatch):
    monkeypatch.setattr(time_display, "DISPLAY_DATES", "relative")
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert format_event_date("2018-01-01T00:00:00+00:00", age_at_event_years=None, now=now) == "8 years ago"


def test_format_event_date_relative_mode_with_neither_returns_date_unknown(monkeypatch):
    monkeypatch.setattr(time_display, "DISPLAY_DATES", "relative")
    assert format_event_date(None, age_at_event_years=None) == "date unknown"
    assert format_event_date("not-a-date", age_at_event_years=None) == "date unknown"


def test_format_event_date_absolute_mode_shows_the_real_calendar_date(monkeypatch):
    monkeypatch.setattr(time_display, "DISPLAY_DATES", "absolute")
    assert format_event_date("2018-03-04T08:23:13-04:00", age_at_event_years=34) == "2018-03-04"


def test_format_event_date_absolute_mode_with_unparseable_date_is_still_unknown(monkeypatch):
    monkeypatch.setattr(time_display, "DISPLAY_DATES", "absolute")
    assert format_event_date(None, age_at_event_years=34) == "date unknown"
    assert format_event_date("not-a-date", age_at_event_years=34) == "date unknown"


def test_display_dates_defaults_to_relative():
    assert time_display.DISPLAY_DATES == "relative"
