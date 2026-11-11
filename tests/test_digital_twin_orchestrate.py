"""End-to-end test for src/digital_twin/orchestrate.py: runs the real EMR, wearable, and
genomics pipelines (no mocking, same convention as tests/test_{emr,wearable,genomics}_pipeline.py)
for one patient and confirms a correctly assembled, three-domain twin comes out the other end.

The three source IDs below are one arbitrary, explicit correspondence across the three
datasets' otherwise-unrelated ID spaces (see orchestrate.py's module docstring) -- not a claim
that this Synthea patient, this wearable subject, and this VCF sample are "the same person".
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.base import Base
from src.digital_twin.clinical_evidence import get_clinical_events, get_clinical_notes
from src.digital_twin.orchestrate import orchestrate_twin_for_patient
from src.digital_twin.retrieval import get_twin
from src.emr_pipeline import PIPELINE_VERSION as EMR_PIPELINE_VERSION
from src.emr_pipeline.deidentify import known_identifier_strings
from src.emr_pipeline.embedding import EMBEDDING_DIM as EMR_EMBEDDING_DIM
from src.emr_pipeline.fhir_loader import discover_patient_bundles, load_patient_bundle
from src.genomics_pipeline import PIPELINE_VERSION as GENOMICS_PIPELINE_VERSION
from src.wearable_pipeline import PIPELINE_VERSION as WEARABLE_PIPELINE_VERSION
from src.wearable_pipeline.embedding import EMBEDDING_DIM as WEARABLE_EMBEDDING_DIM

# Del587_Abernathy524_d98c0bff-46fc-7b08-a6a6-2fca67f0ab0b.json's Patient.id
EMR_PATIENT_ID = "d98c0bff-46fc-7b08-a6a6-2fca67f0ab0b"
WEARABLE_SUBJECT_ID = "S1"
GENOMIC_SAMPLE_ID = "HG00096"


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


@pytest.mark.slow
def test_orchestrate_twin_for_patient_end_to_end(db):
    twin = orchestrate_twin_for_patient(
        db,
        patient_id="patient-1",
        emr_patient_id=EMR_PATIENT_ID,
        wearable_subject_id=WEARABLE_SUBJECT_ID,
        genomic_sample_id=GENOMIC_SAMPLE_ID,
    )

    assert twin.patient_id == "patient-1"
    assert twin.version == 1

    assert twin.emr_pipeline_version == EMR_PIPELINE_VERSION
    assert len(twin.emr_embedding) == EMR_EMBEDDING_DIM
    assert any(v != 0.0 for v in twin.emr_embedding)  # this patient actually has clinical events
    # Labeled clinical summary, not just the opaque vector -- this patient has real diagnoses.
    assert twin.emr_summary["diagnoses"] or twin.emr_summary["medications"]
    assert set(twin.emr_summary.keys()) == {"diagnoses", "medications", "symptoms"}
    # Recorded so a trace query can find the actual EMR/wearable/genomics pipeline run that
    # produced this domain -- those pipelines log their own audit entries under this raw
    # source ID, not under the twin's own patient_id (see src/governance/retrieval.py).
    assert twin.emr_source_id == EMR_PATIENT_ID
    assert set(twin.emr_missing_data.keys()) == {"missing", "flagged", "imputed"}
    assert twin.emr_missing_data["imputed"] is False
    assert set(twin.demographics.keys()) == {"sex", "current_age_years"}
    assert twin.demographics["sex"] is not None
    assert isinstance(twin.demographics["current_age_years"], int)

    assert twin.wearable_pipeline_version == WEARABLE_PIPELINE_VERSION
    assert len(twin.wearable_embedding) == WEARABLE_EMBEDDING_DIM
    assert twin.wearable_summary["interpretation"]
    assert twin.wearable_summary["num_windows"] > 0
    assert twin.wearable_source_id == WEARABLE_SUBJECT_ID
    assert set(twin.wearable_missing_data.keys()) == {"missing", "flagged", "imputed"}
    assert twin.wearable_missing_data["imputed"] is False

    assert twin.genomic_pipeline_version == GENOMICS_PIPELINE_VERSION
    assert len(twin.genomic_embedding) > 0
    assert twin.genomic_summary["pathway_scores"]  # named, not just anonymous vector positions
    assert twin.genomic_source_id == GENOMIC_SAMPLE_ID
    assert set(twin.genomic_missing_data.keys()) == {"missing", "flagged", "imputed"}
    assert twin.genomic_missing_data["imputed"] is False

    # Round-trip through storage/retrieval, not just the in-memory object returned above.
    fetched = get_twin(db, "patient-1")
    assert fetched.id == twin.id
    assert fetched.emr_embedding == twin.emr_embedding
    assert fetched.wearable_embedding == twin.wearable_embedding
    assert fetched.genomic_embedding == twin.genomic_embedding
    assert fetched.emr_summary == twin.emr_summary
    assert fetched.wearable_summary == twin.wearable_summary
    assert fetched.genomic_summary == twin.genomic_summary
    assert fetched.emr_source_id == EMR_PATIENT_ID
    assert fetched.wearable_source_id == WEARABLE_SUBJECT_ID
    assert fetched.genomic_source_id == GENOMIC_SAMPLE_ID
    assert fetched.emr_missing_data == twin.emr_missing_data
    assert fetched.wearable_missing_data == twin.wearable_missing_data
    assert fetched.genomic_missing_data == twin.genomic_missing_data
    assert fetched.demographics == twin.demographics

    # The persisted EMR evidence (clinical_events/clinical_notes) this patient Q&A feature and
    # the Timeline tab will cite -- not just the aggregate embedding/summary above.
    events = get_clinical_events(db, "patient-1", version=twin.version)
    notes = get_clinical_notes(db, "patient-1", version=twin.version)
    assert events  # this patient actually has clinical events
    assert notes  # and at least one de-identified note
    for event in events:
        assert event.twin_version == twin.version
        assert event.text  # never empty
    assert any(e.age_at_event_years is not None for e in events)
    assert any(e.resource_id for e in events)
    assert any(n.resource_id for n in notes)


@pytest.mark.slow
def test_persisted_clinical_evidence_contains_no_raw_patient_identifiers(db):
    """The persisted clinical_events/clinical_notes rows are the new patient Q&A feature's
    evidence source -- this confirms that evidence is as free of this patient's real
    identifiers as the already-de-identified data it's built from. Same deny-list convention as
    tests/test_governance.py's own real-EMR-pipeline PHI check, extended to this new table."""
    raw_bundle_path = next(
        p for p in discover_patient_bundles("data/raw/emr")
        if load_patient_bundle(p, EMR_PIPELINE_VERSION).patient_id == EMR_PATIENT_ID
    )
    raw = load_patient_bundle(raw_bundle_path, "deny-term-scan", notes_dir="data/raw/emr_notes")
    deny_terms = {term.lower() for term in known_identifier_strings(raw.demographics)}

    twin = orchestrate_twin_for_patient(
        db, patient_id="patient-1", emr_patient_id=EMR_PATIENT_ID,
        wearable_subject_id=WEARABLE_SUBJECT_ID, genomic_sample_id=GENOMIC_SAMPLE_ID,
    )
    events = get_clinical_events(db, "patient-1", version=twin.version)
    notes = get_clinical_notes(db, "patient-1", version=twin.version)

    for event in events:
        lowered = event.text.lower()
        for term in deny_terms:
            assert term not in lowered, f"clinical_events row contains a raw identifier: {term!r}"
    for note in notes:
        lowered = note.excerpt.lower()
        for term in deny_terms:
            assert term not in lowered, f"clinical_notes row contains a raw identifier: {term!r}"
