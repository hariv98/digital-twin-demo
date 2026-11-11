import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import api.main as api_main
from api.main import app
from src.db.base import Base
from src.db.session import get_db
from src.digital_twin.assembly import assemble_and_store_twin
from src.digital_twin.clinical_evidence import persist_clinical_events
from src.emr_pipeline.deidentify import known_identifier_strings
from src.emr_pipeline.fhir_loader import discover_patient_bundles, load_patient_bundle
from src.emr_pipeline.models import ClinicalEvent
from src.fusion_layer.formatting import embedding_id
from src.fusion_layer.reasoning import store_hypothesis
from src.governance.audit import log_audit_event
from src.governance.identity_mapping import DEMO_CONVENTION_DISCLAIMER, record_identity_mapping
from src.patient_qa.rate_limit import patient_qa_rate_limiter
from src.patient_qa.reasoning import CANNOT_FIND_MESSAGE

EMR_EMBEDDING = [1.0, 2.0, 3.0]
GENOMIC_EMBEDDING = [4.0, 5.0]
WEARABLE_EMBEDDING = [6.0, 7.0, 8.0]

EMR_SUMMARY = {"diagnoses": ["Fibromyalgia"], "medications": ["Metformin"], "symptoms": ["back pain"]}
GENOMIC_SUMMARY = {"pathway_scores": {"Drug metabolism": 1.5}, "ancestry_pcs": [0.1, -0.2]}
WEARABLE_SUMMARY = {
    "mean_activation_score": 0.42,
    "max_activation_score": 0.6,
    "num_windows": 3,
    "interpretation": "moderate autonomic/stress activation",
}

EMR_SOURCE_ID = "synthea-uuid-test-123"
GENOMIC_SOURCE_ID = "HG00096"
WEARABLE_SOURCE_ID = "S1"

EMR_MISSING_DATA = {"missing": ["no free-text clinical notes found"], "flagged": True, "imputed": False}
GENOMIC_MISSING_DATA = {"missing": [], "flagged": False, "imputed": False}
WEARABLE_MISSING_DATA = {"missing": ["missing session(s): Midterm 2"], "flagged": True, "imputed": False}


@pytest.fixture
def db_session():
    """A fresh in-memory SQLite database per test -- isolated from the project's real
    data/processed/twin.db, which is gitignored and empty on a fresh checkout anyway.

    check_same_thread=False + StaticPool: FastAPI's TestClient dispatches sync route handlers
    on a worker thread, not the test's own thread, and a bare in-memory SQLite connection is
    both thread-bound and, per connection, its own separate empty database -- StaticPool keeps
    the whole engine on a single shared connection so the seeded data in this fixture's thread
    is still there when a request handler reads it from another.
    """
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(db_session):
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def seeded_twin(db_session):
    """One digital twin with three domains carrying distinct, individually-recognizable
    embeddings -- so a test can positively confirm the *right* domain's data comes back, not
    just that *some* data comes back."""
    return assemble_and_store_twin(
        db_session,
        patient_id="patient-test",
        emr_embedding=EMR_EMBEDDING,
        emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY,
        emr_source_id=EMR_SOURCE_ID,
        emr_missing_data=EMR_MISSING_DATA,
        genomic_embedding=GENOMIC_EMBEDDING,
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY,
        genomic_source_id=GENOMIC_SOURCE_ID,
        genomic_missing_data=GENOMIC_MISSING_DATA,
        wearable_embedding=WEARABLE_EMBEDDING,
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY,
        wearable_source_id=WEARABLE_SOURCE_ID,
        wearable_missing_data=WEARABLE_MISSING_DATA,
    )


@pytest.fixture
def mock_qa_client(monkeypatch):
    """Monkeypatches api.main's get_qa_client() -- a plain module-level function, deliberately
    not a FastAPI Depends(...) parameter (see that function's own docstring for why) -- with a
    MagicMock Claude client whose messages.create() each test configures via side_effect. No
    real ANTHROPIC_API_KEY needed. Also resets the shared per-minute rate limiter before and
    after, so an earlier or later test's own /ask calls never leak into this one's
    expectations."""
    client = MagicMock(spec=anthropic.Anthropic)
    patient_qa_rate_limiter.reset()
    monkeypatch.setattr(api_main, "get_qa_client", lambda: client)
    yield client
    patient_qa_rate_limiter.reset()


def _tool_use(name, input_, id_="t1"):
    return SimpleNamespace(type="tool_use", name=name, input=input_, id=id_)


@pytest.fixture
def seeded_twin_with_events(db_session, seeded_twin):
    """seeded_twin plus persisted clinical_events -- what PatientToolkit.get_conditions()/
    get_medications() actually read from for the /ask tests below."""
    persist_clinical_events(
        db_session,
        patient_id="patient-test",
        twin_version=seeded_twin.version,
        pipeline_version="emr-v0.1.0",
        timeline=[
            ClinicalEvent(
                patient_id="patient-test", pipeline_version="emr-v0.1.0", event_type="diagnosis",
                text="Fibromyalgia", source="structured", date="2018-01-01", age_at_event_years=34,
                resource_id="cond-1",
            ),
        ],
        notes=[],
    )
    return seeded_twin


@pytest.fixture
def seeded_hypothesis(db_session, seeded_twin):
    hypothesis = {
        "subgroup_trait": "test subgroup trait",
        "supporting_evidence": ["observation one", "observation two"],
        "confidence": 0.42,
        "source_embedding_ids": [
            embedding_id("patient-test", 1, "emr"),
            embedding_id("patient-test", 1, "genomic"),
        ],
    }
    return store_hypothesis(db_session, hypothesis, model="claude-sonnet-5")


# ---------------------------------------------------------------------------
# GET /health, /patients
# ---------------------------------------------------------------------------


def test_health_returns_200(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_list_patients_returns_200_with_seeded_patient(client, seeded_twin):
    response = client.get("/patients")
    assert response.status_code == 200
    assert response.json() == {"patient_ids": ["patient-test"]}


# ---------------------------------------------------------------------------
# GET /patient/{id}/full-twin
# ---------------------------------------------------------------------------


def test_full_twin_returns_200_with_correctly_shaped_data(client, seeded_twin):
    response = client.get("/patient/patient-test/full-twin")
    assert response.status_code == 200

    data = response.json()
    assert set(data.keys()) == {
        "patient_id",
        "version",
        "created_at",
        "created_at_relative",
        "emr",
        "genomic",
        "wearable",
    }
    assert data["patient_id"] == "patient-test"
    assert data["version"] == 1
    assert data["created_at_relative"]  # non-empty; exact wording isn't this test's concern

    for domain_key, embedding, pipeline_version, summary, source_id, missing_data in (
        ("emr", EMR_EMBEDDING, "emr-v0.1.0", EMR_SUMMARY, EMR_SOURCE_ID, EMR_MISSING_DATA),
        ("genomic", GENOMIC_EMBEDDING, "genomics-v0.1.0", GENOMIC_SUMMARY, GENOMIC_SOURCE_ID, GENOMIC_MISSING_DATA),
        ("wearable", WEARABLE_EMBEDDING, "wearable-v0.1.0", WEARABLE_SUMMARY, WEARABLE_SOURCE_ID, WEARABLE_MISSING_DATA),
    ):
        assert set(data[domain_key].keys()) == {
            "pipeline_version", "embedding", "summary", "source_id", "missing_data",
        }
        assert data[domain_key]["embedding"] == embedding
        assert data[domain_key]["pipeline_version"] == pipeline_version
        assert data[domain_key]["summary"] == summary
        assert data[domain_key]["source_id"] == source_id
        assert data[domain_key]["missing_data"] == missing_data


def test_full_twin_returns_404_for_unknown_patient(client):
    response = client.get("/patient/no-such-patient/full-twin")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# GET /patient/{id}/{emr,genomic,wearable}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "domain,expected_embedding,expected_pipeline_version,expected_summary,expected_source_id,expected_missing_data",
    [
        ("emr", EMR_EMBEDDING, "emr-v0.1.0", EMR_SUMMARY, EMR_SOURCE_ID, EMR_MISSING_DATA),
        ("genomic", GENOMIC_EMBEDDING, "genomics-v0.1.0", GENOMIC_SUMMARY, GENOMIC_SOURCE_ID, GENOMIC_MISSING_DATA),
        ("wearable", WEARABLE_EMBEDDING, "wearable-v0.1.0", WEARABLE_SUMMARY, WEARABLE_SOURCE_ID, WEARABLE_MISSING_DATA),
    ],
)
def test_domain_endpoint_returns_200_with_correctly_shaped_data(
    client, seeded_twin, domain, expected_embedding, expected_pipeline_version, expected_summary,
    expected_source_id, expected_missing_data,
):
    response = client.get(f"/patient/patient-test/{domain}")
    assert response.status_code == 200

    data = response.json()
    assert set(data.keys()) == {
        "patient_id",
        "version",
        "domain",
        "pipeline_version",
        "embedding",
        "summary",
        "source_id",
        "missing_data",
    }
    assert data["patient_id"] == "patient-test"
    assert data["version"] == 1
    assert data["domain"] == domain
    assert data["pipeline_version"] == expected_pipeline_version
    assert data["embedding"] == expected_embedding
    assert data["summary"] == expected_summary
    assert data["source_id"] == expected_source_id
    assert data["missing_data"] == expected_missing_data


@pytest.mark.parametrize(
    "domain,other_embeddings,other_pipeline_versions,other_summaries,other_source_ids,other_missing_data_values",
    [
        (
            "emr",
            [GENOMIC_EMBEDDING, WEARABLE_EMBEDDING],
            ["genomics-v0.1.0", "wearable-v0.1.0"],
            [GENOMIC_SUMMARY, WEARABLE_SUMMARY],
            [GENOMIC_SOURCE_ID, WEARABLE_SOURCE_ID],
            [GENOMIC_MISSING_DATA, WEARABLE_MISSING_DATA],
        ),
        (
            "genomic",
            [EMR_EMBEDDING, WEARABLE_EMBEDDING],
            ["emr-v0.1.0", "wearable-v0.1.0"],
            [EMR_SUMMARY, WEARABLE_SUMMARY],
            [EMR_SOURCE_ID, WEARABLE_SOURCE_ID],
            [EMR_MISSING_DATA, WEARABLE_MISSING_DATA],
        ),
        (
            "wearable",
            [EMR_EMBEDDING, GENOMIC_EMBEDDING],
            ["emr-v0.1.0", "genomics-v0.1.0"],
            [EMR_SUMMARY, GENOMIC_SUMMARY],
            [EMR_SOURCE_ID, GENOMIC_SOURCE_ID],
            [EMR_MISSING_DATA, GENOMIC_MISSING_DATA],
        ),
    ],
)
def test_domain_endpoint_never_includes_other_domains(
    client, seeded_twin, domain, other_embeddings, other_pipeline_versions, other_summaries,
    other_source_ids, other_missing_data_values,
):
    response = client.get(f"/patient/patient-test/{domain}")
    data = response.json()

    for other_missing_data in other_missing_data_values:
        assert data["missing_data"] != other_missing_data

    # No key named after another domain (e.g. the /emr response has no "genomic"/"wearable" key).
    for other_domain in {"emr", "genomic", "wearable"} - {domain}:
        assert other_domain not in data

    # The single embedding/pipeline_version/summary/source_id field never carries another
    # domain's values.
    for other_embedding in other_embeddings:
        assert data["embedding"] != other_embedding
    for other_pipeline_version in other_pipeline_versions:
        assert data["pipeline_version"] != other_pipeline_version
    for other_summary in other_summaries:
        assert data["summary"] != other_summary
    for other_source_id in other_source_ids:
        assert data["source_id"] != other_source_id


def test_domain_endpoint_returns_404_for_unknown_patient(client):
    response = client.get("/patient/no-such-patient/genomic")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# GET /patient/{id}/identity-mapping
# ---------------------------------------------------------------------------


def test_identity_mapping_endpoint_returns_200_with_the_current_mapping(client, db_session):
    record_identity_mapping(
        db_session, patient_id="patient-test", emr_patient_id="emr-uuid-123",
        wearable_subject_id="S1", genomic_sample_id="HG00096",
        mapping_method="demo-convention", mapped_by="test-suite",
    )

    response = client.get("/patient/patient-test/identity-mapping")
    assert response.status_code == 200

    data = response.json()
    assert set(data.keys()) == {
        "patient_id", "emr_patient_id", "wearable_subject_id", "genomic_sample_id",
        "mapping_method", "mapped_by", "mapped_at", "mapped_at_relative", "disclaimer",
    }
    assert data["patient_id"] == "patient-test"
    assert data["emr_patient_id"] == "emr-uuid-123"
    assert data["wearable_subject_id"] == "S1"
    assert data["genomic_sample_id"] == "HG00096"
    assert data["mapping_method"] == "demo-convention"
    assert data["mapped_by"] == "test-suite"
    assert data["mapped_at_relative"]
    assert data["disclaimer"] == DEMO_CONVENTION_DISCLAIMER


def test_identity_mapping_endpoint_returns_the_latest_mapping_when_more_than_one_recorded(client, db_session):
    record_identity_mapping(
        db_session, patient_id="patient-test", emr_patient_id="emr-old",
        wearable_subject_id="S1", genomic_sample_id="HG00096", mapping_method="demo-convention",
    )
    record_identity_mapping(
        db_session, patient_id="patient-test", emr_patient_id="emr-new",
        wearable_subject_id="S1", genomic_sample_id="HG00096", mapping_method="demo-convention",
    )

    response = client.get("/patient/patient-test/identity-mapping")
    assert response.status_code == 200
    assert response.json()["emr_patient_id"] == "emr-new"


def test_identity_mapping_endpoint_returns_404_when_none_recorded(client):
    response = client.get("/patient/no-such-patient/identity-mapping")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# GET /patient/{id}/summary
# ---------------------------------------------------------------------------


def test_summary_endpoint_returns_200_with_conditions_and_caveats(client, seeded_twin_with_events):
    response = client.get("/patient/patient-test/summary")
    assert response.status_code == 200

    data = response.json()
    assert data["patient_id"] == "patient-test"
    assert data["version"] == 1
    assert len(data["conditions"]) == 1
    condition = data["conditions"][0]
    assert condition["text"] == "Fibromyalgia"
    assert condition["date"] == "2018-01-01"
    assert condition["evidence_id"] == "clinical_event:1"
    assert condition["date_display"]  # a relative/age display string; exact wording not asserted here
    assert data["medications"] == []  # no medication clinical_event persisted by this fixture
    assert data["symptoms"] == []
    assert data["wearable_caveat"] == "This is a stress/activity estimate from wearable sensor data, not a measure of pain."
    assert "moderate autonomic/stress activation" in data["wearable_summary"].lower()
    # GENOMIC_SUMMARY's pathway_scores has a nonzero "Drug metabolism" score -- real signal, not the "no notable findings" case.
    assert "Drug metabolism" in data["genetics_summary"]
    assert data["genetics_caveat"] == "This demo uses a small sample genetic file, not a full clinical genetic panel."
    assert data["data_gaps_note"] is not None and "wearable" in data["data_gaps_note"]
    assert data["sex"] is None and data["current_age_years"] is None  # this fixture passes no demographics


def test_summary_endpoint_includes_sex_and_age_never_a_birth_date(client, db_session):
    assemble_and_store_twin(
        db_session, patient_id="patient-test", demographics={"sex": "F", "current_age_years": 42},
        emr_embedding=EMR_EMBEDDING, emr_pipeline_version="emr-v0.1.0", emr_summary=EMR_SUMMARY,
        genomic_embedding=GENOMIC_EMBEDDING, genomic_pipeline_version="genomics-v0.1.0", genomic_summary=GENOMIC_SUMMARY,
        wearable_embedding=WEARABLE_EMBEDDING, wearable_pipeline_version="wearable-v0.1.0", wearable_summary=WEARABLE_SUMMARY,
    )

    response = client.get("/patient/patient-test/summary")
    assert response.status_code == 200
    data = response.json()
    assert data["sex"] == "F"
    assert data["current_age_years"] == 42
    assert "birth_date" not in response.text and "date_of_birth" not in response.text
    assert data["advisory_notice"] == "Retrospective, advisory-only research tool -- not for real-time clinical decision-making."


def test_summary_endpoint_genetics_says_no_notable_findings_when_no_signal(client, db_session):
    assemble_and_store_twin(
        db_session, patient_id="patient-test", emr_embedding=EMR_EMBEDDING, emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY, genomic_embedding=GENOMIC_EMBEDDING, genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary={"pathway_scores": {"Drug metabolism": 0.0}, "ancestry_pcs": [0.0]},
        wearable_embedding=WEARABLE_EMBEDDING, wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY,
    )

    response = client.get("/patient/patient-test/summary")
    assert response.status_code == 200
    assert response.json()["genetics_summary"] == "No notable findings in the genetic data available."


def test_summary_endpoint_wearable_says_no_data_when_domain_missing(client, db_session):
    assemble_and_store_twin(
        db_session, patient_id="patient-test", emr_embedding=EMR_EMBEDDING, emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY, genomic_embedding=GENOMIC_EMBEDDING, genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY, wearable_embedding=WEARABLE_EMBEDDING,
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary={"mean_activation_score": None, "max_activation_score": None, "num_windows": 0, "interpretation": "n/a"},
    )

    response = client.get("/patient/patient-test/summary")
    assert response.status_code == 200
    assert response.json()["wearable_summary"] == "No wearable data available for this patient."


def test_summary_endpoint_data_gaps_note_is_none_when_nothing_flagged(client, db_session):
    assemble_and_store_twin(
        db_session, patient_id="patient-test", emr_embedding=EMR_EMBEDDING, emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY, emr_missing_data={"missing": [], "flagged": False, "imputed": False},
        genomic_embedding=GENOMIC_EMBEDDING, genomic_pipeline_version="genomics-v0.1.0", genomic_summary=GENOMIC_SUMMARY,
        genomic_missing_data={"missing": [], "flagged": False, "imputed": False},
        wearable_embedding=WEARABLE_EMBEDDING, wearable_pipeline_version="wearable-v0.1.0", wearable_summary=WEARABLE_SUMMARY,
        wearable_missing_data={"missing": [], "flagged": False, "imputed": False},
    )

    response = client.get("/patient/patient-test/summary")
    assert response.status_code == 200
    assert response.json()["data_gaps_note"] is None


def test_summary_endpoint_excludes_note_derived_heuristic_noise(client, db_session):
    assemble_and_store_twin(
        db_session, patient_id="patient-test", emr_embedding=EMR_EMBEDDING, emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY, genomic_embedding=GENOMIC_EMBEDDING, genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY, wearable_embedding=WEARABLE_EMBEDDING,
        wearable_pipeline_version="wearable-v0.1.0", wearable_summary=WEARABLE_SUMMARY,
    )
    persist_clinical_events(
        db_session, patient_id="patient-test", twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[
            ClinicalEvent(patient_id="patient-test", pipeline_version="emr-v0.1.0", event_type="diagnosis",
                           text="Fibromyalgia", source="structured", date="2018-01-01", resource_id="cond-1"),
            ClinicalEvent(patient_id="patient-test", pipeline_version="emr-v0.1.0", event_type="diagnosis",
                           text="history", source="note", date="2018-01-01"),  # the real noise pattern
        ],
        notes=[],
    )

    response = client.get("/patient/patient-test/summary")
    assert response.status_code == 200
    conditions = response.json()["conditions"]
    assert [c["text"] for c in conditions] == ["Fibromyalgia"]


def test_summary_endpoint_returns_404_for_unknown_patient(client):
    response = client.get("/patient/no-such-patient/summary")
    assert response.status_code == 404


def test_summary_endpoint_never_returns_another_patients_data(client, db_session):
    assemble_and_store_twin(
        db_session, patient_id="patient-A", emr_embedding=[1.0], emr_pipeline_version="emr-v0.1.0",
        emr_summary={"diagnoses": [], "medications": [], "symptoms": []}, genomic_embedding=[1.0],
        genomic_pipeline_version="genomics-v0.1.0", genomic_summary=GENOMIC_SUMMARY, wearable_embedding=[1.0],
        wearable_pipeline_version="wearable-v0.1.0", wearable_summary=WEARABLE_SUMMARY,
    )
    persist_clinical_events(
        db_session, patient_id="patient-A", twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[ClinicalEvent(patient_id="patient-A", pipeline_version="emr-v0.1.0", event_type="diagnosis",
                                 text="Fibromyalgia", source="structured", date="2018-01-01", resource_id="c1")],
        notes=[],
    )
    assemble_and_store_twin(
        db_session, patient_id="patient-B", emr_embedding=[1.0], emr_pipeline_version="emr-v0.1.0",
        emr_summary={"diagnoses": [], "medications": [], "symptoms": []}, genomic_embedding=[1.0],
        genomic_pipeline_version="genomics-v0.1.0", genomic_summary=GENOMIC_SUMMARY, wearable_embedding=[1.0],
        wearable_pipeline_version="wearable-v0.1.0", wearable_summary=WEARABLE_SUMMARY,
    )
    persist_clinical_events(
        db_session, patient_id="patient-B", twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[ClinicalEvent(patient_id="patient-B", pipeline_version="emr-v0.1.0", event_type="diagnosis",
                                 text="Essential hypertension", source="structured", date="2018-01-01", resource_id="c2")],
        notes=[],
    )

    response = client.get("/patient/patient-A/summary")
    assert response.status_code == 200
    assert "Essential hypertension" not in response.text
    assert "patient-B" not in response.text


# ---------------------------------------------------------------------------
# GET /patient/{id}/timeline
# ---------------------------------------------------------------------------


def test_timeline_endpoint_returns_chronological_entries(client, seeded_twin_with_events):
    response = client.get("/patient/patient-test/timeline")
    assert response.status_code == 200

    data = response.json()
    assert data["patient_id"] == "patient-test"
    assert len(data["entries"]) == 1
    entry = data["entries"][0]
    assert entry["evidence_id"] == "clinical_event:1"
    assert entry["domain"] == "emr"
    assert entry["record_type"] == "diagnosis"
    assert entry["text"] == "Fibromyalgia"
    assert entry["date"] == "2018-01-01"
    assert entry["date_display"]
    assert entry["resource_id"] == "cond-1"


def test_timeline_endpoint_returns_empty_entries_when_twin_exists_but_no_evidence_persisted(client, seeded_twin):
    """Distinct from 404 -- a twin assembled before Phase 16A persisted EMR evidence (or one
    with no EMR data at all) still has a valid Timeline, just an empty one."""
    response = client.get("/patient/patient-test/timeline")
    assert response.status_code == 200
    assert response.json() == {"patient_id": "patient-test", "entries": []}


def test_timeline_endpoint_returns_404_for_unknown_patient(client):
    response = client.get("/patient/no-such-patient/timeline")
    assert response.status_code == 404


def test_timeline_endpoint_excludes_note_derived_heuristic_noise(client, seeded_twin_with_events, db_session):
    persist_clinical_events(
        db_session, patient_id="patient-test", twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[
            ClinicalEvent(patient_id="patient-test", pipeline_version="emr-v0.1.0", event_type="diagnosis",
                           text="history", source="note", date="2018-01-01"),
        ],
        notes=[],
    )

    response = client.get("/patient/patient-test/timeline")
    assert response.status_code == 200
    texts = [e["text"] for e in response.json()["entries"]]
    assert "history" not in texts
    assert "Fibromyalgia" in texts


# ---------------------------------------------------------------------------
# GET /patient/{id}/hypotheses
# ---------------------------------------------------------------------------


def test_hypotheses_endpoint_returns_200_with_source_references(client, seeded_hypothesis):
    response = client.get("/patient/patient-test/hypotheses")
    assert response.status_code == 200

    data = response.json()
    assert data["patient_id"] == "patient-test"
    assert len(data["hypotheses"]) == 1

    hypothesis = data["hypotheses"][0]
    assert set(hypothesis.keys()) == {
        "id",
        "created_at",
        "created_at_relative",
        "model",
        "subgroup_trait",
        "supporting_evidence",
        "confidence",
        "source_embedding_ids",
    }
    assert hypothesis["subgroup_trait"] == "test subgroup trait"
    assert hypothesis["source_embedding_ids"] == [
        embedding_id("patient-test", 1, "emr"),
        embedding_id("patient-test", 1, "genomic"),
    ]


def test_hypotheses_endpoint_returns_200_with_empty_list_for_patient_with_none(client, seeded_twin):
    """A patient with no hypotheses yet is a valid empty result, not a 404."""
    response = client.get("/patient/patient-test/hypotheses")
    assert response.status_code == 200
    assert response.json() == {"patient_id": "patient-test", "hypotheses": []}


# ---------------------------------------------------------------------------
# GET /patient/{id}/audit-log
# ---------------------------------------------------------------------------


def test_audit_log_endpoint_merges_twin_identity_rows_and_domain_source_id_rows(client, db_session, seeded_twin):
    # Logged directly under the twin's own unified patient_id (digital_twin_assembly stage).
    log_audit_event(
        db=db_session, patient_id="patient-test", pipeline_stage="digital_twin_assembly",
        action="assemble_and_store_twin", pipeline_version="emr=emr-v0.1.0",
    )
    # Logged under each domain's raw source ID, exactly how the real pipelines log it.
    log_audit_event(
        db=db_session, patient_id=EMR_SOURCE_ID, pipeline_stage="emr_pipeline",
        action="run_emr_pipeline_for_patient", pipeline_version="emr-v0.1.0",
    )
    log_audit_event(
        db=db_session, patient_id=GENOMIC_SOURCE_ID, pipeline_stage="genomics_pipeline",
        action="run_genomics_pipeline", pipeline_version="genomics-v0.1.0",
    )
    # A row under some unrelated ID -- must never leak into this patient's audit log.
    log_audit_event(
        db=db_session, patient_id="unrelated-id", pipeline_stage="emr_pipeline",
        action="run_emr_pipeline_for_patient", pipeline_version="emr-v0.1.0",
    )

    response = client.get("/patient/patient-test/audit-log")
    assert response.status_code == 200

    data = response.json()
    assert data["patient_id"] == "patient-test"
    stages = {row["pipeline_stage"] for row in data["audit_log"]}
    assert stages == {"digital_twin_assembly", "emr_pipeline", "genomics_pipeline"}
    assert all(row["patient_id"] != "unrelated-id" for row in data["audit_log"])
    for row in data["audit_log"]:
        assert set(row.keys()) == {
            "id", "timestamp", "timestamp_relative", "patient_id", "pipeline_stage",
            "action", "source_file", "pipeline_version",
        }
        assert row["timestamp_relative"]


def test_audit_log_endpoint_includes_the_assembly_row_assemble_and_store_twin_itself_logs(client, seeded_twin):
    """assemble_and_store_twin() (seeded_twin's own fixture) logs its own digital_twin_assembly
    row as a side effect -- so a freshly-seeded twin's audit log is never actually empty."""
    response = client.get("/patient/patient-test/audit-log")
    assert response.status_code == 200

    data = response.json()
    assert data["patient_id"] == "patient-test"
    assert [row["pipeline_stage"] for row in data["audit_log"]] == ["digital_twin_assembly"]


def test_audit_log_endpoint_returns_empty_list_for_unknown_patient_not_404(client):
    """Not a 404: an unknown patient simply has no twin to look up domain source_ids from, and
    get_audit_log_entries() itself just returns an empty list for a patient with no rows."""
    response = client.get("/patient/no-such-patient/audit-log")
    assert response.status_code == 200
    assert response.json() == {"patient_id": "no-such-patient", "audit_log": []}


# ---------------------------------------------------------------------------
# GET /patient/{id}/trace/{domain}
# ---------------------------------------------------------------------------


def test_trace_endpoint_returns_domain_data_joined_with_that_domains_audit_rows(client, db_session, seeded_twin):
    log_audit_event(
        db=db_session, patient_id=EMR_SOURCE_ID, pipeline_stage="emr_pipeline",
        action="run_emr_pipeline_for_patient", pipeline_version="emr-v0.1.0", source_file="patient.json",
    )
    # A different domain's row under a different source ID -- must not leak into /trace/emr.
    log_audit_event(
        db=db_session, patient_id=GENOMIC_SOURCE_ID, pipeline_stage="genomics_pipeline",
        action="run_genomics_pipeline", pipeline_version="genomics-v0.1.0",
    )

    response = client.get("/patient/patient-test/trace/emr")
    assert response.status_code == 200

    data = response.json()
    assert data["patient_id"] == "patient-test"
    assert data["domain"] == "emr"
    assert data["source_id"] == EMR_SOURCE_ID
    assert data["embedding_id"] == embedding_id("patient-test", 1, "emr")
    assert data["summary"] == EMR_SUMMARY
    assert data["missing_data"] == EMR_MISSING_DATA
    assert len(data["audit_log"]) == 1
    assert data["audit_log"][0]["pipeline_stage"] == "emr_pipeline"
    assert data["audit_log"][0]["source_file"] == "patient.json"


def test_trace_endpoint_returns_empty_audit_log_when_no_source_id_recorded(client, db_session):
    """A twin assembled without source_ids (e.g. from before that column existed) still returns
    its domain data -- just with an empty audit_log, not an error."""
    assemble_and_store_twin(
        db_session,
        patient_id="patient-no-source",
        emr_embedding=EMR_EMBEDDING,
        emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY,
        genomic_embedding=GENOMIC_EMBEDDING,
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY,
        wearable_embedding=WEARABLE_EMBEDDING,
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY,
    )

    response = client.get("/patient/patient-no-source/trace/emr")
    assert response.status_code == 200
    data = response.json()
    assert data["source_id"] is None
    assert data["missing_data"] is None
    assert data["audit_log"] == []


def test_trace_endpoint_returns_400_for_unknown_domain(client, seeded_twin):
    response = client.get("/patient/patient-test/trace/not_a_real_domain")
    assert response.status_code == 400


def test_trace_endpoint_returns_404_for_unknown_patient(client):
    response = client.get("/patient/no-such-patient/trace/emr")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# GET /hypothesis/{id}/sources
# ---------------------------------------------------------------------------


def test_hypothesis_sources_endpoint_resolves_every_source_embedding_id(client, seeded_hypothesis):
    response = client.get(f"/hypothesis/{seeded_hypothesis.id}/sources")
    assert response.status_code == 200

    data = response.json()
    assert data["hypothesis_id"] == seeded_hypothesis.id
    assert data["subgroup_trait"] == "test subgroup trait"
    assert data["created_at_relative"]
    assert data["unresolved"] == []
    assert len(data["sources"]) == 2

    sources_by_domain = {s["domain"]: s for s in data["sources"]}
    assert sources_by_domain["emr"]["patient_id"] == "patient-test"
    assert sources_by_domain["emr"]["summary"] == EMR_SUMMARY
    assert sources_by_domain["genomic"]["summary"] == GENOMIC_SUMMARY


def test_hypothesis_sources_endpoint_returns_404_for_unknown_hypothesis_id(client):
    response = client.get("/hypothesis/999999/sources")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# GET /patients/search
# ---------------------------------------------------------------------------


def test_search_endpoint_returns_200_with_matches(client, seeded_twin):
    response = client.get(
        "/patients/search", params={"domain": "emr", "field": "diagnoses", "contains": "Fibromyalgia"}
    )
    assert response.status_code == 200

    data = response.json()
    assert data["domain"] == "emr"
    assert data["field"] == "diagnoses"
    assert data["matches"] == [{"patient_id": "patient-test", "version": 1, "matched_value": "Fibromyalgia"}]


def test_search_endpoint_returns_empty_matches_when_nothing_matches(client, seeded_twin):
    response = client.get(
        "/patients/search", params={"domain": "emr", "field": "diagnoses", "contains": "no-such-diagnosis"}
    )
    assert response.status_code == 200
    assert response.json()["matches"] == []


def test_search_endpoint_returns_400_for_unknown_field(client, seeded_twin):
    response = client.get(
        "/patients/search", params={"domain": "emr", "field": "not_a_real_field", "contains": "x"}
    )
    assert response.status_code == 400


def test_search_endpoint_returns_400_when_no_operator_given(client, seeded_twin):
    response = client.get("/patients/search", params={"domain": "emr", "field": "diagnoses"})
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# POST /patient/{id}/ask -- the one endpoint that calls Claude live, on request
# ---------------------------------------------------------------------------


def test_ask_endpoint_returns_grounded_answer_with_sources(client, seeded_twin_with_events, mock_qa_client):
    mock_qa_client.messages.create.side_effect = [
        SimpleNamespace(content=[_tool_use("get_conditions", {})]),
        SimpleNamespace(
            content=[
                _tool_use(
                    "answer_question",
                    {"found": True, "answer": "The patient has Fibromyalgia.", "citations": ["clinical_event:1"]},
                )
            ]
        ),
    ]

    response = client.post("/patient/patient-test/ask", json={"question": "What conditions does this patient have?"})
    assert response.status_code == 200

    data = response.json()
    assert data["patient_id"] == "patient-test"
    assert data["question"] == "What conditions does this patient have?"
    assert data["found"] is True
    assert data["answer"] == "The patient has Fibromyalgia."
    assert len(data["sources"]) == 1
    source = data["sources"][0]
    assert source["evidence_id"] == "clinical_event:1"
    assert source["domain"] == "emr"
    assert source["text"] == "Fibromyalgia"
    assert source["date_display"]  # a relative/age display string, not just the raw date


def test_ask_endpoint_source_includes_sex_and_age_for_a_demographics_citation(client, db_session, mock_qa_client):
    """Regression test: PatientToolkit.get_demographics()'s evidence has no "text" field of its
    own -- without _format_source()'s special case, a citation to it would silently come back
    with an empty source, even though Claude's own answer text already drew on the real value."""
    assemble_and_store_twin(
        db_session, patient_id="patient-test", demographics={"sex": "F", "current_age_years": 42},
        emr_embedding=EMR_EMBEDDING, emr_pipeline_version="emr-v0.1.0", emr_summary=EMR_SUMMARY,
        genomic_embedding=GENOMIC_EMBEDDING, genomic_pipeline_version="genomics-v0.1.0", genomic_summary=GENOMIC_SUMMARY,
        wearable_embedding=WEARABLE_EMBEDDING, wearable_pipeline_version="wearable-v0.1.0", wearable_summary=WEARABLE_SUMMARY,
    )
    mock_qa_client.messages.create.side_effect = [
        SimpleNamespace(content=[_tool_use("get_demographics", {})]),
        SimpleNamespace(
            content=[
                _tool_use(
                    "answer_question",
                    {"found": True, "answer": "Female, approximately 42.", "citations": ["demographics:patient-test:v1"]},
                )
            ]
        ),
    ]

    response = client.post("/patient/patient-test/ask", json={"question": "What is this patient's sex and age?"})
    assert response.status_code == 200
    source = response.json()["sources"][0]
    assert source["record_type"] == "demographics"
    assert "F" in source["text"] and "42" in source["text"]


def test_ask_endpoint_returns_the_fixed_message_when_not_found(client, seeded_twin_with_events, mock_qa_client):
    mock_qa_client.messages.create.side_effect = [
        SimpleNamespace(content=[_tool_use("answer_question", {"found": False, "answer": "", "citations": []})])
    ]

    response = client.post("/patient/patient-test/ask", json={"question": "Does this patient have a dragon tattoo?"})
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is False
    assert data["answer"] == CANNOT_FIND_MESSAGE
    assert data["sources"] == []


def test_ask_endpoint_falls_back_gracefully_on_a_fabricated_citation_not_a_500(
    client, seeded_twin_with_events, mock_qa_client
):
    """The endpoint must never surface a raw exception to the caller for this -- the citation
    whitelist rejection is caught internally (src.patient_qa.reasoning.
    answer_patient_question_and_log) and turned into the same safe fallback response."""
    mock_qa_client.messages.create.side_effect = [
        SimpleNamespace(content=[_tool_use("get_conditions", {})]),
        SimpleNamespace(
            content=[_tool_use("answer_question", {"found": True, "answer": "Fabricated", "citations": ["nope:1"]})]
        ),
    ]

    response = client.post("/patient/patient-test/ask", json={"question": "What conditions does this patient have?"})
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is False
    assert data["answer"] == CANNOT_FIND_MESSAGE
    assert data["sources"] == []


def test_ask_endpoint_returns_404_for_unknown_patient(client, mock_qa_client):
    response = client.post("/patient/no-such-patient/ask", json={"question": "What conditions does this patient have?"})
    assert response.status_code == 404


def test_ask_endpoint_returns_403_when_disabled(client, seeded_twin_with_events, mock_qa_client, monkeypatch):
    monkeypatch.setattr(api_main, "ENABLE_PATIENT_QA", False)
    response = client.post("/patient/patient-test/ask", json={"question": "What conditions does this patient have?"})
    assert response.status_code == 403


def test_ask_endpoint_returns_403_when_disabled_even_with_no_api_key_configured(
    client, seeded_twin_with_events, monkeypatch
):
    """Regression test for a real bug found running this in Docker: constructing a real
    Anthropic client used to happen eagerly, as a FastAPI Depends(...) parameter, before the
    route body's own ENABLE_PATIENT_QA check ever ran -- so a container with no
    ANTHROPIC_API_KEY at all turned every disabled/unknown-patient/rate-limited request into an
    unconditional 500 instead of the intended 403/404/429. Deliberately does NOT use
    mock_qa_client here -- the whole point is confirming the 403 fires even when the real
    get_qa_client() would fail."""
    monkeypatch.setattr(api_main, "ENABLE_PATIENT_QA", False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    response = client.post("/patient/patient-test/ask", json={"question": "What conditions does this patient have?"})
    assert response.status_code == 403


def test_ask_endpoint_returns_503_when_feature_enabled_but_no_api_key_configured(
    client, seeded_twin_with_events, monkeypatch
):
    def _raise_no_api_key():
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr(api_main, "get_qa_client", _raise_no_api_key)
    response = client.post("/patient/patient-test/ask", json={"question": "What conditions does this patient have?"})
    assert response.status_code == 503


def test_ask_endpoint_returns_429_when_rate_limit_exceeded(client, seeded_twin_with_events, mock_qa_client):
    mock_qa_client.messages.create.side_effect = lambda *a, **k: SimpleNamespace(
        content=[_tool_use("answer_question", {"found": False, "answer": "", "citations": []})]
    )
    original_limit = patient_qa_rate_limiter.limit_per_minute
    patient_qa_rate_limiter.limit_per_minute = 1
    patient_qa_rate_limiter.reset()
    try:
        first = client.post("/patient/patient-test/ask", json={"question": "q1"})
        second = client.post("/patient/patient-test/ask", json={"question": "q2"})
    finally:
        patient_qa_rate_limiter.limit_per_minute = original_limit
        patient_qa_rate_limiter.reset()

    assert first.status_code == 200
    assert second.status_code == 429


def test_ask_endpoint_never_returns_another_patients_evidence(client, db_session, mock_qa_client):
    """Two patients seeded in the same database; asking about patient-A must never surface
    patient-B's clinical_events, even though both exist in the same table."""
    assemble_and_store_twin(
        db_session, patient_id="patient-A", emr_embedding=[1.0], emr_pipeline_version="emr-v0.1.0",
        emr_summary={"diagnoses": ["Fibromyalgia"], "medications": [], "symptoms": []},
        genomic_embedding=[1.0], genomic_pipeline_version="genomics-v0.1.0", genomic_summary=GENOMIC_SUMMARY,
        wearable_embedding=[1.0], wearable_pipeline_version="wearable-v0.1.0", wearable_summary=WEARABLE_SUMMARY,
    )
    persist_clinical_events(
        db_session, patient_id="patient-A", twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[ClinicalEvent(patient_id="patient-A", pipeline_version="emr-v0.1.0", event_type="diagnosis",
                                 text="Fibromyalgia", source="structured", date="2018-01-01", resource_id="c1")],
        notes=[],
    )
    assemble_and_store_twin(
        db_session, patient_id="patient-B", emr_embedding=[1.0], emr_pipeline_version="emr-v0.1.0",
        emr_summary={"diagnoses": ["Essential hypertension"], "medications": [], "symptoms": []},
        genomic_embedding=[1.0], genomic_pipeline_version="genomics-v0.1.0", genomic_summary=GENOMIC_SUMMARY,
        wearable_embedding=[1.0], wearable_pipeline_version="wearable-v0.1.0", wearable_summary=WEARABLE_SUMMARY,
    )
    persist_clinical_events(
        db_session, patient_id="patient-B", twin_version=1, pipeline_version="emr-v0.1.0",
        timeline=[ClinicalEvent(patient_id="patient-B", pipeline_version="emr-v0.1.0", event_type="diagnosis",
                                 text="Essential hypertension", source="structured", date="2018-01-01", resource_id="c2")],
        notes=[],
    )

    def answer_from_evidence(*args, **kwargs):
        messages = kwargs["messages"]
        if isinstance(messages[-1]["content"], str):
            return SimpleNamespace(content=[_tool_use("get_conditions", {})])
        evidence = json.loads(messages[-1]["content"][0]["content"])
        return SimpleNamespace(
            content=[_tool_use("answer_question", {
                "found": True, "answer": evidence[0]["text"], "citations": [evidence[0]["evidence_id"]],
            })]
        )

    mock_qa_client.messages.create.side_effect = answer_from_evidence
    response = client.post("/patient/patient-A/ask", json={"question": "What conditions does this patient have?"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Fibromyalgia"
    assert "Essential hypertension" not in response.text
    assert "patient-B" not in response.text


# ---------------------------------------------------------------------------
# De-identification boundary: no raw Synthea identifier ever reaches an API response body.
# Runs against the REAL data/processed/twin.db via a fresh TestClient with no
# dependency_overrides -- the exact wiring any other HTTP client of the running API has -- not
# the isolated per-test fixture every other test in this file uses. Matches the "run against real
# data, check no real identifier leaked" convention already established in
# tests/test_governance.py's test_phi_check_on_real_deidentified_emr_output_finds_no_actual_patient_identifiers,
# but at the actual network-facing API boundary this query/trace layer added, rather than at
# governance's own internal PHI-check module boundary.
# ---------------------------------------------------------------------------


def test_api_responses_never_leak_a_raw_patient_identifier_end_to_end():
    """Every known real identifier (given/family name, phone, SSN, driver's license/passport
    number, street address line, city, birth date) pulled from each of the 5 raw Synthea
    bundles' pre-scrub Patient resource must never appear in any query/trace-layer response body,
    for any real patient or hypothesis currently stored -- including on *another* patient's
    page, not just checked against that patient's own identifiers.

    One deliberate carve-out: each patient's own raw Synthea `Patient.id` (a synthetic record
    UUID, not a HIPAA Safe-Harbor identifier category like name/SSN/DOB) is excluded from that
    patient's own deny-list. `DigitalTwin.emr_source_id` intentionally stores, and
    `/patient/{id}/trace/emr`'s `source_id` field intentionally serves, that exact value as a
    provenance pointer (Phase 13) -- a deliberate, already-documented design choice (demo-
    convention pairing across unrelated public datasets, not a real identity claim), distinct
    from the real identifier categories this test otherwise enforces strictly.
    """
    deny_terms: set[str] = set()
    source_ids: set[str] = set()
    for bundle_path in discover_patient_bundles("data/raw/emr"):
        raw = load_patient_bundle(bundle_path, "deny-term-scan", notes_dir="data/raw/emr_notes")
        source_ids.add(raw.patient_id.lower())
        deny_terms.update(term.lower() for term in known_identifier_strings(raw.demographics))
    deny_terms -= source_ids  # the carve-out described above

    real_client = TestClient(app)  # deliberately NOT the `client`/`db_session` fixtures above
    patient_ids = real_client.get("/patients").json()["patient_ids"]
    assert patient_ids  # sanity: the real demo database actually has patients to check

    bodies: list[tuple[str, str]] = []
    for patient_id in patient_ids:
        for path in (
            f"/patient/{patient_id}/full-twin",
            f"/patient/{patient_id}/emr",
            f"/patient/{patient_id}/genomic",
            f"/patient/{patient_id}/wearable",
            f"/patient/{patient_id}/hypotheses",
            f"/patient/{patient_id}/audit-log",
            f"/patient/{patient_id}/trace/emr",
            f"/patient/{patient_id}/trace/genomic",
            f"/patient/{patient_id}/trace/wearable",
            f"/patient/{patient_id}/identity-mapping",
            f"/patient/{patient_id}/summary",
            f"/patient/{patient_id}/timeline",
        ):
            response = real_client.get(path)
            assert response.status_code == 200
            bodies.append((path, response.text))

        for hypothesis in real_client.get(f"/patient/{patient_id}/hypotheses").json()["hypotheses"]:
            path = f"/hypothesis/{hypothesis['id']}/sources"
            response = real_client.get(path)
            assert response.status_code == 200
            bodies.append((path, response.text))

    assert bodies  # sanity: actually checked something

    for path, body in bodies:
        lowered = body.lower()
        for term in deny_terms:
            assert term not in lowered, f"{path!r} response body contains a raw identifier: {term!r}"


def test_ask_and_evidence_responses_never_leak_a_raw_patient_identifier_end_to_end(monkeypatch):
    """Same deny-list convention and real database as the GET-only sweep above, extended to
    POST /patient/{id}/ask and its evidence panel (per the user's explicit instruction) -- the
    one endpoint that test deliberately skips, since it calls Claude. Here the Claude call is
    mocked (no live API key needed, same convention as every other automated test in this
    project) with a worst-case script: cite and echo back *every* piece of evidence a lookup
    tool returns, so if any persisted clinical_events/clinical_notes row for a real patient
    still carried a raw identifier, this would surface it in the answer text."""
    deny_terms: set[str] = set()
    source_ids: set[str] = set()
    for bundle_path in discover_patient_bundles("data/raw/emr"):
        raw = load_patient_bundle(bundle_path, "deny-term-scan", notes_dir="data/raw/emr_notes")
        source_ids.add(raw.patient_id.lower())
        deny_terms.update(term.lower() for term in known_identifier_strings(raw.demographics))
    deny_terms -= source_ids

    _LOOKUP_SEQUENCE = ["get_conditions", "get_medications", "get_notes"]

    def echo_everything(*args, **kwargs):
        messages = kwargs["messages"]
        # Count how many lookup tool calls have already happened by counting prior tool_result
        # messages -- picks the next lookup in _LOOKUP_SEQUENCE, then answers once all are done.
        completed = sum(1 for m in messages if m["role"] == "user" and isinstance(m["content"], list))
        if completed < len(_LOOKUP_SEQUENCE):
            return SimpleNamespace(content=[_tool_use(_LOOKUP_SEQUENCE[completed], {}, id_=f"t{completed}")])

        all_evidence = []
        for message in messages:
            if message["role"] == "user" and isinstance(message["content"], list):
                all_evidence.extend(json.loads(message["content"][0]["content"]))

        if not all_evidence:
            return SimpleNamespace(
                content=[_tool_use("answer_question", {"found": False, "answer": "", "citations": []})]
            )
        answer_text = " | ".join(e["text"] for e in all_evidence)
        citations = [e["evidence_id"] for e in all_evidence]
        return SimpleNamespace(
            content=[_tool_use("answer_question", {"found": True, "answer": answer_text, "citations": citations})]
        )

    mock_client = MagicMock(spec=anthropic.Anthropic)
    mock_client.messages.create.side_effect = echo_everything

    real_client = TestClient(app)
    monkeypatch.setattr(api_main, "get_qa_client", lambda: mock_client)
    patient_ids = real_client.get("/patients").json()["patient_ids"]
    assert patient_ids

    bodies: list[tuple[str, str]] = []
    for patient_id in patient_ids:
        patient_qa_rate_limiter.reset()
        response = real_client.post(f"/patient/{patient_id}/ask", json={"question": "What conditions does this patient have?"})
        assert response.status_code == 200
        bodies.append((f"/patient/{patient_id}/ask", response.text))
    patient_qa_rate_limiter.reset()

    for path, body in bodies:
        lowered = body.lower()
        for term in deny_terms:
            assert term not in lowered, f"{path!r} response body contains a raw identifier: {term!r}"


# ---------------------------------------------------------------------------
# GET /demo/simulated-gaps -- reads back scripts/run_simulated_gap_demo.py's precomputed
# result; never runs anything itself, same read-only posture as every other endpoint.
# ---------------------------------------------------------------------------


def test_simulated_gap_demo_endpoint_returns_404_when_not_yet_run(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api_main, "SIMULATED_GAP_DEMO_PATH", tmp_path / "does-not-exist.json")
    response = client.get("/demo/simulated-gaps")
    assert response.status_code == 404


def test_simulated_gap_demo_endpoint_returns_the_precomputed_labeled_result(client, monkeypatch, tmp_path):
    demo_path = tmp_path / "simulated_gap_demo.json"
    payload = {
        "label": "SIMULATED GAPS - demo only",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "domains": {
            "emr": {
                "missing_data": {"missing": ["no diagnosis events extracted"], "flagged": True, "imputed": False},
                "injected_gap": "Condition entries removed from a copy",
            }
        },
    }
    demo_path.write_text(json.dumps(payload))
    monkeypatch.setattr(api_main, "SIMULATED_GAP_DEMO_PATH", demo_path)

    response = client.get("/demo/simulated-gaps")
    assert response.status_code == 200
    assert response.json() == payload
