import json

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
from src.emr_pipeline.deidentify import known_identifier_strings
from src.emr_pipeline.fhir_loader import discover_patient_bundles, load_patient_bundle
from src.fusion_layer.formatting import embedding_id
from src.fusion_layer.reasoning import store_hypothesis
from src.governance.audit import log_audit_event
from src.governance.identity_mapping import DEMO_CONVENTION_DISCLAIMER, record_identity_mapping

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
