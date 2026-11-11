from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx
import jsonschema
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.base import Base
from src.digital_twin.assembly import assemble_and_store_twin
from src.fusion_layer.clustering import cluster_twins
from src.fusion_layer.formatting import embedding_id, format_cluster_summary, format_patient_summary, parse_embedding_id
from src.fusion_layer.models import Hypothesis
from src.fusion_layer.reasoning import (
    HYPOTHESIS_JSON_SCHEMA,
    _call_claude,
    generate_and_store_hypothesis,
    generate_hypothesis,
    store_hypothesis,
)
from src.fusion_layer.retrieval import get_hypothesis_sources
from src.fusion_layer.vector_store import get_chroma_client, query_similar, upsert_twin_embeddings


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


_EMPTY_EMR_SUMMARY = {"diagnoses": [], "medications": [], "symptoms": []}
_EMPTY_GENOMIC_SUMMARY = {"pathway_scores": {}, "ancestry_pcs": []}
_EMPTY_WEARABLE_SUMMARY = {
    "mean_activation_score": None,
    "max_activation_score": None,
    "num_windows": 0,
    "interpretation": "n/a",
}


def _make_twin(
    db,
    patient_id: str,
    emr_offset: float,
    genomic_offset: float,
    wearable_offset: float,
    emr_summary: dict | None = None,
    genomic_summary: dict | None = None,
    wearable_summary: dict | None = None,
):
    """A digital twin with embeddings offset from zero by a fixed amount -- lets clustering
    tests build two clearly-separable groups without needing real pipeline output. Labeled
    clinical summaries default to empty/placeholder (irrelevant to clustering/storage tests);
    formatting tests pass real ones explicitly."""
    return assemble_and_store_twin(
        db,
        patient_id=patient_id,
        emr_embedding=[emr_offset] * 8,
        emr_pipeline_version="emr-v0.1.0",
        emr_summary=emr_summary or _EMPTY_EMR_SUMMARY,
        genomic_embedding=[genomic_offset] * 5,
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=genomic_summary or _EMPTY_GENOMIC_SUMMARY,
        wearable_embedding=[wearable_offset] * 4,
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=wearable_summary or _EMPTY_WEARABLE_SUMMARY,
    )


VALID_HYPOTHESIS = {
    "subgroup_trait": "Elevated inflammatory pathway signal with suppressed HRV",
    "supporting_evidence": [
        "Genomic domain mean per-dimension value is markedly higher than the cohort baseline",
        "Wearable domain L2 norm is elevated relative to the other cluster",
    ],
    "confidence": 0.62,
    "source_embedding_ids": [],  # filled in per-test with real candidate IDs
}


def _mock_client_returning(hypothesis: dict) -> MagicMock:
    client = MagicMock(spec=anthropic.Anthropic)
    tool_use_block = SimpleNamespace(type="tool_use", input=hypothesis, id="toolu_fake", name="record_hypothesis")
    client.messages.create.return_value = SimpleNamespace(content=[tool_use_block])
    return client


# ---------------------------------------------------------------------------
# formatting.py
# ---------------------------------------------------------------------------


EMR_SUMMARY_A = {
    "diagnoses": ["Fibromyalgia", "Essential hypertension"],
    "medications": ["Metformin"],
    "symptoms": ["back pain"],
}
GENOMIC_SUMMARY_A = {
    "pathway_scores": {"Inflammatory mediator regulation of TRP channels": 2.3, "Drug metabolism": 0.0},
    "ancestry_pcs": [0.5, -0.1],
}
WEARABLE_SUMMARY_A = {
    "mean_activation_score": 0.71,
    "max_activation_score": 0.9,
    "num_windows": 5,
    "interpretation": "high autonomic/stress activation",
}

EMR_SUMMARY_B = {"diagnoses": ["Fibromyalgia"], "medications": ["Metformin", "Lisinopril"], "symptoms": []}
GENOMIC_SUMMARY_B = {
    "pathway_scores": {"Inflammatory mediator regulation of TRP channels": 1.1, "Drug metabolism": 0.4},
    "ancestry_pcs": [0.4, -0.2],
}
WEARABLE_SUMMARY_B = {
    "mean_activation_score": 0.60,
    "max_activation_score": 0.8,
    "num_windows": 4,
    "interpretation": "moderate autonomic/stress activation",
}

# Vector-math language the old, embedding-stats-based formatting used to emit -- none of this
# should appear anywhere once formatting.py builds text from labeled clinical summaries instead.
_VECTOR_MATH_MARKERS = ("L2_norm", "mean=", "std=", "dim=")


def test_format_patient_summary_reads_clinically_not_statistically(db):
    twin = _make_twin(
        db, "patient-1", 1.0, 2.0, 3.0, EMR_SUMMARY_A, GENOMIC_SUMMARY_A, WEARABLE_SUMMARY_A
    )
    text = format_patient_summary(twin)

    for domain in ("emr", "genomic", "wearable"):
        assert domain in text
        assert embedding_id("patient-1", 1, domain) in text

    # Actual clinical facts, not vector statistics.
    assert "Fibromyalgia" in text
    assert "Metformin" in text
    assert "back pain" in text
    assert "Inflammatory mediator regulation of TRP channels" in text
    assert "high autonomic/stress activation" in text
    for marker in _VECTOR_MATH_MARKERS:
        assert marker not in text

    # Never the embedding's own raw value list either.
    assert str(twin.emr_embedding) not in text
    assert str(twin.genomic_embedding) not in text
    assert str(twin.wearable_embedding) not in text


_MISSING_DATA_MARKER = "MISSING-DATA-MARKER-must-never-reach-the-prompt"


def test_format_patient_summary_never_includes_missing_data_flags(db):
    """Missing-data flags (src/{emr,genomics,wearable}_pipeline/missing_data.py) are an
    operational/governance signal about this twin's own data completeness, not clinical
    evidence -- the five-fixes design decision was to keep them out of the Claude prompt
    entirely. Confirms that by construction: a twin with a deliberately flagged,
    distinctively-marked emr_missing_data never surfaces that marker in the formatted text
    format_patient_summary()/format_cluster_summary() build (the only thing reasoning.py sends
    to Claude)."""
    twin = assemble_and_store_twin(
        db,
        patient_id="patient-1",
        emr_embedding=[1.0] * 8,
        emr_pipeline_version="emr-v0.1.0",
        emr_summary=EMR_SUMMARY_A,
        emr_missing_data={"missing": [_MISSING_DATA_MARKER], "flagged": True, "imputed": False},
        genomic_embedding=[1.0] * 5,
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=GENOMIC_SUMMARY_A,
        wearable_embedding=[1.0] * 4,
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=WEARABLE_SUMMARY_A,
    )

    patient_text = format_patient_summary(twin)
    cluster_text = format_cluster_summary([twin], cluster_id=0)

    assert _MISSING_DATA_MARKER not in patient_text
    assert _MISSING_DATA_MARKER not in cluster_text
    assert "missing_data" not in patient_text
    assert "missing_data" not in cluster_text
    # Sanity: the twin really does have this flag set, so an un-redacted implementation would
    # have failed the assertions above.
    assert twin.emr_missing_data["flagged"] is True


def test_format_cluster_summary_includes_every_member_and_shared_clinical_terms(db):
    twin_a = _make_twin(db, "patient-1", 1.0, 1.0, 1.0, EMR_SUMMARY_A, GENOMIC_SUMMARY_A, WEARABLE_SUMMARY_A)
    twin_b = _make_twin(db, "patient-2", 1.1, 1.1, 1.1, EMR_SUMMARY_B, GENOMIC_SUMMARY_B, WEARABLE_SUMMARY_B)
    text = format_cluster_summary([twin_a, twin_b], cluster_id=0)

    assert "patient-1" in text
    assert "patient-2" in text
    assert "Cluster 0" in text

    # Both patients share the "Fibromyalgia" diagnosis, "Metformin", and the same elevated
    # pathway -- the cluster-level aggregate should surface that shared clinical signal.
    assert "Fibromyalgia" in text
    assert "Metformin" in text
    assert "Inflammatory mediator regulation of TRP channels" in text
    for marker in _VECTOR_MATH_MARKERS:
        assert marker not in text


# ---------------------------------------------------------------------------
# clustering.py
# ---------------------------------------------------------------------------


def test_cluster_twins_groups_similar_patients_together(db):
    low_a = _make_twin(db, "low-1", 0.0, 0.0, 0.0)
    low_b = _make_twin(db, "low-2", 0.1, -0.1, 0.05)
    high_a = _make_twin(db, "high-1", 50.0, 50.0, 50.0)
    high_b = _make_twin(db, "high-2", 49.9, 50.1, 49.8)

    clusters = cluster_twins([low_a, low_b, high_a, high_b], n_clusters=2)

    assert len(clusters) == 2
    member_ids_per_cluster = [{t.patient_id for t in members} for members in clusters.values()]
    assert {"low-1", "low-2"} in member_ids_per_cluster
    assert {"high-1", "high-2"} in member_ids_per_cluster


def test_cluster_twins_caps_n_clusters_at_sample_count(db):
    twin = _make_twin(db, "patient-1", 0.0, 0.0, 0.0)
    clusters = cluster_twins([twin], n_clusters=5)
    assert len(clusters) == 1


# ---------------------------------------------------------------------------
# vector_store.py
# ---------------------------------------------------------------------------


def test_upsert_and_query_similar_round_trips_through_chromadb(db, tmp_path):
    twin = _make_twin(db, "patient-1", 1.0, 2.0, 3.0)
    client = get_chroma_client(persist_directory=str(tmp_path / "chroma_db"))

    ids_by_domain = upsert_twin_embeddings(client, twin)
    assert set(ids_by_domain.keys()) == {"emr", "genomic", "wearable"}
    assert ids_by_domain["emr"] == embedding_id("patient-1", 1, "emr")

    result = query_similar(client, "emr", twin.emr_embedding, n_results=1)
    assert result["ids"][0][0] == ids_by_domain["emr"]


# ---------------------------------------------------------------------------
# reasoning.py -- API call mocked, no live key required
# ---------------------------------------------------------------------------


def test_generate_hypothesis_returns_valid_schema_matching_json(db):
    candidate_ids = [embedding_id("patient-1", 1, "genomic"), embedding_id("patient-2", 1, "wearable")]
    hypothesis_payload = {**VALID_HYPOTHESIS, "source_embedding_ids": candidate_ids}
    client = _mock_client_returning(hypothesis_payload)

    result = generate_hypothesis(client, "some structured cluster summary", candidate_ids)

    # Doesn't raise == valid against the strict, predefined schema.
    jsonschema.validate(instance=result, schema=HYPOTHESIS_JSON_SCHEMA)
    assert set(result.keys()) == {"subgroup_trait", "supporting_evidence", "confidence", "source_embedding_ids"}
    assert isinstance(result["subgroup_trait"], str) and result["subgroup_trait"]
    assert isinstance(result["supporting_evidence"], list) and result["supporting_evidence"]
    assert isinstance(result["confidence"], float)
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["source_embedding_ids"] == candidate_ids
    client.messages.create.assert_called_once()


def test_generate_hypothesis_sends_labeled_clinical_summary_to_the_llm_not_vector_stats(db):
    """The whole point of formatting.py building clinical-language text: confirm that text --
    medication/diagnosis/pathway/activation labels -- is what actually lands in the message
    sent to Claude, not embedding statistics, by inspecting the mocked call's real arguments."""
    twin = _make_twin(
        db, "patient-1", 1.0, 2.0, 3.0, EMR_SUMMARY_A, GENOMIC_SUMMARY_A, WEARABLE_SUMMARY_A
    )
    candidate_ids = [embedding_id("patient-1", 1, "emr"), embedding_id("patient-1", 1, "genomic")]
    hypothesis_payload = {**VALID_HYPOTHESIS, "source_embedding_ids": candidate_ids}
    client = _mock_client_returning(hypothesis_payload)

    cluster_summary_text = format_patient_summary(twin)
    generate_hypothesis(client, cluster_summary_text, candidate_ids)

    call_kwargs = client.messages.create.call_args.kwargs
    sent_message = call_kwargs["messages"][0]["content"]

    assert "Fibromyalgia" in sent_message
    assert "Metformin" in sent_message
    assert "Inflammatory mediator regulation of TRP channels" in sent_message
    assert "high autonomic/stress activation" in sent_message
    for marker in _VECTOR_MATH_MARKERS:
        assert marker not in sent_message

    # The system prompt itself also steers toward clinical language, not vector statistics.
    assert "clinical language" in call_kwargs["system"]


def test_generate_hypothesis_rejects_schema_violations(db):
    candidate_ids = [embedding_id("patient-1", 1, "emr")]
    bad_payload = {**VALID_HYPOTHESIS, "confidence": 1.5, "source_embedding_ids": candidate_ids}
    client = _mock_client_returning(bad_payload)

    with pytest.raises(jsonschema.ValidationError):
        generate_hypothesis(client, "summary", candidate_ids)


def test_generate_hypothesis_rejects_hallucinated_source_ids(db):
    candidate_ids = [embedding_id("patient-1", 1, "emr")]
    payload = {**VALID_HYPOTHESIS, "source_embedding_ids": ["patient-999:v1:emr"]}
    client = _mock_client_returning(payload)

    with pytest.raises(ValueError):
        generate_hypothesis(client, "summary", candidate_ids)


def test_call_claude_retries_transient_errors_then_succeeds():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client = MagicMock(spec=anthropic.Anthropic)
    ok_response = SimpleNamespace(content=[SimpleNamespace(type="tool_use", input=VALID_HYPOTHESIS)])
    client.messages.create.side_effect = [
        anthropic.APIConnectionError(request=request),
        anthropic.APIConnectionError(request=request),
        ok_response,
    ]

    result = _call_claude(client, model="claude-sonnet-5", max_tokens=10, messages=[])

    assert result is ok_response
    assert client.messages.create.call_count == 3


def test_call_claude_does_not_retry_non_transient_errors():
    client = MagicMock(spec=anthropic.Anthropic)
    client.messages.create.side_effect = anthropic.AuthenticationError(
        "invalid key", response=httpx.Response(401, request=httpx.Request("POST", "https://api.anthropic.com")), body=None
    )

    with pytest.raises(anthropic.AuthenticationError):
        _call_claude(client, model="claude-sonnet-5", max_tokens=10, messages=[])

    assert client.messages.create.call_count == 1


# ---------------------------------------------------------------------------
# Storage: every stored hypothesis is traceable to at least one source embedding
# ---------------------------------------------------------------------------


def test_store_hypothesis_persists_source_embedding_ids(db):
    candidate_ids = [embedding_id("patient-1", 1, "genomic"), embedding_id("patient-1", 1, "wearable")]
    hypothesis_payload = {**VALID_HYPOTHESIS, "source_embedding_ids": candidate_ids}

    row = store_hypothesis(db, hypothesis_payload, model="claude-sonnet-5")

    assert row.id is not None
    assert len(row.source_embedding_ids) >= 1
    assert set(row.source_embedding_ids) == set(candidate_ids)

    fetched = db.query(Hypothesis).filter_by(id=row.id).one()
    assert len(fetched.source_embedding_ids) >= 1
    assert fetched.subgroup_trait == VALID_HYPOTHESIS["subgroup_trait"]


def test_generate_and_store_hypothesis_end_to_end_with_mocked_api(db):
    twin = _make_twin(db, "patient-1", 1.0, 2.0, 3.0)
    candidate_ids = [embedding_id("patient-1", 1, "emr"), embedding_id("patient-1", 1, "genomic")]
    hypothesis_payload = {**VALID_HYPOTHESIS, "source_embedding_ids": candidate_ids}
    client = _mock_client_returning(hypothesis_payload)

    summary_text = format_patient_summary(twin)
    row = generate_and_store_hypothesis(db, client, summary_text, candidate_ids)

    assert row.id is not None
    assert len(row.source_embedding_ids) >= 1
    for eid in row.source_embedding_ids:
        assert eid in candidate_ids  # every reference is traceable to a real candidate embedding

    all_rows = db.query(Hypothesis).all()
    assert len(all_rows) == 1
    assert all(len(h.source_embedding_ids) >= 1 for h in all_rows)


# ---------------------------------------------------------------------------
# formatting.py -- parse_embedding_id(), the inverse of embedding_id()
# ---------------------------------------------------------------------------


def test_parse_embedding_id_round_trips_with_embedding_id():
    eid = embedding_id("patient-1", 3, "genomic")
    assert parse_embedding_id(eid) == ("patient-1", 3, "genomic")


@pytest.mark.parametrize(
    "eid",
    [
        "patient-1:v1",  # too few parts
        "patient-1:v1:emr:extra",  # too many parts
        "patient-1:1:emr",  # missing the "v" prefix
        "patient-1:vX:emr",  # non-integer version
        "patient-1:v1:not_a_real_domain",  # unknown domain
        "",
    ],
)
def test_parse_embedding_id_returns_none_rather_than_raising_for_malformed_input(eid):
    assert parse_embedding_id(eid) is None


# ---------------------------------------------------------------------------
# retrieval.py -- get_hypothesis_sources(): resolves a hypothesis's source_embedding_ids into
# the real stored domain data each one names (the traceability guarantee, made queryable).
# ---------------------------------------------------------------------------


def test_get_hypothesis_sources_resolves_every_source_embedding_id(db):
    twin = _make_twin(db, "patient-1", 1.0, 2.0, 3.0, EMR_SUMMARY_A, GENOMIC_SUMMARY_A, WEARABLE_SUMMARY_A)
    candidate_ids = [embedding_id("patient-1", 1, "emr"), embedding_id("patient-1", 1, "genomic")]
    hypothesis_payload = {**VALID_HYPOTHESIS, "source_embedding_ids": candidate_ids}
    row = store_hypothesis(db, hypothesis_payload, model="claude-sonnet-5")

    result = get_hypothesis_sources(db, row.id)

    assert result["hypothesis"].id == row.id
    assert result["unresolved"] == []
    assert len(result["resolved"]) == 2
    resolved_by_domain = {source["domain"]: source for source in result["resolved"]}
    assert resolved_by_domain["emr"]["patient_id"] == "patient-1"
    assert resolved_by_domain["emr"]["version"] == 1
    assert resolved_by_domain["emr"]["summary"] == EMR_SUMMARY_A
    assert resolved_by_domain["emr"]["embedding_id"] == embedding_id("patient-1", 1, "emr")
    assert resolved_by_domain["genomic"]["summary"] == GENOMIC_SUMMARY_A
    assert twin.patient_id == "patient-1"  # sanity: the twin this test resolves against


def test_get_hypothesis_sources_returns_none_for_unknown_hypothesis_id(db):
    assert get_hypothesis_sources(db, 999999) is None


def test_get_hypothesis_sources_treats_a_malformed_or_nonexistent_id_as_unresolved(db):
    """This whitelist guarantee -- reasoning.generate_hypothesis() rejects any
    source_embedding_id outside its real candidate list before a hypothesis is ever stored --
    means `unresolved` should always be empty in practice. This test exercises the resolver's
    own defensive handling directly (bypassing that whitelist via store_hypothesis(), which
    doesn't enforce it), confirming a bad reference is reported, not a crash."""
    hypothesis_payload = {
        **VALID_HYPOTHESIS,
        "source_embedding_ids": ["not:a:real:embedding:id", "patient-999:v1:emr"],
    }
    row = store_hypothesis(db, hypothesis_payload, model="claude-sonnet-5")

    result = get_hypothesis_sources(db, row.id)

    assert result["resolved"] == []
    assert set(result["unresolved"]) == {"not:a:real:embedding:id", "patient-999:v1:emr"}
