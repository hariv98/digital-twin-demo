"""Tests for src/patient_qa/ -- per-patient question answering with a Claude tool-use loop,
validated against a mocked Claude client (no live ANTHROPIC_API_KEY needed to run this suite,
same convention as tests/test_fusion_layer.py)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.base import Base
from src.digital_twin.assembly import assemble_and_store_twin
from src.digital_twin.clinical_evidence import persist_clinical_events
from src.emr_pipeline.models import ClinicalEvent, ClinicalNote
from src.governance.models import AuditLogEntry
from src.patient_qa.reasoning import (
    CANNOT_FIND_MESSAGE,
    UngroundedAnswerError,
    answer_patient_question,
    answer_patient_question_and_log,
)
from src.patient_qa.rate_limit import RateLimiter
from src.patient_qa.tools import PatientToolkit

_EMPTY_GENOMIC_SUMMARY = {"pathway_scores": {}, "ancestry_pcs": []}
_EMPTY_WEARABLE_SUMMARY = {
    "mean_activation_score": None, "max_activation_score": None, "num_windows": 0, "interpretation": "n/a",
}


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


def _seed_patient(db, patient_id: str, diagnosis_text: str, medication_text: str) -> int:
    twin = assemble_and_store_twin(
        db,
        patient_id=patient_id,
        emr_embedding=np.array([1.0]),
        emr_pipeline_version="emr-v0.1.0",
        emr_summary={"diagnoses": [diagnosis_text], "medications": [medication_text], "symptoms": []},
        genomic_embedding=np.array([1.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=_EMPTY_GENOMIC_SUMMARY,
        wearable_embedding=np.array([1.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=_EMPTY_WEARABLE_SUMMARY,
    )
    persist_clinical_events(
        db,
        patient_id=patient_id,
        twin_version=twin.version,
        pipeline_version="emr-v0.1.0",
        timeline=[
            ClinicalEvent(
                patient_id=patient_id, pipeline_version="emr-v0.1.0", event_type="diagnosis",
                text=diagnosis_text, source="structured", date="2018-01-01", age_at_event_years=34,
                resource_id="cond-1",
            ),
            ClinicalEvent(
                patient_id=patient_id, pipeline_version="emr-v0.1.0", event_type="medication",
                text=medication_text, source="structured", date="2019-01-01", age_at_event_years=35,
                resource_id="med-1",
            ),
        ],
        notes=[
            ClinicalNote(
                patient_id=patient_id, pipeline_version="emr-v0.1.0", date="2018-01-01",
                text=f"Patient presented with {diagnosis_text.lower()}.", resource_id="note-1",
                age_at_note_years=34,
            ),
        ],
    )
    return twin.version


def _tool_use(name, input_, id_="t1"):
    return SimpleNamespace(type="tool_use", name=name, input=input_, id=id_)


def _mock_client_with_turns(turns: list) -> MagicMock:
    """`turns` is a list of SimpleNamespace(content=[...]) responses, or callables taking
    (args, kwargs) -> response, returned in order across successive messages.create() calls."""
    client = MagicMock(spec=anthropic.Anthropic)

    def side_effect(*args, **kwargs):
        turn = turns.pop(0)
        return turn(*args, **kwargs) if callable(turn) else turn

    client.messages.create.side_effect = side_effect
    return client


# ---------------------------------------------------------------------------
# answer_patient_question() -- the tool-use loop and citation whitelist
# ---------------------------------------------------------------------------


def test_returns_grounded_answer_citing_a_real_evidence_id(db):
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    client = _mock_client_with_turns(
        [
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
    )

    result = answer_patient_question(client, db, "patient-A", "What conditions does this patient have?")

    assert result["found"] is True
    assert result["answer"] == "The patient has Fibromyalgia."
    assert result["citations"] == ["clinical_event:1"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["text"] == "Fibromyalgia"


def test_returns_cannot_find_message_when_claude_reports_not_found(db):
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    client = _mock_client_with_turns(
        [SimpleNamespace(content=[_tool_use("answer_question", {"found": False, "answer": "", "citations": []})])]
    )

    result = answer_patient_question(client, db, "patient-A", "Does this patient have a dragon tattoo?")

    assert result == {"found": False, "answer": CANNOT_FIND_MESSAGE, "citations": [], "sources": []}


def test_ignores_whatever_text_claude_drafted_when_found_is_false(db):
    """The exact fixed wording is guaranteed by code, not by the model following instructions
    -- even if Claude's draft answer field contains something else, found=false always means
    CANNOT_FIND_MESSAGE verbatim."""
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    client = _mock_client_with_turns(
        [
            SimpleNamespace(
                content=[
                    _tool_use(
                        "answer_question",
                        {"found": False, "answer": "Maybe they have something, not sure", "citations": []},
                    )
                ]
            )
        ]
    )

    result = answer_patient_question(client, db, "patient-A", "What does this patient have?")

    assert result["answer"] == CANNOT_FIND_MESSAGE


def test_rejects_a_fabricated_citation(db):
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    client = _mock_client_with_turns(
        [
            SimpleNamespace(content=[_tool_use("get_conditions", {})]),
            SimpleNamespace(
                content=[
                    _tool_use(
                        "answer_question",
                        {"found": True, "answer": "Fabricated", "citations": ["clinical_event:999999"]},
                    )
                ]
            ),
        ]
    )

    with pytest.raises(UngroundedAnswerError):
        answer_patient_question(client, db, "patient-A", "What conditions does this patient have?")


def test_rejects_found_true_with_no_citations_at_all(db):
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    client = _mock_client_with_turns(
        [
            SimpleNamespace(content=[_tool_use("get_conditions", {})]),
            SimpleNamespace(
                content=[_tool_use("answer_question", {"found": True, "answer": "Ungrounded", "citations": []})]
            ),
        ]
    )

    with pytest.raises(UngroundedAnswerError):
        answer_patient_question(client, db, "patient-A", "What conditions does this patient have?")


def test_falls_back_when_claude_never_calls_a_tool(db):
    """tool_choice is forced to "any" so this shouldn't happen in practice, but the loop must
    still degrade safely rather than crash if a response somehow contains no tool_use block."""
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    client = _mock_client_with_turns([SimpleNamespace(content=[])])

    result = answer_patient_question(client, db, "patient-A", "What conditions does this patient have?")

    assert result["found"] is False
    assert result["answer"] == CANNOT_FIND_MESSAGE


def test_falls_back_after_max_tool_iterations_without_an_answer(db):
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    # Always calls a lookup tool, never answer_question -- the loop must still terminate.
    client = _mock_client_with_turns([SimpleNamespace(content=[_tool_use("get_conditions", {})])] * 10)

    result = answer_patient_question(client, db, "patient-A", "What conditions does this patient have?")

    assert result["found"] is False
    assert result["answer"] == CANNOT_FIND_MESSAGE


def test_multiple_tool_calls_across_turns_all_become_valid_citation_targets(db):
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    client = _mock_client_with_turns(
        [
            SimpleNamespace(content=[_tool_use("get_conditions", {}, id_="t1")]),
            SimpleNamespace(content=[_tool_use("get_medications", {}, id_="t2")]),
            SimpleNamespace(
                content=[
                    _tool_use(
                        "answer_question",
                        {
                            "found": True,
                            "answer": "The patient has Fibromyalgia and takes Metformin.",
                            "citations": ["clinical_event:1", "clinical_event:2"],
                        },
                    )
                ]
            ),
        ]
    )

    result = answer_patient_question(client, db, "patient-A", "What are this patient's conditions and medications?")

    assert result["found"] is True
    assert set(result["citations"]) == {"clinical_event:1", "clinical_event:2"}
    assert len(result["sources"]) == 2


# ---------------------------------------------------------------------------
# Cross-patient isolation -- the tools literally cannot return another patient's data
# ---------------------------------------------------------------------------


def test_patient_toolkit_never_returns_another_patients_evidence(db):
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    _seed_patient(db, "patient-B", "Essential hypertension", "Lisinopril")

    toolkit_a = PatientToolkit(db, "patient-A")
    conditions_a = toolkit_a.get_conditions()
    medications_a = toolkit_a.get_medications()

    assert [c["text"] for c in conditions_a] == ["Fibromyalgia"]
    assert [m["text"] for m in medications_a] == ["Metformin"]
    assert "Essential hypertension" not in [c["text"] for c in conditions_a]
    assert "Lisinopril" not in [m["text"] for m in medications_a]

    toolkit_b = PatientToolkit(db, "patient-B")
    assert [c["text"] for c in toolkit_b.get_conditions()] == ["Essential hypertension"]


def test_answer_patient_question_isolated_per_patient_even_with_the_same_question(db):
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    _seed_patient(db, "patient-B", "Essential hypertension", "Lisinopril")

    def answer_from_first_condition(*args, **kwargs):
        messages = kwargs["messages"]
        last_user_content = messages[-1]["content"]
        if isinstance(last_user_content, str):
            return SimpleNamespace(content=[_tool_use("get_conditions", {})])
        import json

        evidence = json.loads(last_user_content[0]["content"])
        eid = evidence[0]["evidence_id"]
        text = evidence[0]["text"]
        return SimpleNamespace(
            content=[_tool_use("answer_question", {"found": True, "answer": text, "citations": [eid]})]
        )

    client_a = _mock_client_with_turns([answer_from_first_condition, answer_from_first_condition])
    result_a = answer_patient_question(client_a, db, "patient-A", "What conditions does this patient have?")
    assert result_a["answer"] == "Fibromyalgia"

    client_b = _mock_client_with_turns([answer_from_first_condition, answer_from_first_condition])
    result_b = answer_patient_question(client_b, db, "patient-B", "What conditions does this patient have?")
    assert result_b["answer"] == "Essential hypertension"


# ---------------------------------------------------------------------------
# answer_patient_question_and_log() -- audit logging without the question text
# ---------------------------------------------------------------------------


def test_logs_an_audit_row_without_the_question_text(db):
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    client = _mock_client_with_turns(
        [
            SimpleNamespace(content=[_tool_use("get_conditions", {})]),
            SimpleNamespace(
                content=[
                    _tool_use(
                        "answer_question",
                        {"found": True, "answer": "Fibromyalgia", "citations": ["clinical_event:1"]},
                    )
                ]
            ),
        ]
    )

    answer_patient_question_and_log(
        client, db, "patient-A", "What is this patient's secret diagnosis history?", model="claude-sonnet-5"
    )

    rows = db.query(AuditLogEntry).filter_by(pipeline_stage="patient_qa", patient_id="patient-A").all()
    assert len(rows) == 1
    assert rows[0].action == "answer_patient_question"
    assert rows[0].pipeline_version == "claude-sonnet-5"
    assert rows[0].source_file is None
    # The actual guarantee: the question text itself never ends up in the audit row.
    for value in (rows[0].action, rows[0].pipeline_version, rows[0].patient_id):
        assert value is None or "secret diagnosis history" not in str(value)


def test_logs_a_distinct_audit_action_when_an_answer_is_rejected_as_ungrounded(db):
    _seed_patient(db, "patient-A", "Fibromyalgia", "Metformin")
    client = _mock_client_with_turns(
        [
            SimpleNamespace(content=[_tool_use("get_conditions", {})]),
            SimpleNamespace(
                content=[
                    _tool_use("answer_question", {"found": True, "answer": "Fabricated", "citations": ["nope:1"]})
                ]
            ),
        ]
    )

    result = answer_patient_question_and_log(client, db, "patient-A", "What conditions does this patient have?")

    assert result["found"] is False
    assert result["answer"] == CANNOT_FIND_MESSAGE
    rows = db.query(AuditLogEntry).filter_by(pipeline_stage="patient_qa", patient_id="patient-A").all()
    assert len(rows) == 1
    assert rows[0].action == "answer_patient_question_rejected_ungrounded_answer"


# ---------------------------------------------------------------------------
# PatientToolkit -- data-quality flags only surface domains that are actually flagged
# ---------------------------------------------------------------------------


def test_get_conditions_and_medications_exclude_note_derived_heuristic_noise(db):
    """Regression test for a real bug found by scripts/run_patient_qa_question_sweep.py's first
    live run: note-derived diagnosis/medication matches (nlp_extraction.py's "first
    significant word" heuristic) can produce generic non-clinical words instead of actual
    diagnoses/medications -- harmless diluted into an embedding mean-pool, actively misleading
    as citable Q&A evidence. get_conditions()/get_medications() must only ever return
    source="structured" events, matching src/emr_pipeline/summary.py's identical filter for
    the plain-language summary card; symptoms are exempt (always note-derived, always from the
    clean, curated SYMPTOM_LEXICON -- see that module's own docstring)."""
    twin = assemble_and_store_twin(
        db,
        patient_id="patient-A",
        emr_embedding=np.array([1.0]),
        emr_pipeline_version="emr-v0.1.0",
        emr_summary={"diagnoses": [], "medications": [], "symptoms": []},
        genomic_embedding=np.array([1.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=_EMPTY_GENOMIC_SUMMARY,
        wearable_embedding=np.array([1.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=_EMPTY_WEARABLE_SUMMARY,
    )
    persist_clinical_events(
        db,
        patient_id="patient-A",
        twin_version=twin.version,
        pipeline_version="emr-v0.1.0",
        timeline=[
            ClinicalEvent(
                patient_id="patient-A", pipeline_version="emr-v0.1.0", event_type="diagnosis",
                text="Fibromyalgia (disorder)", source="structured", date="2018-01-01", resource_id="cond-1",
            ),
            ClinicalEvent(
                patient_id="patient-A", pipeline_version="emr-v0.1.0", event_type="diagnosis",
                text="history", source="note", date="2018-01-01",  # the real noise pattern found
            ),
            ClinicalEvent(
                patient_id="patient-A", pipeline_version="emr-v0.1.0", event_type="medication",
                text="Metformin 500 MG Oral Tablet", source="structured", date="2019-01-01", resource_id="med-1",
            ),
            ClinicalEvent(
                patient_id="patient-A", pipeline_version="emr-v0.1.0", event_type="medication",
                text="metformin", source="note", date="2019-01-01",
            ),
            ClinicalEvent(
                patient_id="patient-A", pipeline_version="emr-v0.1.0", event_type="symptom",
                text="back pain", source="note", date="2019-01-01",
            ),
        ],
        notes=[],
    )

    toolkit = PatientToolkit(db, "patient-A", twin.version)
    conditions = toolkit.get_conditions()
    medications = toolkit.get_medications()
    symptoms = toolkit.get_symptoms()

    assert [c["text"] for c in conditions] == ["Fibromyalgia (disorder)"]
    assert [m["text"] for m in medications] == ["Metformin 500 MG Oral Tablet"]
    assert [s["text"] for s in symptoms] == ["back pain"]  # note-derived symptoms ARE kept


def test_get_data_quality_flags_only_includes_flagged_domains(db):
    twin = assemble_and_store_twin(
        db,
        patient_id="patient-A",
        emr_embedding=np.array([1.0]),
        emr_pipeline_version="emr-v0.1.0",
        emr_summary={"diagnoses": [], "medications": [], "symptoms": []},
        emr_missing_data={"missing": ["no diagnosis events extracted"], "flagged": True, "imputed": False},
        genomic_embedding=np.array([1.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=_EMPTY_GENOMIC_SUMMARY,
        genomic_missing_data={"missing": [], "flagged": False, "imputed": False},
        wearable_embedding=np.array([1.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=_EMPTY_WEARABLE_SUMMARY,
    )

    toolkit = PatientToolkit(db, "patient-A", twin.version)
    flags = toolkit.get_data_quality_flags()

    assert len(flags) == 1
    assert flags[0]["domain"] == "emr"
    assert flags[0]["missing_data"]["flagged"] is True


# ---------------------------------------------------------------------------
# rate_limit.py -- the one guard against unbounded real Claude API calls while there's no auth
# ---------------------------------------------------------------------------


def test_get_demographics_returns_sex_and_age_never_a_birth_date(db):
    twin = assemble_and_store_twin(
        db,
        patient_id="patient-A",
        demographics={"sex": "F", "current_age_years": 42},
        emr_embedding=np.array([1.0]),
        emr_pipeline_version="emr-v0.1.0",
        emr_summary={"diagnoses": [], "medications": [], "symptoms": []},
        genomic_embedding=np.array([1.0]),
        genomic_pipeline_version="genomics-v0.1.0",
        genomic_summary=_EMPTY_GENOMIC_SUMMARY,
        wearable_embedding=np.array([1.0]),
        wearable_pipeline_version="wearable-v0.1.0",
        wearable_summary=_EMPTY_WEARABLE_SUMMARY,
    )

    records = PatientToolkit(db, "patient-A", twin.version).get_demographics()

    assert len(records) == 1
    assert records[0]["sex"] == "F"
    assert records[0]["current_age_years"] == 42
    assert "birth_date" not in records[0] and "date_of_birth" not in records[0]


def test_get_demographics_returns_empty_list_when_no_twin_exists(db):
    assert PatientToolkit(db, "no-such-patient").get_demographics() == []


def test_rate_limiter_allows_up_to_the_limit_then_blocks():
    limiter = RateLimiter(limit_per_minute=3)
    assert limiter.allow() is True
    assert limiter.allow() is True
    assert limiter.allow() is True
    assert limiter.allow() is False


def test_rate_limiter_reset_clears_the_window():
    limiter = RateLimiter(limit_per_minute=1)
    assert limiter.allow() is True
    assert limiter.allow() is False
    limiter.reset()
    assert limiter.allow() is True
