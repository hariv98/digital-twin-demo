"""Tests for app/main.py (the Streamlit demo UI), run headlessly via Streamlit's own
`AppTest` framework (executes the real script in-process; no browser needed).

`app/main.py` talks to the API exclusively over HTTP via the `requests` library -- never
imports src/ or queries the database directly (see its own module docstring) -- so these tests
monkeypatch `requests.get` to return deterministic, hand-built API response payloads rather than
running a live API server + real pipelines just to check UI rendering behavior. The per-endpoint
data-isolation guarantees themselves (one domain never contains another's data, one patient's
audit log never contains another's rows, etc.) are already covered against the real API in
tests/test_api.py; what these tests check is specifically what the *page* does with that data
once a patient is selected.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

_APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "main.py")

PATIENT_A = "patient-A"
PATIENT_B = "patient-B"

# Deliberately distinct, individually-recognizable values per patient -- so a test can assert
# "patient-A's own marker is shown" and "patient-B's marker is never shown" positively, not just
# "something is shown".
A_DIAGNOSIS_MARKER = "AAA-ONLY-DIAGNOSIS-MARKER"
B_DIAGNOSIS_MARKER = "BBB-ONLY-DIAGNOSIS-MARKER"

_EMPTY_WEARABLE_SUMMARY = {
    "mean_activation_score": None,
    "max_activation_score": None,
    "num_windows": 0,
    "interpretation": "n/a",
}
_EMPTY_GENOMIC_SUMMARY = {"pathway_scores": {}, "ancestry_pcs": []}


def _full_twin_response(patient_id: str, diagnosis_marker: str) -> dict:
    emr = {
        "pipeline_version": "emr-v0.1.0",
        "embedding": [0.1, 0.2],
        "summary": {"diagnoses": [diagnosis_marker], "medications": [], "symptoms": []},
        "source_id": f"{patient_id}-emr-source",
    }
    genomic = {
        "pipeline_version": "genomics-v0.1.0",
        "embedding": [0.3],
        "summary": _EMPTY_GENOMIC_SUMMARY,
        "source_id": f"{patient_id}-genomic-source",
    }
    wearable = {
        "pipeline_version": "wearable-v0.1.0",
        "embedding": [0.4, 0.5],
        "summary": _EMPTY_WEARABLE_SUMMARY,
        "source_id": f"{patient_id}-wearable-source",
    }
    return {
        "patient_id": patient_id,
        "version": 1,
        "created_at": "2026-01-01T00:00:00",
        "created_at_relative": "10 months ago",
        "emr": emr,
        "genomic": genomic,
        "wearable": wearable,
    }


IDENTITY_MAPPING_DISCLAIMER_MARKER = "DISCLAIMER-MARKER-not-the-same-real-person"


def _identity_mapping_response(patient_id: str) -> dict:
    return {
        "patient_id": patient_id,
        "emr_patient_id": f"{patient_id}-emr-source",
        "wearable_subject_id": f"{patient_id}-wearable-source",
        "genomic_sample_id": f"{patient_id}-genomic-source",
        "mapping_method": "demo-convention",
        "mapped_by": "test-fixture",
        "mapped_at": "2026-01-01T00:00:00+00:00",
        "mapped_at_relative": "10 months ago",
        "disclaimer": IDENTITY_MAPPING_DISCLAIMER_MARKER,
    }


def _summary_response(patient_id: str, diagnosis_marker: str) -> dict:
    return {
        "patient_id": patient_id,
        "version": 1,
        "sex": "F",
        "current_age_years": 42,
        "conditions": [
            {
                "text": diagnosis_marker,
                "date": "2020-01-01",
                "date_display": "age 36 (about 6 years ago)",
                "evidence_id": f"{patient_id}:condition:1",
            }
        ],
        "medications": [],
        "symptoms": [],
        "wearable_summary": "No notable wearable activity/stress signal.",
        "wearable_caveat": "This is an activity/stress estimate, not a measure of pain.",
        "genetics_summary": "No notable findings in the genetic data available.",
        "genetics_caveat": "This demo uses a small sample genetic file.",
        "data_gaps_note": None,
        "advisory_notice": (
            "Retrospective, advisory-only research tool -- not for real-time clinical decision-making."
        ),
    }


def _timeline_response(patient_id: str) -> dict:
    return {"patient_id": patient_id, "entries": []}


def _trace_response(patient_id: str, domain: str) -> dict:
    return {
        "patient_id": patient_id,
        "version": 1,
        "domain": domain,
        "pipeline_version": f"{domain}-v0.1.0",
        "embedding_id": f"{patient_id}:v1:{domain}",
        "summary": {},
        "source_id": f"{patient_id}-{domain}-source",
        "audit_log": [],
    }


# A single cluster-level hypothesis legitimately citing both patients' EMR domains -- the real
# system does exactly this (a hypothesis describes a subgroup, not one person; see
# architecture doc Section 4.2 and the real Phase 9 hypotheses in data/processed/twin.db, which
# cite 3 patients each).
HYPOTHESIS_ID = 1
HYPOTHESIS_SUMMARY = {
    "id": HYPOTHESIS_ID,
    "created_at": "2026-01-01T00:00:00",
    "created_at_relative": "10 months ago",
    "model": "claude-sonnet-5",
    "subgroup_trait": "Shared test subgroup",
    "supporting_evidence": ["some shared evidence"],
    "confidence": 0.5,
    "source_embedding_ids": [f"{PATIENT_A}:v1:emr", f"{PATIENT_B}:v1:emr"],
}

HYPOTHESIS_SOURCES_RESPONSE = {
    "hypothesis_id": HYPOTHESIS_ID,
    "subgroup_trait": "Shared test subgroup",
    "confidence": 0.5,
    "created_at": "2026-01-01T00:00:00",
    "created_at_relative": "10 months ago",
    "sources": [
        {
            "embedding_id": f"{PATIENT_A}:v1:emr",
            "patient_id": PATIENT_A,
            "version": 1,
            "domain": "emr",
            "pipeline_version": "emr-v0.1.0",
            "summary": {"diagnoses": [A_DIAGNOSIS_MARKER], "medications": [], "symptoms": []},
        },
        {
            "embedding_id": f"{PATIENT_B}:v1:emr",
            "patient_id": PATIENT_B,
            "version": 1,
            "domain": "emr",
            "pipeline_version": "emr-v0.1.0",
            "summary": {"diagnoses": [B_DIAGNOSIS_MARKER], "medications": [], "symptoms": []},
        },
    ],
    "unresolved": [],
}


def _fake_response(status_code: int, payload) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = payload
    response.raise_for_status.side_effect = None
    return response


def _route(path: str, selected_patient_id: str) -> MagicMock:
    """Maps a GET path (as app/main.py constructs it: f"{API_BASE_URL}{path}") to a fake
    response -- a hand-built stand-in for the real FastAPI app, mirroring exactly the shapes
    api/schemas.py defines. Both patients' data is served identically regardless of which
    patient is "selected" server-side -- any isolation the page shows is enforced by app/main.py
    itself, which is exactly what these tests are checking."""
    if path == "/patients":
        return _fake_response(200, {"patient_ids": [PATIENT_A, PATIENT_B]})

    for patient_id, marker in ((PATIENT_A, A_DIAGNOSIS_MARKER), (PATIENT_B, B_DIAGNOSIS_MARKER)):
        if path == f"/patient/{patient_id}/full-twin":
            return _fake_response(200, _full_twin_response(patient_id, marker))
        if path == f"/patient/{patient_id}/hypotheses":
            return _fake_response(200, {"patient_id": patient_id, "hypotheses": [HYPOTHESIS_SUMMARY]})
        if path == f"/patient/{patient_id}/audit-log":
            return _fake_response(200, {"patient_id": patient_id, "audit_log": []})
        if path == f"/patient/{patient_id}/identity-mapping":
            return _fake_response(200, _identity_mapping_response(patient_id))
        if path == f"/patient/{patient_id}/summary":
            return _fake_response(200, _summary_response(patient_id, marker))
        if path == f"/patient/{patient_id}/timeline":
            return _fake_response(200, _timeline_response(patient_id))
        for domain in ("emr", "genomic", "wearable"):
            if path == f"/patient/{patient_id}/trace/{domain}":
                return _fake_response(200, _trace_response(patient_id, domain))

    if path == f"/hypothesis/{HYPOTHESIS_ID}/sources":
        return _fake_response(200, HYPOTHESIS_SOURCES_RESPONSE)

    if path == "/demo/simulated-gaps":
        # Not this test's concern (see test_app_ui.py's own gap-demo tests) -- a 404 here just
        # means "demo hasn't been run yet", a normal, already-handled case for this tab.
        return _fake_response(404, {"detail": "not run yet"})

    raise AssertionError(f"Unexpected path requested by the UI: {path!r}")


@pytest.fixture
def run_app_as(monkeypatch):
    """Runs app/main.py headlessly against the fake two-patient/one-shared-hypothesis API above,
    with `patient_id` pre-selected via Streamlit's own session state (avoiding a second .run()
    round-trip just to click the selectbox)."""

    def _run(selected_patient_id: str) -> AppTest:
        def fake_get(url, *args, **kwargs):
            assert url.startswith("http://localhost:8000")
            path = url[len("http://localhost:8000"):]
            return _route(path, selected_patient_id)

        monkeypatch.setattr("requests.get", fake_get)
        at = AppTest.from_file(_APP_PATH)
        at.run(timeout=30)
        assert not at.exception, at.exception

        patient_selectbox = next(sb for sb in at.selectbox if sb.label == "Select a patient")
        patient_selectbox.set_value(selected_patient_id).run(timeout=30)
        assert not at.exception, at.exception
        return at

    return _run


def _all_rendered_text(at: AppTest) -> str:
    return "\n".join(
        el.value
        for tab in at.tabs
        for kind in ("markdown", "caption", "info", "warning", "subheader")
        for el in getattr(tab, kind)
    )


def test_selecting_a_patient_never_renders_another_patients_clinical_data(run_app_as):
    """The actual regression this test guards: viewing patient-A's "AI insights" tab must show
    patient-A's own cited diagnosis, but never patient-B's -- even though the hypothesis itself
    legitimately cites both patients' embeddings (a cluster-level hypothesis describes a
    subgroup, not one person) and the API's own /hypothesis/{id}/sources response (by design,
    for traceability) includes both patients' full summaries."""
    at = run_app_as(PATIENT_A)
    text = _all_rendered_text(at)

    assert A_DIAGNOSIS_MARKER in text
    assert B_DIAGNOSIS_MARKER not in text

    # The citation to the other cohort member must still be present -- this is a traceability
    # guarantee, not something to hide -- just without that patient's actual clinical content.
    assert PATIENT_B in text
    assert "another cohort member" in text


def test_selecting_the_other_patient_shows_their_data_not_the_firsts(run_app_as):
    at = run_app_as(PATIENT_B)
    text = _all_rendered_text(at)

    assert B_DIAGNOSIS_MARKER in text
    assert A_DIAGNOSIS_MARKER not in text
    assert PATIENT_A in text  # still cited, still not shown in clinical detail


def test_summary_tab_about_this_data_section_includes_the_identity_mapping_disclaimer(run_app_as):
    """The full identity-mapping disclaimer moved off the old large warning banner and into the
    Summary tab's collapsed "About this data" section (it's still present in the rendered
    element tree even while the expander is collapsed -- Streamlit renders both states
    server-side, only the visibility is client-side). It still also appears, unabridged, in
    Advanced > Technical Detail for developers."""
    at = run_app_as(PATIENT_A)
    text = _all_rendered_text(at)

    assert "demo-convention" in text
    assert IDENTITY_MAPPING_DISCLAIMER_MARKER in text


def test_summary_tab_shows_plain_language_conditions_sex_and_age_never_a_birth_date(run_app_as):
    at = run_app_as(PATIENT_A)
    text = _all_rendered_text(at)

    assert A_DIAGNOSIS_MARKER in text
    assert "about 6 years ago" in text
    assert "No notable findings in the genetic data available" in text
    assert "not a measure of pain" in text
    assert "birthDate" not in text and "birth_date" not in text


def test_ask_tab_shows_example_question_buttons(run_app_as):
    at = run_app_as(PATIENT_A)
    button_labels = {b.label for tab in at.tabs for b in tab.button}
    assert "What conditions does this patient have?" in button_labels


# ---------------------------------------------------------------------------
# Simulated Gaps Demo tab
# ---------------------------------------------------------------------------


SIMULATED_GAP_DEMO_PAYLOAD = {
    "label": "SIMULATED GAPS - demo only",
    "generated_at": "2026-01-01T00:00:00+00:00",
    "domains": {
        "emr": {
            "missing_data": {"missing": ["no diagnosis events extracted"], "flagged": True, "imputed": False},
            "injected_gap": "Condition entries removed from a copy",
        },
    },
}


def test_simulated_gap_demo_tab_shows_the_clear_demo_only_label(monkeypatch):
    def fake_get(url, *args, **kwargs):
        path = url[len("http://localhost:8000"):]
        if path == "/demo/simulated-gaps":
            return _fake_response(200, SIMULATED_GAP_DEMO_PAYLOAD)
        return _route(path, PATIENT_A)

    monkeypatch.setattr("requests.get", fake_get)
    at = AppTest.from_file(_APP_PATH)
    at.run(timeout=30)
    assert not at.exception, at.exception

    text = _all_rendered_text(at)
    errors = [e.value for tab in at.tabs for e in tab.error]
    assert any("SIMULATED GAPS - demo only" in e for e in errors)
    assert "Condition entries removed from a copy" in text
    assert "no diagnosis events extracted" in text


def test_simulated_gap_demo_tab_shows_a_helpful_message_when_not_yet_run(run_app_as):
    # The shared fake router (_route) already returns a 404 for /demo/simulated-gaps.
    at = run_app_as(PATIENT_A)
    text = _all_rendered_text(at)
    assert "hasn't been run yet" in text
