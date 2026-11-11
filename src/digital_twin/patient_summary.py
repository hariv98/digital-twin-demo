"""Builds the plain-language, clinician-facing patient summary and timeline (Phase 16C) from a
patient's stored digital twin and persisted EMR evidence -- read-only shaping, no reasoning or
LLM involvement (that's src/patient_qa/, a different, separate capability). Every date is shown
via src.governance.time_display.format_event_date(), never a raw calendar date by default.

This is the data behind the redesigned UI's "Summary" and "Timeline" tabs: a short, plain-
English card (current conditions with when each started, current medications, symptoms, a
one-line wearable/genetics summary) rather than the technical pipeline_version/embedding detail
the original demo UI showed.
"""

from sqlalchemy.orm import Session

from src.digital_twin.clinical_evidence import get_clean_clinical_events, get_clinical_events, get_clinical_notes
from src.digital_twin.models import ClinicalEventRecord, ClinicalNoteRecord
from src.digital_twin.retrieval import DOMAINS, get_twin, get_twin_domain
from src.governance.time_display import format_event_date

GENETICS_NO_SIGNAL_TEXT = "No notable findings in the genetic data available."
GENETICS_SMALL_SAMPLE_NOTE = "This demo uses a small sample genetic file, not a full clinical genetic panel."
WEARABLE_NO_DATA_TEXT = "No wearable data available for this patient."
WEARABLE_CAVEAT = "This is a stress/activity estimate from wearable sensor data, not a measure of pain."
ADVISORY_NOTICE = "Retrospective, advisory-only research tool -- not for real-time clinical decision-making."


def _earliest_per_text(events: list[ClinicalEventRecord]) -> list[ClinicalEventRecord]:
    """One entry per distinct event text, keeping whichever occurrence has the earliest
    `event_date` -- "when did this start" means the first time it was ever recorded, not every
    later encounter that mentions it again. An event with no date at all is kept only if no
    dated occurrence of that same text exists."""
    earliest: dict[str, ClinicalEventRecord] = {}
    for event in events:
        key = event.text.lower()
        current = earliest.get(key)
        if current is None:
            earliest[key] = event
        elif event.event_date and (current.event_date is None or event.event_date < current.event_date):
            earliest[key] = event
    return sorted(earliest.values(), key=lambda e: e.text.lower())


def _condition_or_medication_entry(event: ClinicalEventRecord) -> dict:
    return {
        "text": event.text,
        "date": event.event_date,
        "date_display": format_event_date(event.event_date, event.age_at_event_years),
        "evidence_id": f"clinical_event:{event.id}",
    }


def summarize_conditions(db: Session, patient_id: str, version: int | None = None) -> list[dict]:
    """Distinct conditions, each labeled with when it was first recorded -- "current
    conditions with when each started," per the Summary card's own requirement. Note-derived
    heuristic noise is excluded (see get_clean_clinical_events())."""
    events = get_clean_clinical_events(db, patient_id, version)
    diagnoses = [e for e in events if e.event_type == "diagnosis"]
    return [_condition_or_medication_entry(e) for e in _earliest_per_text(diagnoses)]


def summarize_medications(db: Session, patient_id: str, version: int | None = None) -> list[dict]:
    """Distinct medications, each labeled with when it was first prescribed."""
    events = get_clean_clinical_events(db, patient_id, version)
    medications = [e for e in events if e.event_type == "medication"]
    return [_condition_or_medication_entry(e) for e in _earliest_per_text(medications)]


def summarize_symptoms(db: Session, patient_id: str, version: int | None = None) -> list[str]:
    events = get_clinical_events(db, patient_id, version)
    return sorted({e.text for e in events if e.event_type == "symptom"})


def summarize_wearable(db: Session, patient_id: str, version: int | None = None) -> str:
    """One line, always ending in the "not a pain measure" caveat -- never a blank box: a
    missing domain or an empty interpretation both read the same to a viewer (nothing useful
    here), so both get the same explicit text instead of silently showing nothing."""
    domain = get_twin_domain(db, patient_id, "wearable", version)
    interpretation = (domain or {}).get("summary", {}).get("interpretation") if domain else None
    if not interpretation or interpretation == "n/a":
        return WEARABLE_NO_DATA_TEXT
    return interpretation[:1].upper() + interpretation[1:] + "."


def summarize_genetics(db: Session, patient_id: str, version: int | None = None) -> str:
    """One line. "No notable findings..." (the user's own required exact wording) whenever
    there's no elevated pathway signal -- never a blank box."""
    domain = get_twin_domain(db, patient_id, "genomic", version)
    pathway_scores = (domain or {}).get("summary", {}).get("pathway_scores") or {} if domain else {}
    elevated = sorted((name for name, score in pathway_scores.items() if score), key=lambda n: -abs(pathway_scores[n]))
    if not elevated:
        return GENETICS_NO_SIGNAL_TEXT
    return f"Some signal noted in: {', '.join(elevated[:3])}."


def summarize_data_gaps(db: Session, patient_id: str, version: int | None = None) -> str | None:
    """A short, single-sentence note naming which domains have a data-quality flag set -- None
    if nothing is flagged anywhere, so the UI can skip rendering this line entirely rather than
    show an empty "no gaps" note. Full detail (what's actually missing) lives in each domain's
    own missing_data field / the Timeline tab, not repeated here."""
    flagged = [
        domain_name
        for domain_name in DOMAINS
        if (result := get_twin_domain(db, patient_id, domain_name, version))
        and result["missing_data"]
        and result["missing_data"].get("flagged")
    ]
    if not flagged:
        return None
    return f"Some data may be incomplete for: {', '.join(flagged)}. See Timeline for detail."


def build_patient_summary(db: Session, patient_id: str, version: int | None = None) -> dict | None:
    """The full plain-language Summary card payload, or None if no twin has been assembled for
    this patient yet. `sex`/`current_age_years` come straight from `DigitalTwin.demographics`
    (src/emr_pipeline/demographics_summary.py) -- never a date of birth, which this project
    never persists anywhere (see that module's own docstring)."""
    twin = get_twin(db, patient_id, version)
    if twin is None:
        return None
    demographics = twin.demographics or {}

    return {
        "patient_id": patient_id,
        "version": twin.version,
        "sex": demographics.get("sex"),
        "current_age_years": demographics.get("current_age_years"),
        "conditions": summarize_conditions(db, patient_id, version),
        "medications": summarize_medications(db, patient_id, version),
        "symptoms": summarize_symptoms(db, patient_id, version),
        "wearable_summary": summarize_wearable(db, patient_id, version),
        "wearable_caveat": WEARABLE_CAVEAT,
        "genetics_summary": summarize_genetics(db, patient_id, version),
        "genetics_caveat": GENETICS_SMALL_SAMPLE_NOTE,
        "data_gaps_note": summarize_data_gaps(db, patient_id, version),
        "advisory_notice": ADVISORY_NOTICE,
    }


def _event_timeline_entry(event: ClinicalEventRecord) -> dict:
    return {
        "evidence_id": f"clinical_event:{event.id}",
        "domain": "emr",
        "record_type": event.event_type,
        "text": event.text,
        "date": event.event_date,
        "date_display": format_event_date(event.event_date, event.age_at_event_years),
        "age_at_event_years": event.age_at_event_years,
        "resource_id": event.resource_id,
    }


def _note_timeline_entry(note: ClinicalNoteRecord) -> dict:
    return {
        "evidence_id": f"clinical_note:{note.id}",
        "domain": "emr",
        "record_type": "note_excerpt",
        "text": note.excerpt,
        "date": note.note_date,
        "date_display": format_event_date(note.note_date, note.age_at_note_years),
        "age_at_event_years": note.age_at_note_years,
        "resource_id": note.resource_id,
    }


def build_patient_timeline(db: Session, patient_id: str, version: int | None = None) -> list[dict] | None:
    """Every clean clinical event plus every note, merged into one chronological list (undated
    entries last) -- the full historical record a clinician can scroll through, as opposed to
    the Summary card's deduped "current state" view. None if no twin has been assembled for
    this patient yet (distinct from an empty list, which means a twin exists but has no EMR
    evidence at all)."""
    if get_twin_domain(db, patient_id, "emr", version) is None:
        return None

    events = get_clean_clinical_events(db, patient_id, version)
    notes = get_clinical_notes(db, patient_id, version)
    entries = [_event_timeline_entry(e) for e in events] + [_note_timeline_entry(n) for n in notes]
    return sorted(entries, key=lambda e: (e["date"] is None, e["date"] or ""))
