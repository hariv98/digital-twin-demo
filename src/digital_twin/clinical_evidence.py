"""Persists and retrieves per-patient EMR evidence (`ClinicalEventRecord`/`ClinicalNoteRecord`,
models.py) -- the two tables that give the patient Q&A feature and the redesigned UI's Timeline
tab something real to cite, instead of only the aggregate `*_summary`/`*_embedding` a
`DigitalTwin` row carries. Append-only, same convention as `DigitalTwin` itself: re-running the
EMR pipeline for a patient writes a new batch of rows tied to the new `twin_version`, never
touches a previous version's.
"""

from sqlalchemy.orm import Session

from src.digital_twin.models import ClinicalEventRecord, ClinicalNoteRecord, DigitalTwin
from src.emr_pipeline.models import ClinicalEvent, ClinicalNote

# Mirrors src/emr_pipeline/summary.py's identical rule: note-derived diagnosis/medication
# matches use nlp_extraction.py's "first significant word" heuristic, which occasionally
# produces a generic non-clinical word ("history", "social") instead of an actual diagnosis or
# medication. Harmless diluted into an embedding mean-pool; actively misleading as citable
# evidence or clinician-facing display -- this is the real bug src/patient_qa/tools.py's
# get_conditions()/get_medications() hit first (see PROGRESS.md's Phase 16B notes), now fixed
# once, here, for every reader of persisted clinical events (Q&A, Summary, Timeline) rather
# than re-implemented per caller. Symptoms are exempt (always note-derived, always from the
# clean, curated SYMPTOM_LEXICON); labs are exempt (always structured, from Observation
# resources).
_STRUCTURED_ONLY_EVENT_TYPES = {"diagnosis", "medication"}


def persist_clinical_events(
    db: Session,
    patient_id: str,
    twin_version: int,
    pipeline_version: str,
    timeline: list[ClinicalEvent],
    notes: list[ClinicalNote],
) -> None:
    """Writes one row per timeline event and one per note, all tagged with `twin_version` --
    the `DigitalTwin.version` this batch of evidence belongs to. Never updates or deletes a
    previous version's rows."""
    for event in timeline:
        db.add(
            ClinicalEventRecord(
                patient_id=patient_id,
                twin_version=twin_version,
                pipeline_version=pipeline_version,
                event_type=event.event_type,
                text=event.text,
                source=event.source,
                event_date=event.date,
                age_at_event_years=event.age_at_event_years,
                code=event.code,
                code_system=event.code_system,
                resource_id=event.resource_id,
            )
        )
    for note in notes:
        db.add(
            ClinicalNoteRecord(
                patient_id=patient_id,
                twin_version=twin_version,
                pipeline_version=pipeline_version,
                note_date=note.date,
                age_at_note_years=note.age_at_note_years,
                resource_id=note.resource_id,
                excerpt=note.text,
            )
        )
    db.commit()


def get_latest_twin_version(db: Session, patient_id: str) -> int | None:
    row = (
        db.query(DigitalTwin.version)
        .filter(DigitalTwin.patient_id == patient_id)
        .order_by(DigitalTwin.version.desc())
        .first()
    )
    return row[0] if row else None


def get_clinical_events(db: Session, patient_id: str, version: int | None = None) -> list[ClinicalEventRecord]:
    """Every persisted event for `patient_id`'s given twin version (the latest one by default),
    sorted chronologically (undated events last) -- same ordering convention as
    src/emr_pipeline/timeline_builder.py's own `build_timeline()`. Empty list if no twin (or no
    EMR evidence for one) has ever been assembled for this patient."""
    if version is None:
        version = get_latest_twin_version(db, patient_id)
        if version is None:
            return []
    rows = (
        db.query(ClinicalEventRecord)
        .filter(ClinicalEventRecord.patient_id == patient_id, ClinicalEventRecord.twin_version == version)
        .all()
    )
    return sorted(rows, key=lambda r: (r.event_date is None, r.event_date or ""))


def get_clinical_notes(db: Session, patient_id: str, version: int | None = None) -> list[ClinicalNoteRecord]:
    """Same convention as get_clinical_events(), for notes."""
    if version is None:
        version = get_latest_twin_version(db, patient_id)
        if version is None:
            return []
    rows = (
        db.query(ClinicalNoteRecord)
        .filter(ClinicalNoteRecord.patient_id == patient_id, ClinicalNoteRecord.twin_version == version)
        .all()
    )
    return sorted(rows, key=lambda r: (r.note_date is None, r.note_date or ""))


def get_clean_clinical_events(db: Session, patient_id: str, version: int | None = None) -> list[ClinicalEventRecord]:
    """Same as get_clinical_events(), minus note-derived diagnosis/medication noise (see
    _STRUCTURED_ONLY_EVENT_TYPES above) -- the one filtered view every clinician/Q&A-facing
    reader of this patient's EMR evidence should use; get_clinical_events() itself stays
    unfiltered for callers that genuinely want the raw, complete persisted record."""
    events = get_clinical_events(db, patient_id, version)
    return [e for e in events if not (e.event_type in _STRUCTURED_ONLY_EVENT_TYPES and e.source != "structured")]


def get_clinical_event_by_id(db: Session, event_id: int) -> ClinicalEventRecord | None:
    return db.query(ClinicalEventRecord).filter(ClinicalEventRecord.id == event_id).first()


def get_clinical_note_by_id(db: Session, note_id: int) -> ClinicalNoteRecord | None:
    return db.query(ClinicalNoteRecord).filter(ClinicalNoteRecord.id == note_id).first()
