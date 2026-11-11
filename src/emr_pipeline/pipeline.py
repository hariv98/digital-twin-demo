from pathlib import Path

from sqlalchemy.orm import Session

from src.emr_pipeline.deidentify import deidentify_patient_record
from src.emr_pipeline.demographics_summary import age_in_years, extract_sex
from src.emr_pipeline.embedding import generate_clinical_state_vector
from src.emr_pipeline.fhir_loader import discover_patient_bundles, load_patient_bundle
from src.emr_pipeline.missing_data import detect_missing_emr_data
from src.emr_pipeline.models import ClinicalEvent, ClinicalNote
from src.emr_pipeline.nlp_extraction import extract_events_from_notes
from src.emr_pipeline.summary import summarize_clinical_events
from src.emr_pipeline.timeline_builder import build_timeline
from src.governance.audit import log_audit_event

PIPELINE_VERSION = "emr-v0.1.0"


def _annotate_ages_and_compute_current_age(
    timeline: list[ClinicalEvent], notes: list[ClinicalNote], birth_date: str | None
) -> int | None:
    """Sets `age_at_event_years`/`age_at_note_years` on every event/note in place, and returns
    the patient's current_age_years -- anchored to the most recent dated event/note in this
    record (not "today"; there's no meaningful "today" for this historical synthetic data,
    only whenever its own last recorded fact happened to occur). `birth_date` is the raw,
    pre-scrub birthDate string -- the only place in this pipeline it's ever read -- gone out of
    scope the moment this function returns; every derived age is a plain int from here on."""
    all_dates = [e.date for e in timeline if e.date] + [n.date for n in notes if n.date]
    most_recent_date = max(all_dates) if all_dates else None

    for event in timeline:
        event.age_at_event_years = age_in_years(birth_date, event.date)
    for note in notes:
        note.age_at_note_years = age_in_years(birth_date, note.date)

    return age_in_years(birth_date, most_recent_date)


def run_emr_pipeline_for_patient(
    bundle_path: Path, pipeline_version: str = PIPELINE_VERSION, notes_dir=None, db: Session | None = None
) -> dict:
    raw_record = load_patient_bundle(bundle_path, pipeline_version, notes_dir=notes_dir)
    patient_id = raw_record.patient_id
    # Read once, used only for the age math below, and never stored on any object this
    # function returns -- scrub_demographics() (inside deidentify_patient_record() next)
    # drops birthDate from every object derived from raw_record from this point on.
    birth_date = raw_record.demographics.get("birthDate")

    deid_record = deidentify_patient_record(raw_record, patient_id, pipeline_version)
    note_events = extract_events_from_notes(deid_record, patient_id, pipeline_version)
    timeline = build_timeline(deid_record, note_events, patient_id, pipeline_version)
    clinical_state_vector = generate_clinical_state_vector(timeline, patient_id, pipeline_version)
    clinical_summary = summarize_clinical_events(timeline)
    missing_data = detect_missing_emr_data(timeline, deid_record.notes)

    current_age_years = _annotate_ages_and_compute_current_age(timeline, deid_record.notes, birth_date)
    demographics_summary = {"sex": extract_sex(deid_record.demographics), "current_age_years": current_age_years}

    log_audit_event(
        pipeline_stage="emr_pipeline",
        action="run_emr_pipeline_for_patient",
        patient_id=patient_id,
        source_file=raw_record.source_file,
        pipeline_version=pipeline_version,
        db=db,
    )

    return {
        "patient_id": patient_id,
        "pipeline_version": pipeline_version,
        "demographics": deid_record.demographics,
        "demographics_summary": demographics_summary,
        "notes": deid_record.notes,
        "timeline": timeline,
        "clinical_state_vector": clinical_state_vector,
        "clinical_summary": clinical_summary,
        "missing_data": missing_data,
        "source_file": raw_record.source_file,
    }


def run_emr_pipeline(
    raw_dir: str = "data/raw/emr",
    pipeline_version: str = PIPELINE_VERSION,
    notes_dir: str = "data/raw/emr_notes",
    db: Session | None = None,
) -> list[dict]:
    return [
        run_emr_pipeline_for_patient(path, pipeline_version, notes_dir=notes_dir, db=db)
        for path in discover_patient_bundles(raw_dir)
    ]
