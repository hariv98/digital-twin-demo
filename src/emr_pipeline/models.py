from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ClinicalEvent:
    """A single dated fact about a patient, traceable to its source pipeline run."""

    patient_id: str
    pipeline_version: str
    event_type: str  # "diagnosis" | "medication" | "lab" | "symptom"
    text: str
    source: str  # "structured" | "note"
    date: Optional[str] = None
    code: Optional[str] = None
    code_system: Optional[str] = None
    # Contextual embedding from the note sentence a note-derived event was found in
    # (populated in the NLP extraction stage). None for structured (FHIR-coded) events --
    # the embedding-generation stage computes one on demand for those instead.
    context_embedding: Optional[list[float]] = None
    # The FHIR resource this event was read from (Condition.id/MedicationRequest.id/
    # Observation.id for a structured event; the source note's own resource_id for a
    # note-derived one) -- the citation target the patient Q&A evidence panel points at. None
    # isn't expected in practice but isn't enforced either, since a missing id shouldn't block
    # the rest of the pipeline from running.
    resource_id: Optional[str] = None
    # Whole years between this event's own date and the patient's birthDate, computed once at
    # de-identification time while birthDate was still available (see
    # src/emr_pipeline/demographics_summary.py) -- never derived from a persisted birthDate,
    # because nothing downstream of de-identification ever has one. None if `date` is missing
    # or doesn't parse.
    age_at_event_years: Optional[int] = None


@dataclass
class ClinicalNote:
    patient_id: str
    pipeline_version: str
    date: Optional[str]
    text: str
    # Same provenance/age fields as ClinicalEvent above, same rationale.
    resource_id: Optional[str] = None
    age_at_note_years: Optional[int] = None


@dataclass
class PatientRecord:
    """Output of the FHIR loader: one patient's structured events and free-text notes,
    still containing raw demographic PHI until it passes through de-identification.
    """

    patient_id: str
    pipeline_version: str
    demographics: dict
    structured_events: list[ClinicalEvent]
    notes: list[ClinicalNote]
    source_file: str
