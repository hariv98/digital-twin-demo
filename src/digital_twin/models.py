"""Layer 2 -- Digital Twin Abstraction Layer (architecture doc Section 4).

The digital twin is the concatenation of the three independent Layer 1 embeddings for a
single patient -- Clinical State Vector (EMR), Genomic Pathway Profile, and Wearable-Derived
Physiological State Profile -- with no reasoning, prediction, or transformation applied. Per
the doc's Layer 2 design-choice table:
  - Update frequency: batch/retrospective, not real-time streaming
  - Traceability: every twin component remains traceable to its source domain and pipeline
    version
  - Scope boundary: no closed-loop control; advisory/analytic outputs only
  - Storage format: structured embedding record per patient (versioned), not raw data
"""

from datetime import datetime, timezone

from sqlalchemy import JSON, Column, DateTime, Integer, String, UniqueConstraint

from src.db.base import Base


class DigitalTwin(Base):
    """One row per patient per version. Never updated or deleted in place -- a new patient
    state is always a new row with an incremented `version`, so every prior twin snapshot
    for a patient remains queryable exactly as it was assembled."""

    __tablename__ = "digital_twins"
    __table_args__ = (UniqueConstraint("patient_id", "version", name="uq_digital_twin_patient_version"),)

    id = Column(Integer, primary_key=True)
    patient_id = Column(String, nullable=False, index=True)
    version = Column(Integer, nullable=False)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    # {"sex": str | None, "current_age_years": int | None} -- src/emr_pipeline/
    # demographics_summary.py's output, computed once at EMR de-identification time while the
    # patient's real birthDate was still available (see that module's own docstring for why).
    # Deliberately NOT a date of birth and never derived from one at read time -- only the
    # already-computed age in years is ever persisted anywhere. Nullable: a twin assembled
    # before this column existed, or assembled without an EMR domain, has none.
    demographics = Column(JSON, nullable=True)

    # Each domain's embedding is stored alongside the pipeline_version that produced it, per
    # the doc's traceability requirement -- the column names make the source domain explicit,
    # a plain "embedding" column would lose that labeling.
    emr_pipeline_version = Column(String, nullable=False)
    emr_embedding = Column(JSON, nullable=False)  # list[float] -- Stage 5 clinical state vector
    # Labeled clinical summary alongside the opaque embedding (src/emr_pipeline/summary.py's
    # summarize_clinical_events() output: {"diagnoses", "medications", "symptoms"}, each a
    # list[str]) -- already-extracted, already-structured Stage 3/4 output, not raw note text.
    # Nullable so a twin assembled before this column existed still loads; every twin assembled
    # since always has one (assembly.py requires it).
    emr_summary = Column(JSON, nullable=True)
    # The literal source-dataset ID this domain's data actually came from -- the raw Synthea
    # FHIR Patient.id UUID used by orchestrate.py's `emr_patient_id` parameter. NOT a claim that
    # this is "the same person" as this twin's own patient_id (see orchestrate.py's module
    # docstring on why the EMR/wearable/genomics source datasets have disjoint ID spaces) --
    # purely a provenance pointer, so a trace query can find the exact EMR pipeline run that
    # produced this domain's embedding/summary, which otherwise logged its audit entry under
    # this raw ID, not under the twin's own patient_id. Nullable: a twin assembled directly via
    # assemble_and_store_twin() (most tests; any caller that isn't orchestrate.py) has no real
    # source ID to record, and a twin assembled before this column existed has none either.
    emr_source_id = Column(String, nullable=True)
    # src/emr_pipeline/missing_data.py's detect_missing_emr_data() output:
    # {"missing": [...], "flagged": bool, "imputed": False}. Deliberately a column separate from
    # emr_summary, never read by src/fusion_layer/formatting.py (which only ever reads
    # *_summary) -- a missing-data flag is an operational/governance signal about this twin's
    # own data completeness, not clinical evidence to feed the fusion layer's prompt. Nullable:
    # a twin assembled before this column existed, or assembled without one, has none.
    emr_missing_data = Column(JSON, nullable=True)

    genomic_pipeline_version = Column(String, nullable=False)
    genomic_embedding = Column(JSON, nullable=False)  # list[float] -- genomic pathway profile
    # src/genomics_pipeline/summary.py's summarize_pathway_profile() output:
    # {"pathway_scores": {name: score}, "ancestry_pcs": list[float]}.
    genomic_summary = Column(JSON, nullable=True)
    # The VCF sample column (orchestrate.py's `genomic_sample_id`) this domain's data came
    # from -- see emr_source_id's comment above, same rationale, same nullability.
    genomic_source_id = Column(String, nullable=True)
    # src/genomics_pipeline/missing_data.py's detect_missing_genomics_data() output -- see
    # emr_missing_data's comment above, same shape, same rationale, same nullability.
    genomic_missing_data = Column(JSON, nullable=True)

    wearable_pipeline_version = Column(String, nullable=False)
    wearable_embedding = Column(JSON, nullable=False)  # list[float] -- wearable physiological profile
    # src/wearable_pipeline/summary.py's summarize_wearable_profile() output:
    # {"mean_activation_score", "max_activation_score", "num_windows", "interpretation"}.
    wearable_summary = Column(JSON, nullable=True)
    # The wearable subject folder name (orchestrate.py's `wearable_subject_id`, e.g. "S1") this
    # domain's data came from -- see emr_source_id's comment above, same rationale, same
    # nullability.
    wearable_source_id = Column(String, nullable=True)
    # src/wearable_pipeline/missing_data.py's detect_missing_wearable_data() output -- see
    # emr_missing_data's comment above, same shape, same rationale, same nullability.
    wearable_missing_data = Column(JSON, nullable=True)


class ClinicalEventRecord(Base):
    """One persisted row per EMR timeline event (src/emr_pipeline/models.py's `ClinicalEvent`,
    Stage 3/4 output) -- the per-patient evidence the patient Q&A feature (src/patient_qa/)
    cites, and what the redesigned UI's Timeline tab reads directly, instead of only ever
    existing transiently inside one `run_emr_pipeline_for_patient()` call and then being
    thrown away once the embedding/summary/missing_data it fed were computed.

    Tied to a specific twin version (`twin_version`, matching `DigitalTwin.version` for the
    same `patient_id` -- not a strict FK, since this table and `digital_twins` are populated by
    two separate inserts within the same orchestration call, same loose-coupling convention
    already used for `audit_log.patient_id`/`identity_mappings`). Append-only: re-running the
    EMR pipeline for a patient writes a new batch of rows under the new version, never touches
    the previous version's rows.

    `event_date` is the real (synthetic) FHIR date, kept internally in full -- `DISPLAY_DATES`
    (src/governance/time_display.py) controls whether a person-facing view ever shows it as a
    real calendar date versus "age N (about M years ago)"; `age_at_event_years` is the only age
    representation this table (or anything upstream of it) ever derives from a real birthDate,
    which itself is never stored anywhere (see src/emr_pipeline/demographics_summary.py)."""

    __tablename__ = "clinical_events"

    id = Column(Integer, primary_key=True)
    patient_id = Column(String, nullable=False, index=True)
    twin_version = Column(Integer, nullable=False)
    pipeline_version = Column(String, nullable=False)
    event_type = Column(String, nullable=False)  # "diagnosis" | "medication" | "lab" | "symptom"
    text = Column(String, nullable=False)
    source = Column(String, nullable=False)  # "structured" | "note"
    event_date = Column(String, nullable=True)
    age_at_event_years = Column(Integer, nullable=True)
    code = Column(String, nullable=True)
    code_system = Column(String, nullable=True)
    # The FHIR resource this event was read from (Condition.id/MedicationRequest.id/
    # Observation.id, or the source note's resource_id for a note-derived event) -- the
    # citation target a patient Q&A evidence panel points at. Nullable: a C-CDA-merged note has
    # no FHIR resource id to carry forward (see src/emr_pipeline/ccda_loader.py).
    resource_id = Column(String, nullable=True)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))


class ClinicalNoteRecord(Base):
    """One persisted row per de-identified clinical note (src/emr_pipeline/models.py's
    `ClinicalNote`, already scrubbed by Stage 2 before this table ever sees it) -- the note-
    level evidence a patient Q&A citation or the Timeline tab's evidence panel can show as a
    de-identified excerpt. Same versioning/append-only convention as `ClinicalEventRecord`
    above."""

    __tablename__ = "clinical_notes"

    id = Column(Integer, primary_key=True)
    patient_id = Column(String, nullable=False, index=True)
    twin_version = Column(Integer, nullable=False)
    pipeline_version = Column(String, nullable=False)
    note_date = Column(String, nullable=True)
    age_at_note_years = Column(Integer, nullable=True)
    resource_id = Column(String, nullable=True)
    excerpt = Column(String, nullable=False)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
