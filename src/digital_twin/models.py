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
