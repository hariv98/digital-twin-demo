"""Cross-cutting governance layer (architecture doc Section 7): "Audit & traceability |
Every transformation and generative output is logged for post hoc review | Audit logging /
lineage tracking". `AuditLogEntry` is that log: one row per pipeline run, across every phase.
`IdentityMapping` is the persisted, append-only record of how this project's digital twins
correspond to the three independent source datasets' own raw IDs -- see its own docstring.
"""

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Integer, String

from src.db.base import Base


class AuditLogEntry(Base):
    """One row per pipeline invocation. `patient_id` is nullable because a handful of actions
    are inherently cohort-level rather than about one patient (see audit.py)."""

    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    patient_id = Column(String, nullable=True, index=True)
    pipeline_stage = Column(String, nullable=False)
    action = Column(String, nullable=False)
    source_file = Column(String, nullable=True)
    pipeline_version = Column(String, nullable=True)


class IdentityMapping(Base):
    """One asserted correspondence between a digital twin's unified `patient_id` and the three
    independent source datasets' own raw IDs (a Synthea `Patient.id` UUID, a wearable subject
    folder name, a VCF sample column). Append-only, same convention as `AuditLogEntry` and
    `DigitalTwin` -- never updated or deleted in place; a changed or corrected mapping is always
    a new row, so the full history of how a patient_id<->source-ID correspondence was ever
    asserted stays reviewable (see src.governance.identity_mapping for the "current mapping is
    the latest row by mapped_at" read convention).

    `mapping_method` records *how* this correspondence was established -- as of this project's
    current data, every row reads `"demo-convention"`, which means exactly what it says and
    nothing more: the EMR (Synthea), wearable (Exam Stress Dataset), and genomics (this demo's
    VCF) source datasets are three INDEPENDENT PUBLIC DATASETS with disjoint, unrelated real
    patient identities (see src.digital_twin.orchestrate's own module docstring). Pairing
    patient-1 with one specific Synthea UUID, one wearable subject folder, and one VCF sample
    column is an arbitrary, explicit, project-internal choice made purely so this demo has
    *something* to assemble a three-domain twin from -- it is NEVER a claim, inference, or
    finding that these are the same real person. Any twin assembled under a "demo-convention"
    mapping is a mechanics demonstration, not real linked patient data. A future `mapping_method`
    value (e.g. a real cross-dataset identity resolution, or genuinely co-generated synthetic
    data for the same identity) would carry a different, equally honest label -- this project has
    neither today (see PROGRESS.md's Next Steps)."""

    __tablename__ = "identity_mappings"

    id = Column(Integer, primary_key=True)
    patient_id = Column(String, nullable=False, index=True)
    emr_patient_id = Column(String, nullable=False)
    wearable_subject_id = Column(String, nullable=False)
    genomic_sample_id = Column(String, nullable=False)
    mapping_method = Column(String, nullable=False)
    # Who/what asserted this mapping -- a person's name/role, a script name, or an automated
    # process identifier. Nullable: not always known or meaningful (e.g. a one-off demo seed).
    mapped_by = Column(String, nullable=True)
    mapped_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
