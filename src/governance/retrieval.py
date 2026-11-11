"""Read access to the audit log (models.py) -- the "post hoc review" the architecture doc's
Section 7 audit-logging concern exists for, which until now meant direct SQLAlchemy access to
`data/processed/twin.db`'s `audit_log` table, not anything reachable through the running
application. Selects and orders already-stored rows only; no reasoning or transformation.

Deliberately knows nothing about DigitalTwin rows or patient-identity resolution -- every
function here just filters `AuditLogEntry.patient_id` by whatever literal string it's given.
That's a real constraint, not an oversight: the EMR/wearable/genomics pipelines each log their
own audit rows under their own domain's raw source ID (a Synthea Patient.id UUID, a VCF sample
column, a wearable subject folder name -- see src/{emr,genomics,wearable}_pipeline/pipeline.py's
own log_audit_event() calls), not under a digital twin's unified patient_id, so "every audit row
for this domain of this patient" requires first resolving which raw source ID that domain's
twin was actually assembled from (DigitalTwin.{domain}_source_id, src/digital_twin/models.py) --
and this module can't do that resolution itself without importing src.digital_twin, which
already imports src.governance.audit for its own logging and would create a real circular
import (the same hazard src/governance/__init__.py's own docstring already flags for
phi_check.py). That composition happens in api/main.py instead, which already depends on both
packages.
"""

from sqlalchemy.orm import Session

from src.governance.models import AuditLogEntry

# A digital twin's domain key (src.digital_twin.retrieval.DOMAINS: "emr"/"genomic"/"wearable")
# is not the same string as the pipeline_stage each pipeline's own log_audit_event() call uses
# (see src/{emr,genomics,wearable}_pipeline/pipeline.py) -- this is the one place that mapping
# is written down, so a caller resolving a domain-specific trace query knows which
# pipeline_stage to filter on.
PIPELINE_STAGE_BY_DOMAIN = {
    "emr": "emr_pipeline",
    "genomic": "genomics_pipeline",
    "wearable": "wearable_pipeline",
}


def get_audit_log_entries(db: Session, patient_id: str) -> list[AuditLogEntry]:
    """Every audit row whose patient_id column exactly matches this string, most recent first.
    Matches the ordering convention src.fusion_layer.retrieval.get_hypotheses_for_patient()
    already uses."""
    return (
        db.query(AuditLogEntry)
        .filter(AuditLogEntry.patient_id == patient_id)
        .order_by(AuditLogEntry.timestamp.desc())
        .all()
    )


def get_audit_log_entries_for_stage(db: Session, patient_id: str, pipeline_stage: str) -> list[AuditLogEntry]:
    """Same as get_audit_log_entries(), further filtered to one exact pipeline_stage string."""
    return (
        db.query(AuditLogEntry)
        .filter(AuditLogEntry.patient_id == patient_id, AuditLogEntry.pipeline_stage == pipeline_stage)
        .order_by(AuditLogEntry.timestamp.desc())
        .all()
    )
