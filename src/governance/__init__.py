# Deliberately does NOT import phi_check here: phi_check.py imports from src.emr_pipeline
# (reusing its PHI definitions), while src.emr_pipeline's own pipeline functions import
# log_audit_event below to log their own runs -- eagerly importing phi_check at this package's
# top level would make `src.governance` and `src.emr_pipeline` import each other's packages,
# a real circular-import hazard. Import `from src.governance.phi_check import ...` directly
# wherever it's needed instead (tests, verification scripts) -- unlike audit logging, PHI
# checking isn't something every other phase's pipeline needs to import.
from src.governance.audit import log_audit_event
from src.governance.fairness_check import SubgroupFairnessResult, check_subgroup_fairness
from src.governance.identity_mapping import (
    DEMO_CONVENTION_DISCLAIMER,
    build_id_mappings_for_orchestration,
    get_all_current_identity_mappings,
    get_current_identity_mapping,
    record_identity_mapping,
)
from src.governance.models import AuditLogEntry, IdentityMapping
from src.governance.redact import redact_source_file
from src.governance.retrieval import (
    PIPELINE_STAGE_BY_DOMAIN,
    get_audit_log_entries,
    get_audit_log_entries_for_stage,
)
from src.governance.time_display import relative_time, to_utc_aware

__all__ = [
    "AuditLogEntry",
    "DEMO_CONVENTION_DISCLAIMER",
    "IdentityMapping",
    "PIPELINE_STAGE_BY_DOMAIN",
    "SubgroupFairnessResult",
    "build_id_mappings_for_orchestration",
    "check_subgroup_fairness",
    "get_all_current_identity_mappings",
    "get_audit_log_entries",
    "get_audit_log_entries_for_stage",
    "get_current_identity_mapping",
    "log_audit_event",
    "record_identity_mapping",
    "redact_source_file",
    "relative_time",
    "to_utc_aware",
]
