"""Reads and writes `IdentityMapping` rows (models.py) -- the persisted, append-only record this
project's five-fixes plan asked for, replacing the ad hoc positional pairing that used to live
only as copy-pasted ID lists scattered across one-off scripts
(scripts/seed_identity_mappings.py is now the single place that list is written down) and
`tests/test_digital_twin_orchestrate.py`'s module constants.

`DEMO_CONVENTION_DISCLAIMER` is the one piece of "prominent language" text reused everywhere a
mapping is shown to a reader (API responses, the Streamlit UI, this module's own docstrings) --
defined once here so the wording can never quietly drift between those surfaces.
"""

from sqlalchemy.orm import Session

from src.governance.audit import log_audit_event
from src.governance.models import IdentityMapping

DEMO_CONVENTION_DISCLAIMER = (
    "The EMR (Synthea), wearable (Exam Stress Dataset), and genomics (this demo's VCF) source "
    "datasets are three INDEPENDENT PUBLIC DATASETS with disjoint, unrelated real patient "
    "identities. This mapping is an arbitrary, explicit, project-internal pairing made purely "
    "so this demo has something to assemble a three-domain twin from -- it is NOT a claim, "
    "inference, or finding that these are the same real person. Treat any twin assembled under "
    "this mapping as a mechanics demonstration, not real linked patient data."
)


def record_identity_mapping(
    db: Session,
    patient_id: str,
    emr_patient_id: str,
    wearable_subject_id: str,
    genomic_sample_id: str,
    mapping_method: str,
    mapped_by: str | None = None,
) -> IdentityMapping:
    """Writes one new identity-mapping row and returns it. Never overwrites or deletes a
    previous mapping for `patient_id` -- see IdentityMapping's own docstring for why this is
    append-only. Also writes an audit_log row (pipeline_stage="identity_mapping"), same as every
    other write path in this project (assemble_and_store_twin, the Phase 1-3 pipelines,
    store_hypothesis)."""
    mapping = IdentityMapping(
        patient_id=patient_id,
        emr_patient_id=emr_patient_id,
        wearable_subject_id=wearable_subject_id,
        genomic_sample_id=genomic_sample_id,
        mapping_method=mapping_method,
        mapped_by=mapped_by,
    )
    db.add(mapping)
    db.commit()
    db.refresh(mapping)

    log_audit_event(
        pipeline_stage="identity_mapping",
        action="record_identity_mapping",
        patient_id=patient_id,
        source_file=None,
        pipeline_version=mapping_method,
        db=db,
    )

    return mapping


def get_current_identity_mapping(db: Session, patient_id: str) -> IdentityMapping | None:
    """The most recently asserted mapping for `patient_id` (append-only table -- "current" means
    the latest row by `mapped_at`, ties broken by `id`). None if no mapping has ever been
    recorded for this patient_id."""
    return (
        db.query(IdentityMapping)
        .filter(IdentityMapping.patient_id == patient_id)
        .order_by(IdentityMapping.mapped_at.desc(), IdentityMapping.id.desc())
        .first()
    )


def get_all_current_identity_mappings(db: Session) -> list[IdentityMapping]:
    """The current (latest-by-mapped_at) mapping row for every distinct patient_id that has
    ever had one recorded, sorted by patient_id."""
    patient_ids = [
        row[0] for row in db.query(IdentityMapping.patient_id).distinct().order_by(IdentityMapping.patient_id).all()
    ]
    return [get_current_identity_mapping(db, patient_id) for patient_id in patient_ids]


def build_id_mappings_for_orchestration(db: Session) -> list[dict]:
    """The current identity mappings, reshaped into the `id_mappings` list of dicts
    `src.digital_twin.orchestrate.orchestrate_twins_for_cohort()` expects
    (`{"patient_id", "emr_patient_id", "wearable_subject_id", "genomic_sample_id"}`) -- so a
    future cohort re-assembly reads this persisted table instead of a freshly hand-written list
    of IDs."""
    return [
        {
            "patient_id": mapping.patient_id,
            "emr_patient_id": mapping.emr_patient_id,
            "wearable_subject_id": mapping.wearable_subject_id,
            "genomic_sample_id": mapping.genomic_sample_id,
        }
        for mapping in get_all_current_identity_mappings(db)
    ]
