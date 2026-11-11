"""Assembles the three Layer 1 domain embeddings for a patient into a new, versioned
DigitalTwin row (architecture doc Section 4). Pure assembly and storage only -- no
reasoning, prediction, or transformation of the embeddings themselves; converting a numpy
vector to a JSON-storable list is serialization, not a data transformation.
"""

import numpy as np
from sqlalchemy.orm import Session

from src.digital_twin.models import DigitalTwin
from src.governance.audit import log_audit_event


def _as_list(embedding: np.ndarray) -> list[float]:
    return np.asarray(embedding, dtype=np.float64).tolist()


def _next_version(db: Session, patient_id: str) -> int:
    latest = (
        db.query(DigitalTwin)
        .filter(DigitalTwin.patient_id == patient_id)
        .order_by(DigitalTwin.version.desc())
        .first()
    )
    return 1 if latest is None else latest.version + 1


def assemble_and_store_twin(
    db: Session,
    patient_id: str,
    emr_embedding: np.ndarray,
    emr_pipeline_version: str,
    emr_summary: dict,
    genomic_embedding: np.ndarray,
    genomic_pipeline_version: str,
    genomic_summary: dict,
    wearable_embedding: np.ndarray,
    wearable_pipeline_version: str,
    wearable_summary: dict,
    emr_source_id: str | None = None,
    genomic_source_id: str | None = None,
    wearable_source_id: str | None = None,
    emr_missing_data: dict | None = None,
    genomic_missing_data: dict | None = None,
    wearable_missing_data: dict | None = None,
    demographics: dict | None = None,
) -> DigitalTwin:
    """Writes a new versioned digital twin row for `patient_id`. Never overwrites or deletes
    a previous version for that patient -- `version` is always one more than that patient's
    current highest version (1 for a first twin).

    Each domain's `*_summary` is that domain's own labeled clinical summary (see
    src/{emr,genomics,wearable}_pipeline/summary.py) -- required, not optional, so every twin
    assembled going forward always has one alongside its embedding; the fusion layer
    (formatting.py) reads these, not the embeddings, to build hypothesis prompts in clinical
    language rather than vector statistics.

    The `*_source_id` parameters are optional traceability metadata -- the literal source-
    dataset ID (a Synthea Patient.id UUID, a VCF sample column, a wearable subject folder name)
    each domain's data actually came from, if the caller knows it (orchestrate.py's
    orchestrate_twin_for_patient() always does and always passes these through; a caller
    constructing a twin directly, e.g. most tests, usually doesn't have a real one to give).
    Recording this is what lets a trace query find the actual EMR/genomics/wearable pipeline
    run that produced this domain -- those pipelines log their own audit entries under this raw
    source ID, not under the twin's own patient_id (see src/governance/retrieval.py).

    The `*_missing_data` parameters are each domain's own missing-data detector output (see
    src/{emr,genomics,wearable}_pipeline/missing_data.py) -- optional, separate columns from
    `*_summary`, never read by the fusion layer's prompt-building (formatting.py only ever
    reads `*_summary`): a flag about this twin's own data completeness, not clinical evidence.

    `demographics` is the optional `{"sex", "current_age_years"}` summary computed by
    src/emr_pipeline/demographics_summary.py -- never a date of birth, and never derived from
    one by anything that reads it back later (see that module's docstring).
    """
    twin = DigitalTwin(
        patient_id=patient_id,
        version=_next_version(db, patient_id),
        demographics=demographics,
        emr_pipeline_version=emr_pipeline_version,
        emr_embedding=_as_list(emr_embedding),
        emr_summary=emr_summary,
        emr_source_id=emr_source_id,
        emr_missing_data=emr_missing_data,
        genomic_pipeline_version=genomic_pipeline_version,
        genomic_embedding=_as_list(genomic_embedding),
        genomic_summary=genomic_summary,
        genomic_source_id=genomic_source_id,
        genomic_missing_data=genomic_missing_data,
        wearable_pipeline_version=wearable_pipeline_version,
        wearable_embedding=_as_list(wearable_embedding),
        wearable_summary=wearable_summary,
        wearable_source_id=wearable_source_id,
        wearable_missing_data=wearable_missing_data,
    )
    db.add(twin)
    db.commit()
    db.refresh(twin)

    log_audit_event(
        pipeline_stage="digital_twin_assembly",
        action="assemble_and_store_twin",
        patient_id=patient_id,
        source_file=None,  # an assembly of three already-structured embeddings, not one raw file
        pipeline_version=f"emr={emr_pipeline_version};genomic={genomic_pipeline_version};wearable={wearable_pipeline_version}",
        db=db,
    )

    return twin
