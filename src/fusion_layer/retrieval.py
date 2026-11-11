"""Read access to stored hypotheses (models.py) -- selects and filters already-stored rows,
no reasoning happens here.
"""

from sqlalchemy.orm import Session

from src.digital_twin.retrieval import get_twin_domain
from src.fusion_layer.formatting import parse_embedding_id
from src.fusion_layer.models import Hypothesis


def get_hypothesis_by_id(db: Session, hypothesis_id: int) -> Hypothesis | None:
    return db.query(Hypothesis).filter(Hypothesis.id == hypothesis_id).first()


def get_hypothesis_sources(db: Session, hypothesis_id: int) -> dict | None:
    """Resolves a hypothesis's `source_embedding_ids` -- opaque strings on their own -- into the
    actual domain data each one names: {patient_id, version, domain, pipeline_version, summary}.
    This is the "traceability layer" guarantee (architecture doc Section 5) made concrete and
    queryable, rather than left as something a UI has to reconstruct itself from raw ID strings.

    Returns None if `hypothesis_id` doesn't exist. Otherwise returns
    {"hypothesis": Hypothesis, "resolved": [...], "unresolved": [...]} -- `unresolved` holds any
    source_embedding_id that didn't parse or doesn't match a currently-stored twin domain. This
    should always be empty for any hypothesis this system actually generated (reasoning.py's
    generate_hypothesis() rejects a response citing anything outside the real candidate IDs it
    was given, before the hypothesis is ever stored -- see its own docstring), so a non-empty
    `unresolved` here would mean that whitelist guarantee had somehow been bypassed, not that
    this is an expected, normal outcome.
    """
    hypothesis = get_hypothesis_by_id(db, hypothesis_id)
    if hypothesis is None:
        return None

    resolved = []
    unresolved = []
    for eid in hypothesis.source_embedding_ids:
        parsed = parse_embedding_id(eid)
        domain_slice = get_twin_domain(db, parsed[0], parsed[2], version=parsed[1]) if parsed else None
        if domain_slice is None:
            unresolved.append(eid)
        else:
            resolved.append({"embedding_id": eid, **domain_slice})

    return {"hypothesis": hypothesis, "resolved": resolved, "unresolved": unresolved}


def get_hypotheses_for_patient(db: Session, patient_id: str) -> list[Hypothesis]:
    """Every hypothesis that cites at least one of `patient_id`'s embeddings in its
    `source_embedding_ids`. There's no `patient_id` column on `Hypothesis` (one hypothesis can
    span several patients' embeddings -- see models.py), so this matches by parsing each
    stored ID's leading `"{patient_id}:..."` component (the same convention
    `src.fusion_layer.formatting.embedding_id()` produces and `reasoning.store_hypothesis()`
    parses for audit logging) rather than a database-level JSON query, keeping this portable
    across SQLite and Postgres without dialect-specific JSON operators."""
    matches = []
    for hypothesis in db.query(Hypothesis).order_by(Hypothesis.created_at.desc()).all():
        source_patient_ids = {eid.split(":")[0] for eid in hypothesis.source_embedding_ids}
        if patient_id in source_patient_ids:
            matches.append(hypothesis)
    return matches
