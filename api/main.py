"""FastAPI backend (architecture doc: read access to the digital twin store and the fusion
layer's generated hypotheses). Retrospective, advisory-only -- every endpoint except one only
ever reads already-computed, already-stored data; nothing here runs a pipeline or performs
cluster-level reasoning on request. The one deliberate exception is
`POST /patient/{id}/ask` (src/patient_qa/) -- a live, per-patient question-answering call to
Claude, gated behind `ENABLE_PATIENT_QA` and a per-minute rate limit specifically because
there's still no authentication anywhere in this API (see that endpoint's own docstring and
PROGRESS.md's Known Issues).
"""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.schemas import (
    AskRequest,
    AskResponse,
    AskSourceResponse,
    AuditLogEntryResponse,
    AuditLogResponse,
    DomainEmbedding,
    DomainResponse,
    DomainTraceResponse,
    FullTwinResponse,
    HypothesesResponse,
    HypothesisResponse,
    HypothesisSourcesResponse,
    IdentityMappingResponse,
    PatientConditionResponse,
    PatientMedicationResponse,
    PatientsResponse,
    PatientSummaryResponse,
    PatientTimelineResponse,
    SearchResponse,
    SimulatedGapDemoResponse,
)
from src.db.migrate import run_migrations_to_head
from src.db.session import engine, get_db
from src.digital_twin.patient_summary import build_patient_summary, build_patient_timeline
from src.digital_twin.retrieval import DOMAINS, get_twin, get_twin_domain, list_patient_ids, search_twins
from src.fusion_layer.formatting import embedding_id
from src.fusion_layer.reasoning import get_anthropic_client
from src.fusion_layer.retrieval import get_hypotheses_for_patient, get_hypothesis_sources
from src.governance.identity_mapping import DEMO_CONVENTION_DISCLAIMER, get_current_identity_mapping
from src.governance.redact import redact_source_file
from src.governance.retrieval import PIPELINE_STAGE_BY_DOMAIN, get_audit_log_entries, get_audit_log_entries_for_stage
from src.governance.time_display import format_event_date, relative_time
from src.patient_qa.rate_limit import patient_qa_rate_limiter
from src.patient_qa.reasoning import answer_patient_question_and_log

ENABLE_PATIENT_QA = os.environ.get("ENABLE_PATIENT_QA", "true").lower() not in ("false", "0", "no")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Brings the schema to Alembic's "head" revision on startup -- creates every table from
    # scratch on a brand-new database (e.g. a fresh clone with no baked-in demo DB), and is a
    # safe no-op on a database already at head (e.g. the pre-populated demo DB baked into the
    # Docker image, already stamped there -- see PROGRESS.md's Alembic adoption notes). Replaces
    # the earlier Base.metadata.create_all(bind=engine) call, which could only ever add missing
    # tables, never alter an existing one.
    run_migrations_to_head()
    yield


app = FastAPI(title="Digital Twin Demo API", lifespan=lifespan)


@app.get("/health")
def health():
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return {"status": "ok"}


@app.get("/patients", response_model=PatientsResponse)
def list_patients(db: Session = Depends(get_db)):
    """Every patient_id with at least one stored digital twin -- what the demo UI's patient
    picker (app/main.py) populates itself from."""
    return PatientsResponse(patient_ids=list_patient_ids(db))


@app.get("/patient/{patient_id}/full-twin", response_model=FullTwinResponse)
def get_full_twin(patient_id: str, db: Session = Depends(get_db)):
    twin = get_twin(db, patient_id)
    if twin is None:
        raise HTTPException(status_code=404, detail=f"No digital twin found for patient_id={patient_id!r}")

    return FullTwinResponse(
        patient_id=twin.patient_id,
        version=twin.version,
        created_at=twin.created_at,
        created_at_relative=relative_time(twin.created_at),
        emr=DomainEmbedding(
            pipeline_version=twin.emr_pipeline_version,
            embedding=twin.emr_embedding,
            summary=twin.emr_summary or {},
            source_id=twin.emr_source_id,
            missing_data=twin.emr_missing_data,
        ),
        genomic=DomainEmbedding(
            pipeline_version=twin.genomic_pipeline_version,
            embedding=twin.genomic_embedding,
            summary=twin.genomic_summary or {},
            source_id=twin.genomic_source_id,
            missing_data=twin.genomic_missing_data,
        ),
        wearable=DomainEmbedding(
            pipeline_version=twin.wearable_pipeline_version,
            embedding=twin.wearable_embedding,
            summary=twin.wearable_summary or {},
            source_id=twin.wearable_source_id,
            missing_data=twin.wearable_missing_data,
        ),
    )


def _get_domain_or_404(patient_id: str, domain: str, db: Session) -> DomainResponse:
    result = get_twin_domain(db, patient_id, domain)
    if result is None:
        raise HTTPException(status_code=404, detail=f"No digital twin found for patient_id={patient_id!r}")
    return DomainResponse(**result)


@app.get("/patient/{patient_id}/emr", response_model=DomainResponse)
def get_emr_domain(patient_id: str, db: Session = Depends(get_db)):
    return _get_domain_or_404(patient_id, "emr", db)


@app.get("/patient/{patient_id}/genomic", response_model=DomainResponse)
def get_genomic_domain(patient_id: str, db: Session = Depends(get_db)):
    return _get_domain_or_404(patient_id, "genomic", db)


@app.get("/patient/{patient_id}/wearable", response_model=DomainResponse)
def get_wearable_domain(patient_id: str, db: Session = Depends(get_db)):
    return _get_domain_or_404(patient_id, "wearable", db)


assert set(DOMAINS) == {"emr", "genomic", "wearable"}, "a domain route above is missing/stale"


@app.get("/patient/{patient_id}/identity-mapping", response_model=IdentityMappingResponse)
def get_identity_mapping(patient_id: str, db: Session = Depends(get_db)):
    """The current (latest-asserted) correspondence between this patient_id and the three
    source datasets' own raw IDs (src/governance/identity_mapping.py), with `disclaimer`
    carrying the same prominent language shown everywhere else this mapping is surfaced. 404 if
    no mapping has ever been recorded for this patient_id -- see
    scripts/seed_identity_mappings.py, which records this project's current demo-convention
    pairing."""
    mapping = get_current_identity_mapping(db, patient_id)
    if mapping is None:
        raise HTTPException(status_code=404, detail=f"No identity mapping recorded for patient_id={patient_id!r}")

    return IdentityMappingResponse(
        patient_id=mapping.patient_id,
        emr_patient_id=mapping.emr_patient_id,
        wearable_subject_id=mapping.wearable_subject_id,
        genomic_sample_id=mapping.genomic_sample_id,
        mapping_method=mapping.mapping_method,
        mapped_by=mapping.mapped_by,
        mapped_at=mapping.mapped_at,
        mapped_at_relative=relative_time(mapping.mapped_at),
        disclaimer=DEMO_CONVENTION_DISCLAIMER,
    )


@app.get("/patient/{patient_id}/summary", response_model=PatientSummaryResponse)
def get_patient_summary(patient_id: str, db: Session = Depends(get_db)):
    """The plain-language landing-page card (src.digital_twin.patient_summary) -- current
    conditions with when each started, current medications, symptoms, one-line wearable/
    genetics summaries, a short data-gaps note, and the fixed advisory-only notice. 404 if no
    twin has been assembled for this patient yet."""
    summary = build_patient_summary(db, patient_id)
    if summary is None:
        raise HTTPException(status_code=404, detail=f"No digital twin found for patient_id={patient_id!r}")

    return PatientSummaryResponse(
        patient_id=summary["patient_id"],
        version=summary["version"],
        sex=summary["sex"],
        current_age_years=summary["current_age_years"],
        conditions=[PatientConditionResponse(**c) for c in summary["conditions"]],
        medications=[PatientMedicationResponse(**m) for m in summary["medications"]],
        symptoms=summary["symptoms"],
        wearable_summary=summary["wearable_summary"],
        wearable_caveat=summary["wearable_caveat"],
        genetics_summary=summary["genetics_summary"],
        genetics_caveat=summary["genetics_caveat"],
        data_gaps_note=summary["data_gaps_note"],
        advisory_notice=summary["advisory_notice"],
    )


@app.get("/patient/{patient_id}/timeline", response_model=PatientTimelineResponse)
def get_patient_timeline(patient_id: str, db: Session = Depends(get_db)):
    """Every clean clinical event plus every note, merged into one chronological list
    (src.digital_twin.patient_summary) -- the full historical record a clinician can browse,
    as opposed to the Summary card's deduped "current state" view. 404 if no twin has been
    assembled for this patient yet; `entries: []` (not 404) if a twin exists but has no EMR
    evidence at all (e.g. assembled before Phase 16A persisted it)."""
    entries = build_patient_timeline(db, patient_id)
    if entries is None:
        raise HTTPException(status_code=404, detail=f"No digital twin found for patient_id={patient_id!r}")

    return PatientTimelineResponse(patient_id=patient_id, entries=[_format_source(e) for e in entries])


@app.get("/patient/{patient_id}/hypotheses", response_model=HypothesesResponse)
def get_hypotheses(patient_id: str, db: Session = Depends(get_db)):
    """The fusion layer's stored hypotheses that cite this patient, each with its
    source_embedding_ids (the traceability references back to the exact embeddings that
    produced it) included. An empty list is a valid 200, not a 404 -- a patient having no
    hypotheses yet isn't an error."""
    hypotheses = get_hypotheses_for_patient(db, patient_id)
    return HypothesesResponse(
        patient_id=patient_id,
        hypotheses=[
            HypothesisResponse(
                id=h.id,
                created_at=h.created_at,
                created_at_relative=relative_time(h.created_at),
                model=h.model,
                subgroup_trait=h.subgroup_trait,
                supporting_evidence=h.supporting_evidence,
                confidence=h.confidence,
                source_embedding_ids=h.source_embedding_ids,
            )
            for h in hypotheses
        ],
    )


def _audit_entries(rows) -> list[AuditLogEntryResponse]:
    """Builds the response shape for a batch of real AuditLogEntry rows. `source_file` goes
    through redact_source_file() here, not at the point it's written (src.governance.audit) --
    the raw path (e.g. Synthea's "{given}_{family}_{uuid}.json" EMR bundle naming, which embeds
    a real name despite every structured field already being de-identified) stays faithfully
    logged for genuine internal audit use; this is the boundary where it's about to leave the
    system through a read endpoint instead."""
    return [
        AuditLogEntryResponse(
            id=row.id,
            timestamp=row.timestamp,
            timestamp_relative=relative_time(row.timestamp),
            patient_id=row.patient_id,
            pipeline_stage=row.pipeline_stage,
            action=row.action,
            source_file=redact_source_file(row.source_file),
            pipeline_version=row.pipeline_version,
        )
        for row in rows
    ]


@app.get("/patient/{patient_id}/audit-log", response_model=AuditLogResponse)
def get_patient_audit_log(patient_id: str, db: Session = Depends(get_db)):
    """Every audit row for this patient -- the "post hoc review" record the architecture doc's
    governance section calls for. An empty list is a valid 200, not a 404 -- same convention as
    /hypotheses.

    Merges two kinds of rows, since they're logged under two different ID conventions: rows
    logged directly under this twin's own patient_id (digital_twin_assembly, fusion_layer --
    the stages that always know the twin's unified identity), plus, for each domain whose
    source_id the *latest* twin version recorded, that domain's own pipeline-run rows (logged
    under the raw EMR/genomics/wearable source ID, not under patient_id -- see
    src/governance/retrieval.py's module docstring for why). A domain with no recorded
    source_id (a twin assembled before that was tracked) simply contributes nothing here, same
    as /trace/{domain} below.
    """
    rows = list(get_audit_log_entries(db, patient_id))

    twin = get_twin(db, patient_id)
    if twin is not None:
        for domain in DOMAINS:
            source_id = getattr(twin, f"{domain}_source_id")
            if source_id:
                rows.extend(get_audit_log_entries_for_stage(db, source_id, PIPELINE_STAGE_BY_DOMAIN[domain]))

    rows = sorted({row.id: row for row in rows}.values(), key=lambda row: row.timestamp, reverse=True)
    return AuditLogResponse(patient_id=patient_id, audit_log=_audit_entries(rows))


@app.get("/patient/{patient_id}/trace/{domain}", response_model=DomainTraceResponse)
def trace_patient_domain(patient_id: str, domain: str, db: Session = Depends(get_db)):
    """The actual "where did this come from" answer for one domain: its summary + embedding_id
    + pipeline_version + source_id (same data /patient/{id}/{domain} already returns), joined
    with the audit-log rows for that specific domain's own pipeline runs -- source_file and
    when it ran, not just which pipeline_version produced it. Looked up via the domain's
    recorded source_id (the raw EMR/genomics/wearable ID that pipeline's own audit rows are
    logged under), not this patient's own patient_id -- see src/governance/retrieval.py's
    module docstring for why those are different IDs. `audit_log` comes back empty, not an
    error, when source_id is None (a twin assembled before it was tracked)."""
    if domain not in DOMAINS:
        raise HTTPException(status_code=400, detail=f"Unknown domain {domain!r}, expected one of {DOMAINS}")

    result = get_twin_domain(db, patient_id, domain)
    if result is None:
        raise HTTPException(status_code=404, detail=f"No digital twin found for patient_id={patient_id!r}")

    source_id = result["source_id"]
    audit_rows = get_audit_log_entries_for_stage(db, source_id, PIPELINE_STAGE_BY_DOMAIN[domain]) if source_id else []
    return DomainTraceResponse(
        patient_id=result["patient_id"],
        version=result["version"],
        domain=result["domain"],
        pipeline_version=result["pipeline_version"],
        embedding_id=embedding_id(result["patient_id"], result["version"], domain),
        summary=result["summary"],
        source_id=source_id,
        missing_data=result["missing_data"],
        audit_log=_audit_entries(audit_rows),
    )


@app.get("/hypothesis/{hypothesis_id}/sources", response_model=HypothesisSourcesResponse)
def get_hypothesis_sources_endpoint(hypothesis_id: int, db: Session = Depends(get_db)):
    """Resolves a hypothesis's source_embedding_ids into the real domain data each one names --
    the "traceability layer" guarantee (architecture doc Section 5) made directly queryable,
    instead of leaving a client to reconstruct it from opaque ID strings. `unresolved` should
    always be empty in practice (see get_hypothesis_sources()'s own docstring for why)."""
    result = get_hypothesis_sources(db, hypothesis_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"No hypothesis found with id={hypothesis_id!r}")

    hypothesis = result["hypothesis"]
    return HypothesisSourcesResponse(
        hypothesis_id=hypothesis.id,
        subgroup_trait=hypothesis.subgroup_trait,
        confidence=hypothesis.confidence,
        created_at=hypothesis.created_at,
        created_at_relative=relative_time(hypothesis.created_at),
        sources=result["resolved"],
        unresolved=result["unresolved"],
    )


@app.get("/patients/search", response_model=SearchResponse)
def search_patients(
    domain: str,
    field: str,
    contains: str | None = None,
    equals: str | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
    key: str | None = None,
    db: Session = Depends(get_db),
):
    """A narrow, whitelisted field search across the latest version of every stored twin -- not
    a general query language. See src.digital_twin.retrieval's SEARCHABLE_* constants for
    exactly which (domain, field) combinations are searchable; an unrecognized one, a missing
    operator, or an operator that doesn't fit the field's type all come back as 400s with a
    clear message rather than silently matching nothing."""
    try:
        matches = search_twins(
            db,
            domain=domain,
            field=field,
            contains=contains,
            equals=equals,
            min_value=min_value,
            max_value=max_value,
            key=key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return SearchResponse(domain=domain, field=field, matches=matches)


SIMULATED_GAP_DEMO_PATH = Path("data/processed/simulated_gap_demo.json")


@app.get("/demo/simulated-gaps", response_model=SimulatedGapDemoResponse)
def get_simulated_gap_demo():
    """Reads back the precomputed result of scripts/run_simulated_gap_demo.py -- a gap-
    injection demo that runs each pipeline's missing-data detector against a deliberately
    corrupted *copy* of fixture data, never the real 5-patient twin.db (see that script's
    docstring). This endpoint only ever reads the one JSON file that script already wrote; it
    never runs a pipeline itself, same as every other endpoint here. 404 if the script hasn't
    been run yet."""
    if not SIMULATED_GAP_DEMO_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Simulated-gap demo hasn't been run yet -- see scripts/run_simulated_gap_demo.py",
        )
    with open(SIMULATED_GAP_DEMO_PATH) as f:
        payload = json.load(f)
    return SimulatedGapDemoResponse(**payload)


def get_qa_client() -> anthropic.Anthropic:
    """A separate, module-level function (not inlined in the route below) so tests can
    monkeypatch it -- a mocked client never needs a real ANTHROPIC_API_KEY to exercise this
    endpoint's logic. Deliberately NOT a FastAPI `Depends(...)` parameter: that would resolve
    (and construct a real client) for every request before the route body's own
    ENABLE_PATIENT_QA/twin-exists/rate-limit checks ever run -- found the hard way in Docker,
    where a container with no ANTHROPIC_API_KEY at all turned every one of those checks into an
    unconditional 500 instead of the intended 403/404/429, since building the client raised
    before the function body got a chance to short-circuit first."""
    return get_anthropic_client()


def _format_source(source: dict) -> AskSourceResponse:
    date = source.get("date")
    age = source.get("age_at_event_years")
    text = source.get("text")
    if text is None and source.get("record_type") == "demographics":
        # PatientToolkit.get_demographics()'s evidence shape has no "text" field of its own --
        # without this, a citation to it would silently lose its actual content (sex/age) here,
        # even though Claude's own answer text already drew on it correctly from the tool
        # result it saw directly. Found while building the evidence panel UI, which is exactly
        # where this would otherwise show up as an empty, uninformative source.
        text = f"sex: {source.get('sex')}, approximate age: {source.get('current_age_years')}"
    return AskSourceResponse(
        evidence_id=source["evidence_id"],
        domain=source["domain"],
        record_type=source.get("record_type"),
        text=text,
        date=date,
        date_display=format_event_date(date, age) if date else None,
        age_at_event_years=age,
        resource_id=source.get("resource_id"),
        summary=source.get("summary"),
        missing_data=source.get("missing_data"),
    )


@app.post("/patient/{patient_id}/ask", response_model=AskResponse)
def ask_about_patient(patient_id: str, body: AskRequest, db: Session = Depends(get_db)):
    """Answers a clinician's question about exactly one patient, using only that patient's own
    stored records (src/patient_qa/) -- the one endpoint in this API that calls Claude live, on
    request. Gated behind `ENABLE_PATIENT_QA` (env var, default on) and a simple per-minute rate
    limit: there's still no authentication anywhere in this API, so both exist specifically to
    bound how many real (billed) Claude calls an unauthenticated caller can trigger. Only
    already-de-identified evidence (src.digital_twin.clinical_evidence, already scrubbed by
    Phase 1's de-identification before it was ever persisted) is ever sent to the Claude API for
    this feature -- real patient data would need an appropriate agreement with the model
    provider and real authentication in front of this endpoint first (see PROGRESS.md).

    403 if the feature is disabled; 404 if no twin exists for `patient_id` (nothing to answer
    questions about yet); 429 if the rate limit is exceeded; 503 if the feature is enabled but
    no ANTHROPIC_API_KEY is configured -- checked in that order, all before a real Claude client
    is ever constructed, so a missing API key never masks which of those is actually the
    reason. `found=False` always means the exact fixed "I couldn't find that in this patient's
    records." text, never a partial or unsupported claim -- src.patient_qa.reasoning's citation
    whitelist enforces this before this route ever sees the result.
    """
    if not ENABLE_PATIENT_QA:
        raise HTTPException(status_code=403, detail="Patient Q&A is disabled (set ENABLE_PATIENT_QA=true to enable)")

    if get_twin(db, patient_id) is None:
        raise HTTPException(status_code=404, detail=f"No digital twin found for patient_id={patient_id!r}")

    if not patient_qa_rate_limiter.allow():
        raise HTTPException(status_code=429, detail="Rate limit exceeded for patient Q&A -- try again in a minute")

    try:
        client = get_qa_client()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    result = answer_patient_question_and_log(client, db, patient_id, body.question)

    return AskResponse(
        patient_id=patient_id,
        question=body.question,
        found=result["found"],
        answer=result["answer"],
        sources=[_format_source(s) for s in result["sources"]],
    )
