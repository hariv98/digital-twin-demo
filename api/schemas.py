"""Pydantic response models for api/main.py. Kept separate from the route definitions so the
response *shape* (what a client can rely on) is easy to read without the routing/DB-lookup
logic around it.

Every timestamp field below is paired with its own `*_relative` string (e.g. "2 months ago",
via src.governance.time_display.relative_time()) -- Safe-Harbor-style date handling (see that
module's docstring): the exact UTC timestamp stays available for genuine traceability/audit
purposes, but a person-facing display defaults to the relative form rather than a precise date
tied to a specific patient.
"""

from datetime import datetime

from pydantic import BaseModel


class DomainEmbedding(BaseModel):
    pipeline_version: str
    embedding: list[float]
    summary: dict
    source_id: str | None
    missing_data: dict | None


class FullTwinResponse(BaseModel):
    """GET /patient/{id}/full-twin -- the whole digital twin: all three domains, each still
    clearly labeled with its own pipeline_version (architecture doc Section 4 traceability
    requirement), nested under its own key so a domain-filtered endpoint's response (below)
    is a strict subset of this one's shape, never a differently-shaped ad hoc object."""

    patient_id: str
    version: int
    created_at: datetime
    created_at_relative: str
    emr: DomainEmbedding
    genomic: DomainEmbedding
    wearable: DomainEmbedding


class DomainResponse(BaseModel):
    """GET /patient/{id}/{emr,genomic,wearable} -- exactly one domain's slice. Deliberately
    has no field that could carry another domain's data -- there's no way to construct this
    model with EMR/genomic/wearable data mixed together. `source_id` is the raw EMR/genomics/
    wearable source-dataset ID this domain's data actually came from (None for a twin assembled
    before that was recorded, or assembled without one -- see DigitalTwin.{domain}_source_id).
    `missing_data` is that domain's own missing-data detector output (`{"missing": [...],
    "flagged": bool, "imputed": False}` -- see src/{emr,genomics,wearable}_pipeline/
    missing_data.py; None under the same conditions as `source_id`)."""

    patient_id: str
    version: int
    domain: str
    pipeline_version: str
    embedding: list[float]
    summary: dict
    source_id: str | None
    missing_data: dict | None


class HypothesisResponse(BaseModel):
    model_config = {"from_attributes": True}

    id: int
    created_at: datetime
    created_at_relative: str
    model: str
    subgroup_trait: str
    supporting_evidence: list[str]
    confidence: float
    source_embedding_ids: list[str]


class HypothesesResponse(BaseModel):
    patient_id: str
    hypotheses: list[HypothesisResponse]


class PatientsResponse(BaseModel):
    patient_ids: list[str]


class AuditLogEntryResponse(BaseModel):
    """One row from src.governance.models.AuditLogEntry -- the "post hoc review" record of a
    single pipeline invocation."""

    id: int
    timestamp: datetime
    timestamp_relative: str
    patient_id: str | None
    pipeline_stage: str
    action: str
    source_file: str | None
    pipeline_version: str | None


class AuditLogResponse(BaseModel):
    """GET /patient/{id}/audit-log -- every audit row citing this patient, most recent first. An
    empty list is a valid 200 (a patient with no audit history yet isn't an error), matching the
    convention already established for GET /patient/{id}/hypotheses."""

    patient_id: str
    audit_log: list[AuditLogEntryResponse]


class DomainTraceResponse(BaseModel):
    """GET /patient/{id}/trace/{domain} -- the actual "where did this come from" answer: one
    domain's summary + embedding_id + pipeline_version + source_id (same as DomainResponse),
    joined with the audit-log rows for that specific domain's pipeline runs against this
    patient. `audit_log` is necessarily empty when `source_id` is None (a twin assembled before
    that was recorded) -- there's no raw source ID to look up a matching pipeline run by."""

    patient_id: str
    version: int
    domain: str
    pipeline_version: str
    embedding_id: str
    summary: dict
    source_id: str | None
    missing_data: dict | None
    audit_log: list[AuditLogEntryResponse]


class HypothesisSourceResponse(BaseModel):
    """One of a hypothesis's source_embedding_ids, resolved into the real domain data it names
    -- not just the opaque ID string."""

    embedding_id: str
    patient_id: str
    version: int
    domain: str
    pipeline_version: str
    summary: dict


class HypothesisSourcesResponse(BaseModel):
    """GET /hypothesis/{id}/sources -- a hypothesis's own claim plus every source_embedding_id
    resolved into real stored domain data. `unresolved` should always be empty for a hypothesis
    this system actually generated (reasoning.generate_hypothesis() rejects any ID outside the
    real candidates it was given before a hypothesis is ever stored) -- a non-empty list here
    would mean that guarantee had somehow been bypassed, not an expected outcome."""

    hypothesis_id: int
    subgroup_trait: str
    confidence: float
    created_at: datetime
    created_at_relative: str
    sources: list[HypothesisSourceResponse]
    unresolved: list[str]


class SearchMatch(BaseModel):
    patient_id: str
    version: int
    matched_value: str | float


class SearchResponse(BaseModel):
    """GET /patients/search -- a narrow, whitelisted field search (see
    src.digital_twin.retrieval's SEARCHABLE_* constants for the full list of what's searchable),
    not a general query language. Returns which patients matched and the value that matched,
    not a full twin dump -- a caller wanting more follows up with the existing per-domain/
    trace endpoints."""

    domain: str
    field: str
    matches: list[SearchMatch]


class IdentityMappingResponse(BaseModel):
    """GET /patient/{id}/identity-mapping -- the current (latest-asserted) correspondence
    between this patient_id and the three source datasets' own raw IDs, plus `disclaimer`: the
    exact same prominent, unabbreviated language shown everywhere else this mapping is surfaced
    (src.governance.identity_mapping.DEMO_CONVENTION_DISCLAIMER) -- a reader of this response
    never has to go looking for the caveat separately."""

    patient_id: str
    emr_patient_id: str
    wearable_subject_id: str
    genomic_sample_id: str
    mapping_method: str
    mapped_by: str | None
    mapped_at: datetime
    mapped_at_relative: str
    disclaimer: str


class SimulatedGapDemoResponse(BaseModel):
    """GET /demo/simulated-gaps -- reads back the precomputed result of
    scripts/run_simulated_gap_demo.py (a gap-injection demo run offline, against throwaway
    copies of fixture data, never the real 5-patient twin.db -- see that script's own
    docstring). This endpoint only ever reads that one already-written JSON file; like every
    other endpoint in this API, it never runs a pipeline on request. `label` is always the
    literal string "SIMULATED GAPS - demo only", so a client can neither mistake this for a
    real patient's missing-data finding nor render it without that qualifier."""

    label: str
    generated_at: str
    domains: dict


class AskRequest(BaseModel):
    """POST /patient/{id}/ask -- the clinician's question about this one patient."""

    question: str


class AskSourceResponse(BaseModel):
    """One evidence record a cited answer points at (src.patient_qa.tools.PatientToolkit's
    output, reshaped for display). `date`/`date_display` mirror this project's existing
    timestamp-pairing convention: the exact underlying date (never shown by default -- see
    DISPLAY_DATES) alongside the display string a person-facing view should actually render.
    Fields not meaningful for this record's domain/type are null rather than omitted, so every
    source in a response has the same shape."""

    evidence_id: str
    domain: str
    record_type: str | None
    text: str | None
    date: str | None
    date_display: str | None
    age_at_event_years: int | None
    resource_id: str | None
    summary: dict | None
    missing_data: dict | None


class AskResponse(BaseModel):
    """POST /patient/{id}/ask -- `found=False` always pairs with the exact fixed
    "I couldn't find that in this patient's records." wording (src.patient_qa.reasoning.
    CANNOT_FIND_MESSAGE), regardless of anything Claude may have drafted internally; `sources`
    is always empty in that case too. When `found=True`, every claim in `answer` is backed by
    at least one entry in `sources` -- src.patient_qa.reasoning's citation whitelist check
    guarantees this before the response is ever built, not this schema."""

    patient_id: str
    question: str
    found: bool
    answer: str
    sources: list[AskSourceResponse]


class PatientConditionResponse(BaseModel):
    """One entry in PatientSummaryResponse.conditions -- the earliest-recorded occurrence of a
    distinct diagnosis ("current conditions with when each started"), never the raw calendar
    date by default (see `date_display`, src.governance.time_display.format_event_date())."""

    text: str
    date: str | None
    date_display: str
    evidence_id: str


class PatientMedicationResponse(BaseModel):
    """Same shape as PatientConditionResponse, for medications."""

    text: str
    date: str | None
    date_display: str
    evidence_id: str


class PatientSummaryResponse(BaseModel):
    """GET /patient/{id}/summary -- the plain-language landing-page card
    (src.digital_twin.patient_summary.build_patient_summary()): `patient_id` (already
    pseudonymous) plus `sex`/`current_age_years` -- never a name, never a date of birth --
    current conditions with onset, current medications, symptoms, one-line wearable/genetics
    summaries (each paired with its own caveat -- "not a pain measure" for wearable, the
    small-sample-data note for genetics), a short data-gaps note (None if nothing is flagged),
    and the fixed advisory-only notice."""

    patient_id: str
    version: int
    sex: str | None
    current_age_years: int | None
    conditions: list[PatientConditionResponse]
    medications: list[PatientMedicationResponse]
    symptoms: list[str]
    wearable_summary: str
    wearable_caveat: str
    genetics_summary: str
    genetics_caveat: str
    data_gaps_note: str | None
    advisory_notice: str


class PatientTimelineResponse(BaseModel):
    """GET /patient/{id}/timeline -- every clean clinical event plus every note, merged into
    one chronological list (src.digital_twin.patient_summary.build_patient_timeline()) --
    reuses AskSourceResponse's shape, since this is the same kind of evidence record the Ask
    feature's sources already are, just browsable directly rather than only reachable via a
    citation."""

    patient_id: str
    entries: list[AskSourceResponse]
