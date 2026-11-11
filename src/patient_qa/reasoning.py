"""Per-patient question answering: Claude, with tool use, over the read-only lookups in
tools.py -- a different capability from src/fusion_layer/reasoning.py's Layer 3 (which reasons
over a *cluster's* structured embedding summary to produce a research hypothesis). This module
answers one clinician's question about one specific, already-selected patient, grounded
entirely in that patient's own stored records, with no reasoning over embeddings, clusters, or
multiple patients at all.

Traceability guarantee, generalized from Layer 3's single-forced-tool-call version to this
module's multi-turn tool-use loop: every citation in a final answer must be an `evidence_id`
that a lookup tool actually returned earlier in *this* conversation (`PatientToolkit.
surfaced_evidence`) -- never one Claude invented. An answer that cites anything outside that
whitelist, or that claims `found=true` with no citations at all, is rejected (raises
`UngroundedAnswerError`) rather than returned -- the same "reject, don't repair" posture Layer 3
takes toward a hallucinated `source_embedding_id`.

Never uses outside medical knowledge to fill a gap: the system prompt instructs this, and the
whitelist check enforces it structurally -- an answer with no real citation cannot pass through
regardless of what the prompt did or didn't successfully convey.
"""

import json

import anthropic
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.governance.audit import log_audit_event
from src.patient_qa.tools import LOOKUP_METHODS, PatientToolkit

DEFAULT_MODEL = "claude-sonnet-5"

CANNOT_FIND_MESSAGE = "I couldn't find that in this patient's records."

MAX_TOOL_ITERATIONS = 6

_RETRYABLE_EXCEPTIONS = (
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
)


class UngroundedAnswerError(Exception):
    """Raised when Claude's final answer claims found=true but isn't properly grounded: no
    citations at all, or a citation that doesn't match any evidence_id this conversation's tool
    calls actually surfaced. Callers (the API layer) catch this and fall back to
    CANNOT_FIND_MESSAGE rather than ever returning an ungrounded answer."""


@retry(
    retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    reraise=True,
)
def _call_claude(client: anthropic.Anthropic, **kwargs):
    return client.messages.create(**kwargs)


_ANSWER_TOOL_NAME = "answer_question"

_ANSWER_TOOL = {
    "name": _ANSWER_TOOL_NAME,
    "description": (
        "Gives the final answer to the clinician's question about this one patient. Call this "
        "exactly once, as your last step, after gathering whatever facts you need from the "
        "lookup tools."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "found": {
                "type": "boolean",
                "description": "True only if this patient's own records actually contain the answer.",
            },
            "answer": {
                "type": "string",
                "description": (
                    "The answer, in plain clinical English, if found is true. Must not include "
                    "anything not directly supported by the cited evidence_ids. Leave empty if "
                    "found is false."
                ),
            },
            "citations": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "The exact evidence_id values (as returned by the lookup tools) that "
                    "support every claim in the answer. Required and non-empty if found is "
                    "true; empty if found is false."
                ),
            },
        },
        "required": ["found", "answer", "citations"],
    },
}


def _lookup_tool_schemas() -> list[dict]:
    return [
        {"name": name, "description": description, "input_schema": {"type": "object", "properties": {}}}
        for name, description in LOOKUP_METHODS.items()
    ]


_SYSTEM_PROMPT = (
    "You answer a clinician's questions about ONE specific patient, using only the lookup tools "
    "provided -- never your own outside medical knowledge, and never anything about any other "
    "patient (these tools only ever return this one patient's own records; there is no way to "
    "ask them about anyone else). The wearable summary is a stress/activity estimate, not a "
    "pain measure -- describe it as such if asked about it. This is a retrospective, "
    "advisory-only research tool, not for real-time clinical decision-making.\n\n"
    "Rules:\n"
    "- Call lookup tools to gather facts before answering. Call as many as you need.\n"
    "- Never guess, infer, or fill a gap with outside medical knowledge. If the records don't "
    "contain the answer, say so by answering found=false.\n"
    "- When you have enough information, call answer_question exactly once, as your final step.\n"
    "- If you found the answer: found=true, write the answer in plain clinical English (no "
    "jargon, no pipeline or technical terms), and cite every evidence_id (exactly as returned "
    "by a lookup tool) that supports it. Never leave citations empty when found is true.\n"
    "- If you did not find the answer in the records: found=false, leave answer and citations "
    "empty."
)


def _not_found_result() -> dict:
    return {"found": False, "answer": CANNOT_FIND_MESSAGE, "citations": [], "sources": []}


def _execute_lookup(toolkit: PatientToolkit, tool_name: str) -> list[dict]:
    method = getattr(toolkit, tool_name, None)
    if method is None:
        return []
    return method()


def _finalize_answer(tool_input: dict, surfaced_evidence: dict[str, dict]) -> dict:
    found = bool(tool_input.get("found"))
    if not found:
        return _not_found_result()

    citations = tool_input.get("citations") or []
    if not citations:
        raise UngroundedAnswerError("Claude answered found=true with no citations at all")

    unknown = [c for c in citations if c not in surfaced_evidence]
    if unknown:
        raise UngroundedAnswerError(f"Claude cited evidence_ids never surfaced this conversation: {unknown}")

    return {
        "found": True,
        "answer": tool_input.get("answer") or "",
        "citations": citations,
        "sources": [surfaced_evidence[c] for c in citations],
    }


def answer_patient_question(
    client: anthropic.Anthropic,
    db,
    patient_id: str,
    question: str,
    version: int | None = None,
    model: str = DEFAULT_MODEL,
) -> dict:
    """Answers `question` about exactly one patient (`patient_id`, optionally a specific twin
    `version`, defaulting to the current one). Returns
    `{"found": bool, "answer": str, "citations": [evidence_id, ...], "sources": [evidence, ...]}`
    -- `answer` is always CANNOT_FIND_MESSAGE when `found` is False, regardless of what Claude
    may have drafted, so the exact wording this feature promises is guaranteed by code, not by
    the model following instructions.

    Raises `UngroundedAnswerError` if Claude's final answer claims found=true without being
    properly grounded in evidence this conversation actually surfaced -- callers must catch
    this and fall back to the same "couldn't find" response, never surface an ungrounded claim.
    """
    toolkit = PatientToolkit(db, patient_id, version)
    tools = _lookup_tool_schemas() + [_ANSWER_TOOL]
    messages: list[dict] = [{"role": "user", "content": question}]

    for _ in range(MAX_TOOL_ITERATIONS):
        response = _call_claude(
            client,
            model=model,
            max_tokens=1024,
            system=_SYSTEM_PROMPT,
            tools=tools,
            tool_choice={"type": "any"},
            messages=messages,
        )
        messages.append({"role": "assistant", "content": response.content})

        tool_use_blocks = [block for block in response.content if getattr(block, "type", None) == "tool_use"]
        if not tool_use_blocks:
            return _not_found_result()

        answer_block = next((b for b in tool_use_blocks if b.name == _ANSWER_TOOL_NAME), None)
        if answer_block is not None:
            return _finalize_answer(answer_block.input, toolkit.surfaced_evidence)

        tool_results = []
        for block in tool_use_blocks:
            result = _execute_lookup(toolkit, block.name)
            tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(result)})
        messages.append({"role": "user", "content": tool_results})

    return _not_found_result()


def answer_patient_question_and_log(
    client: anthropic.Anthropic,
    db,
    patient_id: str,
    question: str,
    version: int | None = None,
    model: str = DEFAULT_MODEL,
) -> dict:
    """Same as answer_patient_question(), plus an audit_log row recording that a question was
    asked and which model answered it -- never the question text itself (data minimization, per
    the user's explicit instruction)."""
    try:
        result = answer_patient_question(client, db, patient_id, question, version=version, model=model)
    except UngroundedAnswerError:
        log_audit_event(
            pipeline_stage="patient_qa",
            action="answer_patient_question_rejected_ungrounded_answer",
            patient_id=patient_id,
            source_file=None,
            pipeline_version=model,
            db=db,
        )
        return _not_found_result()

    log_audit_event(
        pipeline_stage="patient_qa",
        action="answer_patient_question",
        patient_id=patient_id,
        source_file=None,
        pipeline_version=model,
        db=db,
    )
    return result
