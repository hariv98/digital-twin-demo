"""Read-only, single-patient-scoped lookups for the patient Q&A feature (reasoning.py's Claude
tool-use loop) -- the "structured read-only lookups on this patient's stored records" the
feature is built on.

`PatientToolkit` is constructed once per question, closed over exactly one `patient_id`
(and `version`, defaulting to that patient's current twin). There is no parameter anywhere in
this module a tool call could use to ask about a different patient -- this is the actual
mechanism behind "answers must not include other patients' data": it is not a prompt
instruction Claude could ignore, it is that these functions are structurally incapable of
returning anyone else's data.

Each lookup returns a list of evidence records, each carrying a stable `evidence_id` --
reasoning.py's citation whitelist is built from exactly the evidence_ids a toolkit instance has
handed back over the course of one conversation (see `PatientToolkit.surfaced_evidence`).
"""

from sqlalchemy.orm import Session

from src.digital_twin.clinical_evidence import get_clinical_events, get_clinical_notes
from src.digital_twin.retrieval import DOMAINS, get_twin, get_twin_domain
from src.digital_twin.models import ClinicalEventRecord, ClinicalNoteRecord


def _event_evidence(event: ClinicalEventRecord) -> dict:
    return {
        "evidence_id": f"clinical_event:{event.id}",
        "domain": "emr",
        "record_type": event.event_type,
        "text": event.text,
        "date": event.event_date,
        "age_at_event_years": event.age_at_event_years,
        "source": event.source,
        "resource_id": event.resource_id,
    }


def _note_evidence(note: ClinicalNoteRecord) -> dict:
    return {
        "evidence_id": f"clinical_note:{note.id}",
        "domain": "emr",
        "record_type": "note_excerpt",
        "text": note.excerpt,
        "date": note.note_date,
        "age_at_event_years": note.age_at_note_years,
        "resource_id": note.resource_id,
    }


class PatientToolkit:
    """One instance per question. `surfaced_evidence` accumulates every evidence record this
    instance has returned to a caller (a tool call) over its lifetime, keyed by `evidence_id` --
    the whitelist a final answer's citations get checked against."""

    def __init__(self, db: Session, patient_id: str, version: int | None = None):
        self.db = db
        self.patient_id = patient_id
        self.version = version
        self.surfaced_evidence: dict[str, dict] = {}

    def _remember(self, records: list[dict]) -> list[dict]:
        for record in records:
            self.surfaced_evidence[record["evidence_id"]] = record
        return records

    def get_conditions(self) -> list[dict]:
        """Structured (FHIR-coded) diagnosis events only -- note-derived diagnosis matches use
        nlp_extraction.py's "first significant word" heuristic, which occasionally produces a
        generic non-clinical word ("history", "social") instead of an actual diagnosis (see
        that module's own docstring, and src/emr_pipeline/summary.py's identical filter for the
        plain-language summary card). Harmless diluted into an embedding mean-pool; actively
        misleading as a citable "condition" here -- found the hard way running
        scripts/run_patient_qa_question_sweep.py against the real data for the first time:
        before this filter, this tool call alone returned 752 "conditions" for one real patient
        (vs. 43 once filtered), and Claude correctly judged a wall of noise like that didn't
        clearly answer the question rather than confidently (and wrongly) citing garbage."""
        events = get_clinical_events(self.db, self.patient_id, self.version)
        return self._remember(
            [_event_evidence(e) for e in events if e.event_type == "diagnosis" and e.source == "structured"]
        )

    def get_medications(self) -> list[dict]:
        """Structured-only, same rationale as get_conditions() above."""
        events = get_clinical_events(self.db, self.patient_id, self.version)
        return self._remember(
            [_event_evidence(e) for e in events if e.event_type == "medication" and e.source == "structured"]
        )

    def get_symptoms(self) -> list[dict]:
        events = get_clinical_events(self.db, self.patient_id, self.version)
        return self._remember([_event_evidence(e) for e in events if e.event_type == "symptom"])

    def get_labs(self) -> list[dict]:
        events = get_clinical_events(self.db, self.patient_id, self.version)
        return self._remember([_event_evidence(e) for e in events if e.event_type == "lab"])

    def get_notes(self) -> list[dict]:
        notes = get_clinical_notes(self.db, self.patient_id, self.version)
        return self._remember([_note_evidence(n) for n in notes])

    def get_demographics(self) -> list[dict]:
        """Sex and current_age_years only -- never a date of birth, which is never persisted
        anywhere in this project (see src/emr_pipeline/demographics_summary.py)."""
        twin = get_twin(self.db, self.patient_id, self.version)
        if twin is None or not twin.demographics:
            return []
        record = {
            "evidence_id": f"demographics:{self.patient_id}:v{twin.version}",
            "domain": "emr",
            "record_type": "demographics",
            "sex": twin.demographics.get("sex"),
            "current_age_years": twin.demographics.get("current_age_years"),
        }
        return self._remember([record])

    def _domain_summary_evidence(self, domain: str) -> list[dict]:
        result = get_twin_domain(self.db, self.patient_id, domain, self.version)
        if result is None:
            return []
        record = {
            "evidence_id": f"{domain}_summary:{self.patient_id}:v{result['version']}",
            "domain": domain,
            "record_type": "summary",
            "summary": result["summary"],
            "missing_data": result["missing_data"],
        }
        return self._remember([record])

    def get_wearable_summary(self) -> list[dict]:
        return self._domain_summary_evidence("wearable")

    def get_genomic_summary(self) -> list[dict]:
        return self._domain_summary_evidence("genomic")

    def get_data_quality_flags(self) -> list[dict]:
        """Every domain's missing-data flags that are actually set -- a domain with no flags
        (or no twin at all) contributes nothing."""
        records = []
        for domain in DOMAINS:
            result = get_twin_domain(self.db, self.patient_id, domain, self.version)
            if result is None or not result["missing_data"] or not result["missing_data"].get("flagged"):
                continue
            records.append(
                {
                    "evidence_id": f"missing_data:{domain}:{self.patient_id}:v{result['version']}",
                    "domain": domain,
                    "record_type": "data_quality_flag",
                    "missing_data": result["missing_data"],
                }
            )
        return self._remember(records)


LOOKUP_METHODS: dict[str, str] = {
    "get_demographics": "This patient's sex and current approximate age (never a date of birth).",
    "get_conditions": "Every diagnosed condition in this patient's EMR record.",
    "get_medications": "Every medication this patient has been prescribed.",
    "get_symptoms": "Every symptom recorded for this patient.",
    "get_labs": "Every lab/observation result recorded for this patient.",
    "get_notes": "De-identified excerpts from this patient's clinical notes.",
    "get_wearable_summary": "This patient's wearable-derived stress/activity summary (not a pain measure).",
    "get_genomic_summary": "This patient's genomic pathway summary.",
    "get_data_quality_flags": "Known gaps in this patient's own recorded data, per domain.",
}
