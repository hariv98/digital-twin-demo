"""Flags structural gaps in a patient's extracted clinical record -- detection only, never
imputation. `imputed` is always `False` here: this module never fills in a missing value, it
only reports that something expected wasn't found, so a reader of this flag always knows exactly
how much (or how little) real data a twin's EMR domain is actually built from.

Deliberately not fed to the fusion layer's prompt (src/fusion_layer/formatting.py reads only
`DigitalTwin.emr_summary`, never these flags, and `DigitalTwin.emr_missing_data` is a separate
column entirely -- see src/digital_twin/models.py) -- a missing-data finding is an operational/
governance signal about this twin's own data completeness, not clinical evidence to reason over.
"""

from src.emr_pipeline.models import ClinicalEvent, ClinicalNote

_EVENT_TYPE_LABELS = (("diagnosis", "diagnosis"), ("medication", "medication"), ("symptom", "symptom"))


def detect_missing_emr_data(timeline: list[ClinicalEvent], notes: list[ClinicalNote]) -> dict:
    """{"missing": [...], "flagged": bool, "imputed": False}. Flags: no events of a given
    type extracted at all (diagnosis/medication/symptom), and no free-text clinical notes found
    (this patient's bundle had no DocumentReference-derived or C-CDA-merged text)."""
    missing: list[str] = []

    for event_type, label in _EVENT_TYPE_LABELS:
        if not any(event.event_type == event_type for event in timeline):
            missing.append(f"no {label} events extracted")

    if not notes:
        missing.append("no free-text clinical notes found")

    return {"missing": missing, "flagged": bool(missing), "imputed": False}
