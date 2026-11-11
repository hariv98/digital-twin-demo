"""Flags structural gaps in a subject's wearable data -- detection only, never imputation.
`imputed` is always `False`: a flagged session's windows still come from whatever real signal
was actually recorded (or from the documented onset/resolution fallback, Phase 2's own design --
see segmentation.py), never a filled-in or synthesized value.

Deliberately not fed to the fusion layer's prompt -- see src/emr_pipeline/missing_data.py's
module docstring for the same boundary, which applies identically here.
"""

from src.wearable_pipeline.models import WearableProfile
from src.wearable_pipeline.signal_loader import SESSION_NAMES


def detect_missing_wearable_data(profile: WearableProfile, sessions_found: list[str]) -> dict:
    """{"missing": [...], "flagged": bool, "imputed": False}. Flags: an entire expected session
    (Final/Midterm 1/Midterm 2) not found for this subject at all; no event windows produced for
    this subject at all; and, per session actually present, no tagged button-press events found
    (tags.csv empty) -- already a documented, expected condition for most "Final" sessions (see
    segmentation.py), surfaced here as an explicit per-patient flag rather than left as general
    project-level prose."""
    missing: list[str] = []

    missing_sessions = sorted(set(SESSION_NAMES) - set(sessions_found))
    if missing_sessions:
        missing.append(f"missing session(s): {', '.join(missing_sessions)}")

    if not profile.windows:
        missing.append("no event windows produced")
        return {"missing": missing, "flagged": bool(missing), "imputed": False}

    sessions_present = sorted({window.session for window in profile.windows})
    for session in sessions_present:
        session_windows = [w for w in profile.windows if w.session == session]
        if not any(w.window_type == "tagged" for w in session_windows):
            missing.append(f"{session}: no tagged events (tags.csv empty), used onset/resolution fallback")

    return {"missing": missing, "flagged": bool(missing), "imputed": False}
