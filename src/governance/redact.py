"""Redacts PHI-adjacent content from values before they ever leave this system through a read
endpoint -- specifically Synthea's own EMR bundle filename convention
("{given}_{family}_{patientId}.json"), which embeds a patient's given/family name directly in
the filename despite every *structured* field already being de-identified upstream
(src/emr_pipeline/deidentify.py). Found while adding the query/trace layer's audit-log read
endpoints (Phase 13): `audit_log.source_file` has always faithfully recorded the real path a
pipeline ran against (Phase 6), but nothing read that column back out through the running
application until this phase's endpoints did.

Rewriting what Phase 1/6 logs into `source_file` would touch existing pipeline logic for no
benefit and would retroactively alter already-logged real audit history -- this module instead
redacts only at the point a value is about to be served, the same "stored" vs. "safe to show"
boundary src/governance/phi_check.py already draws.
"""

import os
import re

_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)


def redact_source_file(source_file: str | None) -> str | None:
    """If `source_file`'s basename embeds a UUID, keeps only the UUID onward (plus extension) --
    the same value this project already intentionally surfaces elsewhere as a domain's
    `source_id` (see DigitalTwin.emr_source_id) -- dropping whatever name-bearing prefix Synthea
    put before it. A `source_file` with no UUID in its basename (genomics'/wearable's own
    filenames, which don't embed a real name, or a non-path value) passes through unchanged."""
    if not source_file:
        return source_file

    directory, basename = os.path.split(source_file)
    match = _UUID_RE.search(basename)
    if match is None:
        return source_file

    redacted_basename = basename[match.start() :]
    return os.path.join(directory, redacted_basename) if directory else redacted_basename
