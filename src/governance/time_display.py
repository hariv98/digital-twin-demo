"""Timestamp display helpers -- Safe-Harbor-style date handling (architecture doc Section 7
governance concern): HIPAA's Safe Harbor de-identification method treats precise dates tied to
a specific person as a re-identification risk (it's why Safe Harbor requires generalizing most
date elements). This project's own audit/traceability purpose cuts the other way -- a governance
audit log that lost precision would defeat its own point -- so the resolution used here is: keep
storing and returning the exact, unambiguous UTC timestamp (needed for genuine provenance), but
compute a relative ("2 months ago") rendering alongside it for anything shown to a person, rather
than making exact-date display the default. Both ride along on every timestamp this project
surfaces; a UI or API consumer chooses which one to show.

`to_utc_aware()` exists because of a real, verified gap: every timestamp this project writes uses
`datetime.now(timezone.utc)` (confirmed by grep -- `digital_twin/models.py`, `fusion_layer/
models.py`, `governance/models.py` all do this and nothing else writes a timestamp column), but
SQLite has no native datetime type and silently drops the tzinfo marker on round-trip -- a value
read back from the database is a naive datetime that happens to be UTC, with nothing in the
value itself saying so. Serializing that naive value directly would make every timestamp this
API returns ambiguous about timezone, even though the underlying data never was.
"""

import os
from datetime import datetime, timezone

# Controls how clinical event dates (not the audit/traceability timestamps relative_time()
# already handles above) are shown to a person-facing viewer: "relative" (default) shows
# "age N (about M years ago)", never a real calendar date; "absolute" opts into showing the
# real date too -- acceptable only because every date in this demo is Synthea-synthetic, not a
# real person's real history. Read once at import time via an env var, the same convention as
# DATABASE_URL/API_BASE_URL elsewhere in this project.
DISPLAY_DATES = os.environ.get("DISPLAY_DATES", "relative")

_MINUTE = 60
_HOUR = 60 * _MINUTE
_DAY = 24 * _HOUR
_MONTH = 30 * _DAY  # approximate -- fine for "about how long ago", not a calendar calculation
_YEAR = 365 * _DAY


def to_utc_aware(dt: datetime) -> datetime:
    """Attaches an explicit UTC tzinfo marker to a naive datetime read back from the database.
    Safe here specifically because this project never writes a non-UTC timestamp (see module
    docstring) -- this is restoring a marker that was always true, not guessing one."""
    if dt.tzinfo is not None:
        return dt
    return dt.replace(tzinfo=timezone.utc)


def relative_time(dt: datetime, now: datetime | None = None) -> str:
    """"2 minutes ago" / "3 days ago" / "4 months ago" style rendering, computed fresh at call
    time against `now` (defaults to the real current UTC time) -- never stored, since "how long
    ago" is a property of (fixed timestamp, moment of viewing), not of the timestamp alone.

    `now` is an explicit parameter (not just `datetime.now()` called internally) specifically so
    tests can pass a fixed reference time rather than racing the real clock.
    """
    dt = to_utc_aware(dt)
    now = to_utc_aware(now) if now is not None else datetime.now(timezone.utc)

    delta_seconds = (now - dt).total_seconds()
    future = delta_seconds < 0
    delta_seconds = abs(delta_seconds)

    if delta_seconds < 10:
        return "just now"
    elif delta_seconds < _MINUTE:
        value, unit = int(delta_seconds), "second"
    elif delta_seconds < _HOUR:
        value, unit = int(delta_seconds / _MINUTE), "minute"
    elif delta_seconds < _DAY:
        value, unit = int(delta_seconds / _HOUR), "hour"
    elif delta_seconds < _MONTH:
        value, unit = int(delta_seconds / _DAY), "day"
    elif delta_seconds < _YEAR:
        value, unit = int(delta_seconds / _MONTH), "month"
    else:
        value, unit = int(delta_seconds / _YEAR), "year"

    unit_text = unit if value == 1 else f"{unit}s"
    return f"in {value} {unit_text}" if future else f"{value} {unit_text} ago"


def _parse_event_date(value: str) -> datetime | None:
    """Clinical event dates arrive as FHIR date/dateTime strings -- a bare "YYYY-MM-DD" or a
    full ISO 8601 datetime with an offset (e.g. "1994-06-26T08:23:13.791-04:00"). Python's
    datetime.fromisoformat() (3.11+) parses both forms directly. Returns None rather than
    raising for anything that doesn't parse, so a display helper degrades to "date unknown"
    instead of crashing on a malformed or missing value."""
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def format_event_date(event_date: str | None, age_at_event_years: int | None = None, now: datetime | None = None) -> str:
    """Formats a clinical event's date for a person-facing view, honoring `DISPLAY_DATES`:

    - "relative" (default): "age N (about M years ago)" -- never a real calendar date. Falls
      back to just "age N" if the date itself doesn't parse but an age is already known, or
      just the relative phrase if no age is available.
    - "absolute": the real calendar date (e.g. "2015-03-04") -- opt-in only, since every date
      in this project is Synthea-synthetic, never a real person's real history.

    "date unknown" if `event_date` is missing or unparseable and no age is available either.
    """
    parsed = _parse_event_date(event_date) if event_date else None

    if DISPLAY_DATES == "absolute":
        if parsed is not None:
            return parsed.date().isoformat()
        return "date unknown"

    relative = relative_time(parsed, now=now) if parsed is not None else None
    if age_at_event_years is not None and relative is not None:
        return f"age {age_at_event_years} ({relative})"
    if age_at_event_years is not None:
        return f"age {age_at_event_years}"
    return relative or "date unknown"
