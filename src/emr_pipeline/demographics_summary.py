"""Derives a small, explicitly non-identifying demographic summary (age in years, sex) from a
patient's raw Patient resource -- computed once, at de-identification time, while `birthDate`
is still available, so only the *derived* age ever gets persisted and `birthDate` itself never
does. This is the Safe-Harbor-consistent distinction: age in years is a permitted demographic
(for ages under 90); a full date of birth is not, which is exactly why Phase 1's
`scrub_demographics()` drops `birthDate` outright rather than keeping it around for later math.

Callers must compute every age they need *before* `birthDate` goes out of scope (see
`src/emr_pipeline/pipeline.py`, which reads it from the raw, pre-scrub record and never stores
it on any object that gets returned or persisted).
"""

from datetime import date


def _parse_date(value: str | None) -> date | None:
    """FHIR date/dateTime values can be as short as "YYYY" or a full
    "YYYY-MM-DDTHH:MM:SS+ZZ:ZZ" -- takes just the calendar date portion, defaulting an absent
    month/day to January 1st (a slight under/over-count of at most ~11 months for those rare
    partial dates, acceptable for an approximate age display). Returns None for anything that
    doesn't parse, rather than raising -- age display degrades to "unknown", not an error."""
    if not value:
        return None
    value = value.split("T")[0]
    parts = value.split("-")
    try:
        year = int(parts[0])
        month = int(parts[1]) if len(parts) > 1 else 1
        day = int(parts[2]) if len(parts) > 2 else 1
        return date(year, month, day)
    except (ValueError, IndexError):
        return None


def age_in_years(birth_date: str | None, as_of: str | None) -> int | None:
    """Whole years between `birth_date` and `as_of` (both FHIR date/dateTime strings), or None
    if either doesn't parse or `as_of` is before `birth_date`."""
    birth = _parse_date(birth_date)
    reference = _parse_date(as_of)
    if birth is None or reference is None:
        return None
    years = reference.year - birth.year - ((reference.month, reference.day) < (birth.month, birth.day))
    return years if years >= 0 else None


_BIRTHSEX_EXTENSION_URL = "http://hl7.org/fhir/us/core/StructureDefinition/us-core-birthsex"


def extract_sex(demographics: dict) -> str | None:
    """Prefers the US Core `birthsex` extension (clinically specific) over the general FHIR
    `gender` field; falls back to `gender` if birthsex isn't present. Neither field is PHI --
    both already survive `scrub_demographics()` unchanged -- so this can run on already
    de-identified demographics, unlike `age_in_years()`, which needs the raw, pre-scrub
    `birthDate`."""
    for extension in demographics.get("extension", []):
        if extension.get("url") == _BIRTHSEX_EXTENSION_URL and extension.get("valueCode"):
            return extension["valueCode"]
    return demographics.get("gender")
