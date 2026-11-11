"""Read access to stored digital twins (architecture doc Section 4) -- the full,
concatenated per-patient state, or just one domain's slice of it. No reasoning or
transformation happens here either: this only selects and reshapes already-stored rows.
"""

from sqlalchemy.orm import Session

from src.digital_twin.models import DigitalTwin

DOMAINS = ("emr", "genomic", "wearable")


def list_patient_ids(db: Session) -> list[str]:
    """Every patient_id with at least one stored digital twin, sorted -- used by the API's
    /patients endpoint (api/main.py) so the demo UI can populate its patient picker from
    whatever's actually in the database rather than a hardcoded list."""
    rows = db.query(DigitalTwin.patient_id).distinct().order_by(DigitalTwin.patient_id).all()
    return [row[0] for row in rows]


def get_twin(db: Session, patient_id: str, version: int | None = None) -> DigitalTwin | None:
    """The full twin record for a patient: the latest version by default, or a specific
    `version` if given. None if no twin has been assembled for this patient (and version,
    if given)."""
    query = db.query(DigitalTwin).filter(DigitalTwin.patient_id == patient_id)
    if version is not None:
        return query.filter(DigitalTwin.version == version).first()
    return query.order_by(DigitalTwin.version.desc()).first()


def get_twin_domain(db: Session, patient_id: str, domain: str, version: int | None = None) -> dict | None:
    """Just one domain's slice of a patient's twin -- its embedding, labeled clinical summary,
    pipeline_version, source_id (the raw EMR/genomics/wearable source-dataset ID this domain's
    data actually came from, if recorded -- see DigitalTwin.{domain}_source_id's own docstring;
    None for a twin assembled before that column existed, or assembled without one), and
    missing_data (that domain's own missing-data detector output, see
    src/{emr,genomics,wearable}_pipeline/missing_data.py; None under the same conditions as
    source_id), nothing from the other two domains. `domain` is one of DOMAINS ("emr",
    "genomic", "wearable"). None if no matching twin exists."""
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain {domain!r}, expected one of {DOMAINS}")

    twin = get_twin(db, patient_id, version)
    if twin is None:
        return None

    return {
        "patient_id": twin.patient_id,
        "version": twin.version,
        "domain": domain,
        "pipeline_version": getattr(twin, f"{domain}_pipeline_version"),
        "embedding": getattr(twin, f"{domain}_embedding"),
        "summary": getattr(twin, f"{domain}_summary") or {},
        "source_id": getattr(twin, f"{domain}_source_id"),
        "missing_data": getattr(twin, f"{domain}_missing_data"),
    }


# Deliberately a narrow, explicit whitelist of (domain, field) combinations rather than an
# arbitrary-key search over whatever happens to be in a *_summary dict -- a generic query
# language over stored JSON blobs is a different, much bigger thing than "let a user retrieve
# a patient's EMR/genomic/wearable details," and every field here is one this project's own
# summary.py modules already produce, so searching never opens a new data path or surfaces
# anything that wasn't already traceable through get_twin_domain().
SEARCHABLE_STRING_LIST_FIELDS = {
    "emr": {"diagnoses", "medications", "symptoms"},
}
SEARCHABLE_STRING_SCALAR_FIELDS = {
    "wearable": {"interpretation"},
}
SEARCHABLE_NUMERIC_SCALAR_FIELDS = {
    "wearable": {"mean_activation_score", "max_activation_score", "num_windows"},
}
# genomic's pathway_scores is a {pathway_name: score} dict, not a flat field -- searching it
# needs a `key` (which pathway) on top of domain/field, so it's modeled separately rather than
# forced into the same shape as the flat fields above.
SEARCHABLE_KEYED_NUMERIC_FIELDS = {
    "genomic": {"pathway_scores"},
}


def _matches_string(value: str, contains: str | None, equals: str | None) -> bool:
    if contains is not None and contains.lower() not in value.lower():
        return False
    if equals is not None and value != equals:
        return False
    return True


def _as_float(value: str | float, domain: str, field: str) -> float:
    """`equals` arrives as a plain string at the API boundary (query params are always
    strings), unlike `min_value`/`max_value`, which FastAPI's own `float | None` type
    annotation already coerces before search_twins() is ever called -- this is the one
    remaining place a numeric-field search needs to parse a string itself."""
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{domain}.{field} is numeric -- `equals` must be a number, got {value!r}") from None


def _matches_numeric(
    value: float, equals: str | float | None, min_value: float | None, max_value: float | None, domain: str, field: str
) -> bool:
    if equals is not None and value != _as_float(equals, domain, field):
        return False
    if min_value is not None and value < min_value:
        return False
    if max_value is not None and value > max_value:
        return False
    return True


def search_twins(
    db: Session,
    domain: str,
    field: str,
    contains: str | None = None,
    equals: str | float | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
    key: str | None = None,
) -> list[dict]:
    """Searches the *latest* version of every stored twin for one whitelisted (domain, field)
    combination (see the SEARCHABLE_* constants above for the full list). Returns
    [{"patient_id", "version", "matched_value"}, ...] -- just enough to say which patients
    matched and what the matching value was; a caller wanting the rest of that domain's data
    follows up with get_twin_domain(), the same traceability path every other result in this
    system already goes through.

    Raises ValueError for an unrecognized (domain, field) pair, for a query with no operator
    given at all, or for an operator that doesn't fit the field's type (e.g. `min`/`max` against
    a string-list field, or `contains` against a numeric one) -- these are caller mistakes worth
    surfacing clearly rather than silently matching nothing.
    """
    if contains is None and equals is None and min_value is None and max_value is None:
        raise ValueError("At least one of contains/equals/min_value/max_value must be given")

    matches = []

    if domain in SEARCHABLE_STRING_LIST_FIELDS and field in SEARCHABLE_STRING_LIST_FIELDS[domain]:
        if min_value is not None or max_value is not None:
            raise ValueError(f"{domain}.{field} is a text field -- use contains/equals, not min_value/max_value")
        for patient_id in list_patient_ids(db):
            twin = get_twin(db, patient_id)
            for value in (getattr(twin, f"{domain}_summary") or {}).get(field, []):
                if _matches_string(value, contains, equals):
                    matches.append({"patient_id": patient_id, "version": twin.version, "matched_value": value})

    elif domain in SEARCHABLE_STRING_SCALAR_FIELDS and field in SEARCHABLE_STRING_SCALAR_FIELDS[domain]:
        if min_value is not None or max_value is not None:
            raise ValueError(f"{domain}.{field} is a text field -- use contains/equals, not min_value/max_value")
        for patient_id in list_patient_ids(db):
            twin = get_twin(db, patient_id)
            value = (getattr(twin, f"{domain}_summary") or {}).get(field)
            if value is not None and _matches_string(value, contains, equals):
                matches.append({"patient_id": patient_id, "version": twin.version, "matched_value": value})

    elif domain in SEARCHABLE_NUMERIC_SCALAR_FIELDS and field in SEARCHABLE_NUMERIC_SCALAR_FIELDS[domain]:
        if contains is not None:
            raise ValueError(f"{domain}.{field} is a numeric field -- use equals/min_value/max_value, not contains")
        for patient_id in list_patient_ids(db):
            twin = get_twin(db, patient_id)
            value = (getattr(twin, f"{domain}_summary") or {}).get(field)
            if value is not None and _matches_numeric(value, equals, min_value, max_value, domain, field):
                matches.append({"patient_id": patient_id, "version": twin.version, "matched_value": value})

    elif domain in SEARCHABLE_KEYED_NUMERIC_FIELDS and field in SEARCHABLE_KEYED_NUMERIC_FIELDS[domain]:
        if contains is not None:
            raise ValueError(f"{domain}.{field} is a numeric field -- use equals/min_value/max_value, not contains")
        if not key:
            raise ValueError(f"{domain}.{field} requires `key` (e.g. a pathway name) to search by")
        for patient_id in list_patient_ids(db):
            twin = get_twin(db, patient_id)
            value = (getattr(twin, f"{domain}_summary") or {}).get(field, {}).get(key)
            if value is not None and _matches_numeric(value, equals, min_value, max_value, domain, field):
                matches.append({"patient_id": patient_id, "version": twin.version, "matched_value": value})

    else:
        all_fields = {
            d: sorted(fields)
            for group in (
                SEARCHABLE_STRING_LIST_FIELDS,
                SEARCHABLE_STRING_SCALAR_FIELDS,
                SEARCHABLE_NUMERIC_SCALAR_FIELDS,
                SEARCHABLE_KEYED_NUMERIC_FIELDS,
            )
            for d, fields in group.items()
        }
        raise ValueError(f"Unknown (domain, field) combination {(domain, field)!r}; searchable fields: {all_fields}")

    return matches
