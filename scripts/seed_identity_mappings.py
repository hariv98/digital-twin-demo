"""Persists this project's current patient_id<->EMR/wearable/genomic source-ID pairing into the
`identity_mappings` table (src/governance/models.py), replacing the ad hoc positional list that
used to live only as copy-pasted ID arrays scattered across one-off backfill scripts and
tests/test_digital_twin_orchestrate.py's module constants -- exactly the five-fixes identity-
mapping request's "replace the ad hoc positional list" part.

IMPORTANT: this records mapping_method="demo-convention" for every row. That label means
exactly what src.governance.identity_mapping.DEMO_CONVENTION_DISCLAIMER says: the EMR, wearable,
and genomics source datasets are three independent public datasets with disjoint, unrelated
real patient identities. This script does NOT create, generate, or claim any genuinely linked
data -- it only writes down, in one persisted and audit-logged place, the same arbitrary
positional pairing this project has used since Phase 4 (this project's explicit choice per the
user: persist the current pairing, do not generate linked synthetic data).

Run manually from the project root, with the project's .venv active:
    python scripts/seed_identity_mappings.py
"""

import sys
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.db.session import SessionLocal
from src.digital_twin.demo_pairing import MAPPING_METHOD, build_demo_pairing
from src.governance.identity_mapping import record_identity_mapping

MAPPED_BY = "scripts/seed_identity_mappings.py"


def main() -> None:
    # Pairs by position over whatever is on disk (data/raw/emr, data/raw/wearable,
    # data/raw/genomics) -- for the original 5-patient data this reproduces exactly the
    # previously hard-coded S1..S5 / HG00096,HG00097,HG00099,HG00100,HG00101 lists.
    pairing = build_demo_pairing()
    if not pairing.mappings:
        raise SystemExit(f"Nothing to pair -- source IDs found per domain: {pairing.source_counts}")

    db = SessionLocal()
    try:
        for entry in pairing.mappings:
            mapping = record_identity_mapping(
                db,
                patient_id=entry["patient_id"],
                emr_patient_id=entry["emr_patient_id"],
                wearable_subject_id=entry["wearable_subject_id"],
                genomic_sample_id=entry["genomic_sample_id"],
                mapping_method=MAPPING_METHOD,
                mapped_by=MAPPED_BY,
            )
            print(
                f"{mapping.patient_id}: emr={mapping.emr_patient_id} wearable={mapping.wearable_subject_id} "
                f"genomic={mapping.genomic_sample_id} method={mapping.mapping_method!r} "
                f"mapped_at={mapping.mapped_at.isoformat()}"
            )
    finally:
        db.close()


if __name__ == "__main__":
    main()
