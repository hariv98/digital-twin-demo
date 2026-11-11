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
from src.emr_pipeline.fhir_loader import discover_patient_bundles, load_patient_bundle
from src.governance.identity_mapping import record_identity_mapping

MAPPED_BY = "scripts/seed_identity_mappings.py"
MAPPING_METHOD = "demo-convention"

WEARABLE_SUBJECT_IDS = ["S1", "S2", "S3", "S4", "S5"]
GENOMIC_SAMPLE_IDS = ["HG00096", "HG00097", "HG00099", "HG00100", "HG00101"]


def main() -> None:
    emr_patient_ids = [
        load_patient_bundle(p, "emr-v0.1.0").patient_id for p in discover_patient_bundles("data/raw/emr")
    ]

    db = SessionLocal()
    try:
        for i, (emr_id, wearable_id, genomic_id) in enumerate(
            zip(emr_patient_ids, WEARABLE_SUBJECT_IDS, GENOMIC_SAMPLE_IDS)
        ):
            patient_id = f"patient-{i + 1}"
            mapping = record_identity_mapping(
                db,
                patient_id=patient_id,
                emr_patient_id=emr_id,
                wearable_subject_id=wearable_id,
                genomic_sample_id=genomic_id,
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
