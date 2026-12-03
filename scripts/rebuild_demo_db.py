"""Rebuilds the demo database (data/processed/twin.db, or whatever DATABASE_URL points at) from
the raw files under data/raw/, end to end, in one command. Before this script, the database
was built by hand from a Python shell (orchestrate_twins_for_cohort() with a hand-typed ID
list), so there was no reproducible way to recreate it.

Steps, in order:
  1. Pre-flight: checks every required input exists (EMR bundles, wearable subject folders,
     a VCF, the SnpEff GRCh37.75 database, the PLINK/SnpEff binaries) and reports everything
     missing at once, before any slow work starts.
  2. Pairing: pairs the three datasets by position (src/digital_twin/demo_pairing.py) --
     an arbitrary demo convention, NOT a claim these are the same real person.
  3. Migrations: brings the schema to Alembic head (same as API startup does).
  4. Identity mappings: records the pairing in `identity_mappings` (append-only, audit-logged).
  5. Twins: runs the EMR/wearable/genomics pipelines and stores one twin per patient, plus
     the persisted EMR evidence the Summary/Timeline/Ask tabs read.
  6. Hypotheses (ONLY with --with-hypotheses): calls the Claude API -- costs real money.

Slow: the EMR step runs Bio_ClinicalBERT on CPU, roughly minutes per patient.

Usage, from the project root:
    python scripts/rebuild_demo_db.py --dry-run            # checks + pairing only, writes nothing
    python scripts/rebuild_demo_db.py                      # full rebuild into an empty database
    python scripts/rebuild_demo_db.py --n-patients 3       # only the first 3 pairs
    python scripts/rebuild_demo_db.py --append             # add new twin versions to a populated DB
    python scripts/rebuild_demo_db.py --with-hypotheses    # also generate hypotheses (paid)
or in Docker:
    docker compose run --rm app python scripts/rebuild_demo_db.py --dry-run
"""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy.engine import make_url

from src.db.session import DATABASE_URL, SessionLocal
from src.digital_twin.demo_pairing import MAPPING_METHOD, DemoPairing, build_demo_pairing
from src.genomics_pipeline.config import SNPEFF_DATA_DIR, SNPEFF_GENOME_BUILD, resolve_plink, resolve_snpeff

MAPPED_BY = "scripts/rebuild_demo_db.py"

EMR_RAW_DIR = "data/raw/emr"
EMR_NOTES_DIR = "data/raw/emr_notes"
WEARABLE_RAW_DIR = "data/raw/wearable"
GENOMICS_RAW_DIR = "data/raw/genomics"


def preflight_problems(pairing: DemoPairing) -> list[str]:
    """Every missing input, as plain-language lines. Empty list means good to go."""
    problems = []
    counts = pairing.source_counts
    if counts["emr"] == 0:
        problems.append(f"No EMR bundles (*.json) found in {EMR_RAW_DIR}/")
    if counts["wearable"] == 0:
        problems.append(
            f"No wearable subject folders found in {WEARABLE_RAW_DIR}/ "
            "(expected S1/, S2/, ... from the Wearable Exam Stress Dataset)"
        )
    if counts["genomic"] == 0:
        problems.append(f"No VCF (*.vcf / *.vcf.gz) found in {GENOMICS_RAW_DIR}/")

    predictor = Path(SNPEFF_DATA_DIR) / SNPEFF_GENOME_BUILD / "snpEffectPredictor.bin"
    if not predictor.exists():
        problems.append(f"SnpEff database missing: {predictor} not found (see README 'Genomics data')")

    for name, resolve in (("PLINK", resolve_plink), ("SnpEff", resolve_snpeff)):
        try:
            resolve()
        except FileNotFoundError:
            problems.append(f"{name} binary not found (installed in the Docker image; run this via Docker)")
    return problems


def print_pairing(pairing: DemoPairing) -> None:
    print(f"Source IDs found: {pairing.source_counts}")
    print(f"Patients to build: {len(pairing.mappings)}  (mapping_method={MAPPING_METHOD!r})")
    for m in pairing.mappings:
        print(
            f"  {m['patient_id']:>11}: emr={m['emr_patient_id']} "
            f"wearable={m['wearable_subject_id']} genomic={m['genomic_sample_id']}"
        )
    leftovers = {domain: ids for domain, ids in pairing.unpaired.items() if ids}
    if leftovers:
        print(f"Not used (no partner in the other domains): {leftovers}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-patients", type=int, default=None, help="build only the first N pairs")
    parser.add_argument("--dry-run", action="store_true", help="run checks and print the pairing; write nothing")
    parser.add_argument(
        "--append", action="store_true", help="allow a database that already has twins (adds new versions)"
    )
    parser.add_argument(
        "--with-hypotheses", action="store_true", help="also generate fusion-layer hypotheses (calls Claude, PAID)"
    )
    parser.add_argument("--n-clusters", type=int, default=2, help="clusters for --with-hypotheses (default 2)")
    args = parser.parse_args(argv)

    print(f"Database: {make_url(DATABASE_URL).render_as_string(hide_password=True)}")
    try:
        pairing = build_demo_pairing(EMR_RAW_DIR, WEARABLE_RAW_DIR, GENOMICS_RAW_DIR, n_patients=args.n_patients)
    except ValueError as e:
        print(f"ERROR: {e}")
        return 2
    print_pairing(pairing)

    problems = preflight_problems(pairing)
    if problems:
        print("\nCannot rebuild -- missing inputs:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nPre-flight checks passed.")
    if args.dry_run:
        print("Dry run: nothing written.")
        return 0

    # Imported here so --dry-run stays fast (these pull in torch/transformers).
    from src.db.migrate import run_migrations_to_head
    from src.digital_twin.orchestrate import orchestrate_twins_for_cohort
    from src.digital_twin.retrieval import list_patient_ids
    from src.governance.identity_mapping import record_identity_mapping

    print("\n[1/4] Running migrations to head...")
    run_migrations_to_head()

    db = SessionLocal()
    try:
        existing = list_patient_ids(db)
        if existing and not args.append:
            print(
                f"ERROR: the database already has twins for {len(existing)} patient(s). Nothing was "
                "changed. Re-run with --append to add new twin versions alongside them, or point "
                "DATABASE_URL at an empty database."
            )
            return 1

        print("[2/4] Recording identity mappings...")
        for m in pairing.mappings:
            record_identity_mapping(
                db,
                patient_id=m["patient_id"],
                emr_patient_id=m["emr_patient_id"],
                wearable_subject_id=m["wearable_subject_id"],
                genomic_sample_id=m["genomic_sample_id"],
                mapping_method=MAPPING_METHOD,
                mapped_by=MAPPED_BY,
            )

        print(f"[3/4] Building {len(pairing.mappings)} twins (slow: EMR NLP runs on CPU)...")
        twins = orchestrate_twins_for_cohort(
            db,
            pairing.mappings,
            emr_raw_dir=EMR_RAW_DIR,
            emr_notes_dir=EMR_NOTES_DIR,
            wearable_raw_dir=WEARABLE_RAW_DIR,
            genomics_raw_dir=GENOMICS_RAW_DIR,
        )
        for twin in twins:
            print(f"  stored {twin.patient_id} v{twin.version}")

        if args.with_hypotheses:
            from src.fusion_layer.pipeline import run_fusion_layer_for_cohort
            from src.fusion_layer.reasoning import get_anthropic_client
            from src.fusion_layer.vector_store import get_chroma_client

            print(f"[4/4] Generating hypotheses via Claude ({args.n_clusters} clusters, PAID)...")
            hypotheses = run_fusion_layer_for_cohort(
                db, get_chroma_client(), get_anthropic_client(), twins, n_clusters=args.n_clusters
            )
            print(f"  stored {len(hypotheses)} hypotheses")
        else:
            print("[4/4] Skipped hypotheses (pass --with-hypotheses to generate them; calls Claude, paid).")
    finally:
        db.close()

    print("\nDone. Optional: python scripts/run_simulated_gap_demo.py for the Simulated Gaps tab.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
