"""Gap-injection demo: runs each pipeline's own missing-data detector
(src/{emr,genomics,wearable}_pipeline/missing_data.py) against a deliberately corrupted *copy*
of one real patient's/subject's/sample's fixture data, to show each detector actually fires on
a real gap -- never against data/raw/ or data/processed/twin.db directly. Every pipeline run
here works from its own throwaway temporary copy and its own isolated in-memory database
session (never `db=None`, which would otherwise fall back to the real database -- see
src.governance.audit.log_audit_event's own docstring), so nothing this script does ever touches
real project data.

Writes its result to data/processed/simulated_gap_demo.json (gitignored) with a top-level
"label": "SIMULATED GAPS - demo only" -- the API's GET /demo/simulated-gaps endpoint and the
Streamlit UI's "Simulated Gaps Demo" tab both carry that label forward unmistakably, so this can
never be confused with a real patient's missing-data flag.

Run manually from the project root, with the project's .venv active:
    python scripts/run_simulated_gap_demo.py
"""

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    # Run directly (not via `python -m`) -- the script's own directory, not the project root,
    # would otherwise be the only thing on sys.path, and every `from src...` import below
    # would fail with "No module named 'src'".
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.base import Base
from src.emr_pipeline.fhir_loader import discover_patient_bundles
from src.emr_pipeline.pipeline import run_emr_pipeline_for_patient
from src.genomics_pipeline.pipeline import run_genomics_pipeline
from src.genomics_pipeline.vcf_loader import discover_vcf
from src.wearable_pipeline.pipeline import run_wearable_pipeline
from src.wearable_pipeline.signal_loader import discover_sessions

LABEL = "SIMULATED GAPS - demo only"
OUTPUT_PATH = Path("data/processed/simulated_gap_demo.json")


def _isolated_db():
    """A fresh in-memory SQLite session, isolated from the project's real
    data/processed/twin.db -- never pass db=None to a pipeline function here, since that falls
    back to logging audit rows into the real database."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine)()


def _demo_emr_gap(tmp_dir: Path) -> dict:
    """Copies one real EMR bundle, strips every Condition (diagnosis) and DocumentReference
    (free-text note) entry from the copy, and runs the real EMR pipeline against it (no
    notes_dir, so the C-CDA merge can't re-add notes either) -- confirms the detector flags both
    "no diagnosis events extracted" and "no free-text clinical notes found"."""
    real_bundle_path = discover_patient_bundles("data/raw/emr")[0]
    bundle = json.loads(real_bundle_path.read_text())
    bundle["entry"] = [
        entry
        for entry in bundle["entry"]
        if entry.get("resource", {}).get("resourceType") not in ("Condition", "DocumentReference")
    ]
    copy_path = tmp_dir / "emr" / real_bundle_path.name
    copy_path.parent.mkdir(parents=True, exist_ok=True)
    copy_path.write_text(json.dumps(bundle))

    db = _isolated_db()
    result = run_emr_pipeline_for_patient(copy_path, notes_dir=None, db=db)
    db.close()

    return {
        "missing_data": result["missing_data"],
        "injected_gap": "Condition and DocumentReference entries removed from a copy of one real EMR bundle",
    }


def _demo_wearable_gap(tmp_dir: Path) -> dict:
    """Copies one real subject's entire wearable folder, then deletes one of its session
    subfolders outright, and runs the real wearable pipeline (epochs kept low -- detection
    doesn't depend on how well the model trained, only that the pipeline ran, same convention
    tests/test_governance.py already uses) against a raw_dir containing only that one, now-
    incomplete subject -- confirms the detector flags the missing session."""
    real_raw_dir = Path("data/raw/wearable")
    subject = "S1"
    real_subject_dir = real_raw_dir / subject
    copy_subject_dir = tmp_dir / "wearable" / subject
    shutil.copytree(real_subject_dir, copy_subject_dir)

    sessions_present = discover_sessions(copy_subject_dir)
    removed_session = sessions_present[0]
    shutil.rmtree(copy_subject_dir / removed_session)

    db = _isolated_db()
    profiles = run_wearable_pipeline(str(tmp_dir / "wearable"), epochs=5, seed=0, db=db)
    db.close()
    profile = next(p for p in profiles if p.patient_id == subject)

    return {
        "missing_data": profile.missing_data,
        "injected_gap": f"{subject}'s {removed_session!r} session folder removed from a copy",
    }


def _demo_genomics_gap(tmp_dir: Path) -> dict:
    """Copies the real VCF (decompressed if needed) and corrupts one sample's genotype call on
    the first variant to "./." (a missing call, the same shape vcf_loader.py already represents
    as NaN -- see its own docstring) -- confirms the detector flags the missing genotype call
    for that sample."""
    real_vcf_path = discover_vcf("data/raw/genomics")
    text = real_vcf_path.read_text() if real_vcf_path.suffix != ".gz" else _read_gzip_text(real_vcf_path)

    lines = text.splitlines()
    header_idx = next(i for i, line in enumerate(lines) if line.startswith("#CHROM"))
    samples = lines[header_idx].split("\t")[9:]
    target_sample = samples[0]
    target_col = 9  # first sample column, right after the 9 fixed VCF columns

    first_data_idx = header_idx + 1
    fields = lines[first_data_idx].split("\t")
    fields[target_col] = "./."
    lines[first_data_idx] = "\t".join(fields)

    copy_dir = tmp_dir / "genomics"
    copy_dir.mkdir(parents=True, exist_ok=True)
    copy_vcf_path = copy_dir / "demo_copy.vcf"
    copy_vcf_path.write_text("\n".join(lines) + "\n")

    db = _isolated_db()
    profiles = run_genomics_pipeline(
        raw_dir=str(copy_dir), work_dir=str(tmp_dir / "genomics_work"), db=db
    )
    db.close()
    profile = next(p for p in profiles if p.patient_id == target_sample)

    return {
        "missing_data": profile.missing_data,
        "injected_gap": f"sample {target_sample!r}'s first variant genotype call set to './.' in a copy of the real VCF",
    }


def _read_gzip_text(path: Path) -> str:
    import gzip

    with gzip.open(path, "rt") as f:
        return f.read()


def run_simulated_gap_demo(tmp_dir: Path) -> dict:
    """Runs all three domains' gap-injection demos against the given scratch directory
    (caller-managed -- a temp dir that gets cleaned up afterward) and returns the combined,
    clearly-labeled result."""
    return {
        "label": LABEL,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "domains": {
            "emr": _demo_emr_gap(tmp_dir),
            "wearable": _demo_wearable_gap(tmp_dir),
            "genomic": _demo_genomics_gap(tmp_dir),
        },
    }


def main() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        result = run_simulated_gap_demo(Path(tmp))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2))

    print(f"{LABEL}\nWrote {OUTPUT_PATH}")
    for domain, demo in result["domains"].items():
        print(f"\n{domain}: {demo['injected_gap']}")
        print(f"  flagged={demo['missing_data']['flagged']} missing={demo['missing_data']['missing']}")


if __name__ == "__main__":
    main()
