"""Tests for the demo-convention pairing (src/digital_twin/demo_pairing.py), the wearable
subject natural sort it depends on, and scripts/rebuild_demo_db.py's safety checks. All fast:
nothing here runs a real ML pipeline."""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.digital_twin.demo_pairing import build_demo_pairing, pair_source_ids
from src.wearable_pipeline.signal_loader import discover_subjects

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The pairing that was hard-coded in scripts/seed_identity_mappings.py before this change --
# discovery-based pairing must reproduce it exactly for the original 5-patient data.
_ORIGINAL_WEARABLE_IDS = ["S1", "S2", "S3", "S4", "S5"]
_ORIGINAL_GENOMIC_IDS = ["HG00096", "HG00097", "HG00099", "HG00100", "HG00101"]


def _make_subject_dirs(root: Path, names: list[str]) -> Path:
    for name in names:
        (root / name).mkdir(parents=True)
    (root / ".gitkeep").touch()  # a stray file must not count as a subject
    return root


def _load_rebuild_script():
    spec = importlib.util.spec_from_file_location("rebuild_demo_db", _PROJECT_ROOT / "scripts" / "rebuild_demo_db.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_discover_subjects_sorts_numerically_not_alphabetically(tmp_path):
    _make_subject_dirs(tmp_path, ["S10", "S2", "S1", "S11", "S9"])
    assert discover_subjects(tmp_path) == ["S1", "S2", "S9", "S10", "S11"]


def test_pair_source_ids_pairs_by_position_and_caps_at_shortest_domain():
    pairing = pair_source_ids(["e1", "e2", "e3"], ["S1", "S2"], ["g1", "g2", "g3", "g4"])
    assert pairing.mappings == [
        {"patient_id": "patient-1", "emr_patient_id": "e1", "wearable_subject_id": "S1", "genomic_sample_id": "g1"},
        {"patient_id": "patient-2", "emr_patient_id": "e2", "wearable_subject_id": "S2", "genomic_sample_id": "g2"},
    ]
    assert pairing.source_counts == {"emr": 3, "wearable": 2, "genomic": 4}
    assert pairing.unpaired == {"emr": ["e3"], "wearable": [], "genomic": ["g3", "g4"]}


def test_pair_source_ids_n_patients_cap_and_validation():
    assert len(pair_source_ids(["e1", "e2"], ["S1", "S2"], ["g1", "g2"], n_patients=1).mappings) == 1
    with pytest.raises(ValueError, match="only 2 can be paired"):
        pair_source_ids(["e1", "e2"], ["S1", "S2"], ["g1", "g2"], n_patients=3)
    with pytest.raises(ValueError, match=">= 1"):
        pair_source_ids(["e1"], ["S1"], ["g1"], n_patients=0)


def test_build_demo_pairing_reproduces_original_hardcoded_pairing(tmp_path):
    """Against the real committed EMR bundles and VCF, plus stand-in S1..S5 folders."""
    wearable_dir = _make_subject_dirs(tmp_path / "wearable", _ORIGINAL_WEARABLE_IDS)
    pairing = build_demo_pairing(wearable_raw_dir=str(wearable_dir))
    assert [m["patient_id"] for m in pairing.mappings] == [f"patient-{i}" for i in range(1, 6)]
    assert [m["wearable_subject_id"] for m in pairing.mappings] == _ORIGINAL_WEARABLE_IDS
    assert [m["genomic_sample_id"] for m in pairing.mappings] == _ORIGINAL_GENOMIC_IDS


def test_build_demo_pairing_past_nine_subjects_keeps_numeric_order(tmp_path):
    """The bug this guards against: with plain string sorting, S10 would pair with the second
    EMR patient. Uses synthetic ID lists for the other two domains."""
    wearable_ids = discover_subjects(_make_subject_dirs(tmp_path, [f"S{i}" for i in range(1, 13)]))
    pairing = pair_source_ids([f"e{i}" for i in range(1, 13)], wearable_ids, [f"g{i}" for i in range(1, 13)])
    by_patient = {m["patient_id"]: m["wearable_subject_id"] for m in pairing.mappings}
    assert by_patient["patient-2"] == "S2"
    assert by_patient["patient-10"] == "S10"


def test_build_demo_pairing_missing_wearable_dir_yields_empty_pairing(tmp_path):
    pairing = build_demo_pairing(wearable_raw_dir=str(tmp_path / "does-not-exist"))
    assert pairing.mappings == []
    assert pairing.source_counts["wearable"] == 0
    assert pairing.source_counts["emr"] == 5


def test_rebuild_script_dry_run_reports_missing_wearable_data(tmp_path, monkeypatch, capsys):
    script = _load_rebuild_script()
    monkeypatch.setattr(script, "WEARABLE_RAW_DIR", str(tmp_path / "empty"))
    assert script.main(["--dry-run"]) == 1
    out = capsys.readouterr().out
    assert "No wearable subject folders found" in out


def test_rebuild_script_refuses_populated_database_without_append(monkeypatch, capsys):
    """Must stop before writing anything if twins already exist and --append wasn't passed."""
    script = _load_rebuild_script()
    monkeypatch.setattr(
        script,
        "build_demo_pairing",
        lambda *a, **k: pair_source_ids(["e1"], ["S1"], ["g1"]),
    )
    monkeypatch.setattr(script, "preflight_problems", lambda pairing: [])
    monkeypatch.setattr(script, "SessionLocal", MagicMock())
    monkeypatch.setattr("src.db.migrate.run_migrations_to_head", lambda: None)
    monkeypatch.setattr("src.digital_twin.retrieval.list_patient_ids", lambda db: ["patient-1"])

    def _must_not_write(*args, **kwargs):
        raise AssertionError("wrote to a populated database without --append")

    monkeypatch.setattr("src.governance.identity_mapping.record_identity_mapping", _must_not_write)
    monkeypatch.setattr("src.digital_twin.orchestrate.orchestrate_twins_for_cohort", _must_not_write)

    assert script.main([]) == 1
    assert "already has twins" in capsys.readouterr().out
