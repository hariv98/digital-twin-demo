import numpy as np
import pytest

from src.wearable_pipeline.missing_data import detect_missing_wearable_data
from src.wearable_pipeline.models import WearableProfile, WearableWindow
from src.wearable_pipeline.pipeline import run_wearable_pipeline
from src.wearable_pipeline.summary import summarize_wearable_profile

RAW_DIR = "data/raw/wearable"


@pytest.fixture(scope="module")
def profiles():
    return run_wearable_pipeline(raw_dir=RAW_DIR, epochs=150)


@pytest.mark.slow
def test_five_subjects_processed(profiles):
    assert len(profiles) == 5
    assert {p.patient_id for p in profiles} == {"S1", "S2", "S3", "S4", "S5"}


@pytest.mark.slow
@pytest.mark.parametrize("index", range(5))
def test_pipeline_runs_end_to_end_without_errors(profiles, index):
    profile = profiles[index]
    assert profile.patient_id
    assert profile.pipeline_version
    assert len(profile.windows) > 0
    assert profile.embedding.shape == (16,)


@pytest.mark.slow
@pytest.mark.parametrize("index", range(5))
def test_activation_score_is_valid_probability(profiles, index):
    profile = profiles[index]
    for window in profile.windows:
        assert window.activation_score is not None
        assert 0.0 <= window.activation_score <= 1.0


@pytest.mark.slow
@pytest.mark.parametrize("index", range(5))
def test_traceability_fields_present(profiles, index):
    profile = profiles[index]
    for window in profile.windows:
        assert window.patient_id == profile.patient_id
        assert window.pipeline_version == profile.pipeline_version


# ---------------------------------------------------------------------------
# summary.py -- the actual activation score and a plain-language interpretation, not just the
# opaque 16-dim hidden-state embedding
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("index", range(5))
def test_summarize_wearable_profile_matches_windows(profiles, index):
    profile = profiles[index]
    summary = summarize_wearable_profile(profile)

    assert set(summary.keys()) == {
        "mean_activation_score",
        "max_activation_score",
        "num_windows",
        "interpretation",
    }
    scores = [w.activation_score for w in profile.windows]
    assert summary["num_windows"] == len(scores)
    assert summary["mean_activation_score"] == pytest.approx(sum(scores) / len(scores))
    assert summary["max_activation_score"] == pytest.approx(max(scores))
    assert isinstance(summary["interpretation"], str) and summary["interpretation"]


@pytest.mark.parametrize(
    "mean_score,expected_interpretation",
    [(0.1, "low"), (0.5, "moderate"), (0.9, "high")],
)
def test_summarize_wearable_profile_interpretation_thresholds(mean_score, expected_interpretation):
    from src.wearable_pipeline.models import WearableProfile, WearableWindow

    window = WearableWindow(
        patient_id="p1",
        pipeline_version="v1",
        session="Final",
        window_type="onset",
        start_time=0.0,
        end_time=1.0,
        feature_sequence=None,
        activation_score=mean_score,
    )
    profile = WearableProfile(patient_id="p1", pipeline_version="v1", windows=[window], embedding=None)

    summary = summarize_wearable_profile(profile)
    assert expected_interpretation in summary["interpretation"]


# ---------------------------------------------------------------------------
# missing_data.py -- detection and flagging, never imputation (imputed is always False)
# ---------------------------------------------------------------------------


def _window(session: str, window_type: str) -> WearableWindow:
    return WearableWindow(
        patient_id="p1", pipeline_version="v1", session=session, window_type=window_type,
        start_time=0.0, end_time=1.0, feature_sequence=None, activation_score=0.5,
    )


def test_detect_missing_wearable_data_flags_missing_session_and_untagged_session():
    profile = WearableProfile(
        patient_id="p1", pipeline_version="v1",
        windows=[_window("Final", "onset"), _window("Final", "resolution")],
        embedding=np.zeros(16),
    )

    result = detect_missing_wearable_data(profile, sessions_found=["Final"])

    assert result["flagged"] is True
    assert result["imputed"] is False
    assert any("missing session(s): Midterm 1, Midterm 2" == m for m in result["missing"])
    assert any("Final: no tagged events" in m for m in result["missing"])


def test_detect_missing_wearable_data_flags_nothing_when_every_session_is_fully_tagged():
    windows = [_window(session, "tagged") for session in ("Final", "Midterm 1", "Midterm 2")]
    profile = WearableProfile(patient_id="p1", pipeline_version="v1", windows=windows, embedding=np.zeros(16))

    result = detect_missing_wearable_data(profile, sessions_found=["Final", "Midterm 1", "Midterm 2"])

    assert result == {"missing": [], "flagged": False, "imputed": False}


def test_detect_missing_wearable_data_flags_no_windows_at_all():
    profile = WearableProfile(patient_id="p1", pipeline_version="v1", windows=[], embedding=np.zeros(16))

    result = detect_missing_wearable_data(profile, sessions_found=[])

    assert result["flagged"] is True
    assert "no event windows produced" in result["missing"]


@pytest.mark.slow
@pytest.mark.parametrize("index", range(5))
def test_run_wearable_pipeline_sets_missing_data_on_every_profile(profiles, index):
    """End-to-end, real pipeline output: every profile carries a missing_data dict, always with
    imputed=False (detection/flagging only, this project never fills in a missing wearable
    value)."""
    missing_data = profiles[index].missing_data
    assert set(missing_data.keys()) == {"missing", "flagged", "imputed"}
    assert missing_data["imputed"] is False
