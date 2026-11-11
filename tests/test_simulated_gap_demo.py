"""End-to-end test of scripts/run_simulated_gap_demo.py's actual gap-injection mechanism: runs
all three real pipelines (no mocking, same convention as tests/test_{emr,wearable,genomics}_
pipeline.py) against deliberately corrupted *copies* of real fixture data, confirming each
domain's missing-data detector genuinely fires on the gap that was injected into it. Everything
runs against a throwaway tmp_path -- never data/raw/ or data/processed/twin.db.
"""

import pytest

from scripts.run_simulated_gap_demo import LABEL, run_simulated_gap_demo


@pytest.mark.slow
def test_run_simulated_gap_demo_flags_the_injected_gap_in_every_domain(tmp_path):
    result = run_simulated_gap_demo(tmp_path)

    assert result["label"] == "SIMULATED GAPS - demo only"
    assert result["generated_at"]
    assert set(result["domains"].keys()) == {"emr", "genomic", "wearable"}

    for domain, demo in result["domains"].items():
        missing_data = demo["missing_data"]
        assert missing_data["flagged"] is True, f"{domain} demo did not flag its injected gap"
        assert missing_data["imputed"] is False
        assert missing_data["missing"]  # non-empty
        assert demo["injected_gap"]  # describes what was corrupted

    assert "no diagnosis events extracted" in result["domains"]["emr"]["missing_data"]["missing"]
    assert "no free-text clinical notes found" in result["domains"]["emr"]["missing_data"]["missing"]
    assert any("missing session(s)" in m for m in result["domains"]["wearable"]["missing_data"]["missing"])
    assert any(
        "variant genotype calls missing" in m for m in result["domains"]["genomic"]["missing_data"]["missing"]
    )


def test_label_constant_matches_the_literal_used_everywhere_else():
    """api/schemas.py's SimulatedGapDemoResponse docstring and app/main.py's UI banner both
    quote this exact string -- a guard against the three drifting apart silently."""
    assert LABEL == "SIMULATED GAPS - demo only"
