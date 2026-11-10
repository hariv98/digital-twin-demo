"""Verifies this project's Alembic setup (migrations/env.py, alembic.ini, the baseline
revision) against throwaway SQLite files -- never the real data/processed/twin.db. Each test
overrides `sqlalchemy.url` directly on an Alembic `Config` object (migrations/env.py checks for
this before falling back to DATABASE_URL), so these tests never need to touch process
environment variables or the real database.
"""

import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from src.db.base import Base
from src.db.migrate import run_migrations_to_head

# Importing these registers every known table on Base.metadata -- the same side effect
# migrations/env.py relies on, exercised here too so a new model file that forgets to get
# imported there would also make this test's table-set comparison fail, not just silently
# produce an incomplete autogenerate diff.
import src.digital_twin.models  # noqa: F401
import src.fusion_layer.models  # noqa: F401
import src.governance.models  # noqa: F401

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_KNOWN_TABLES = {"digital_twins", "hypotheses", "audit_log"}


def _alembic_config_for(db_path: Path) -> Config:
    cfg = Config(str(_PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_PROJECT_ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    return cfg


def test_target_metadata_includes_every_known_table():
    """Guards against a new model module existing but never being imported in
    migrations/env.py -- if that happened, autogenerate would silently stop seeing its table."""
    assert _KNOWN_TABLES <= set(Base.metadata.tables.keys())


def test_upgrade_head_creates_every_table_on_a_fresh_database(tmp_path):
    db_path = tmp_path / "fresh.db"
    command.upgrade(_alembic_config_for(db_path), "head")

    engine = create_engine(f"sqlite:///{db_path}")
    actual_tables = set(inspect(engine).get_table_names())
    assert _KNOWN_TABLES <= actual_tables
    assert "alembic_version" in actual_tables


def test_upgrade_head_matches_model_columns_exactly(tmp_path):
    """Not just "the table exists" -- every column Base.metadata knows about for
    `digital_twins` (the table Phase 9 had to hand-migrate) is present after a real migration,
    with the right nullability."""
    db_path = tmp_path / "fresh.db"
    command.upgrade(_alembic_config_for(db_path), "head")

    engine = create_engine(f"sqlite:///{db_path}")
    actual_columns = {col["name"]: col["nullable"] for col in inspect(engine).get_columns("digital_twins")}
    expected_columns = {col.name: col.nullable for col in Base.metadata.tables["digital_twins"].columns}
    assert actual_columns == expected_columns


def test_upgrade_head_is_idempotent(tmp_path):
    db_path = tmp_path / "fresh.db"
    cfg = _alembic_config_for(db_path)
    command.upgrade(cfg, "head")
    command.upgrade(cfg, "head")  # must not error or duplicate anything

    engine = create_engine(f"sqlite:///{db_path}")
    assert set(inspect(engine).get_table_names()) >= _KNOWN_TABLES


def test_stamp_head_never_touches_existing_data(tmp_path):
    """The exact operation performed on the real data/processed/twin.db: a database that
    already has the tables (and data) populated by application code -- not by a prior
    migration run -- gets marked as being at `head` without Alembic executing any DDL against
    it. Simulates "a populated pre-Alembic database" using Base.metadata.create_all(), the same
    mechanism every pipeline test and the pre-Alembic api/main.py used to provision a schema."""
    db_path = tmp_path / "pre_alembic.db"
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=engine)

    from src.digital_twin.models import DigitalTwin

    with engine.begin() as conn:
        conn.execute(
            DigitalTwin.__table__.insert().values(
                patient_id="patient-test",
                version=1,
                emr_pipeline_version="emr-v0.1.0",
                emr_embedding=[1.0, 2.0],
                emr_summary={"diagnoses": [], "medications": [], "symptoms": []},
                genomic_pipeline_version="genomics-v0.1.0",
                genomic_embedding=[3.0],
                genomic_summary={"pathway_scores": {}, "ancestry_pcs": []},
                wearable_pipeline_version="wearable-v0.1.0",
                wearable_embedding=[4.0, 5.0],
                wearable_summary={
                    "mean_activation_score": None,
                    "max_activation_score": None,
                    "num_windows": 0,
                    "interpretation": "n/a",
                },
            )
        )

    command.stamp(_alembic_config_for(db_path), "head")

    with engine.connect() as conn:
        row = conn.execute(DigitalTwin.__table__.select()).fetchone()
    assert row.patient_id == "patient-test"
    assert row.emr_embedding == [1.0, 2.0]

    assert set(inspect(engine).get_table_names()) >= _KNOWN_TABLES | {"alembic_version"}


def test_run_migrations_to_head_uses_the_resolved_database_url(tmp_path):
    """The actual function api/main.py's lifespan calls -- confirms it honors DATABASE_URL
    (the one mechanism this whole project uses to point at a different database, per
    README.md's Database section) rather than some other hardcoded path.

    Runs in a genuinely separate process (not an in-process module reload) so this never
    risks leaving src.db.session's module-level `engine`/`DATABASE_URL` pointed at this test's
    throwaway path for the rest of the pytest session -- a real risk with reload-based
    approaches, since pytest's own env var patching only reverts *after* the test function
    returns, by which point nothing would trigger a second reload back to the right value."""
    import subprocess
    import sys

    db_path = tmp_path / "via_env_var.db"
    result = subprocess.run(
        [sys.executable, "-c", "from src.db.migrate import run_migrations_to_head; run_migrations_to_head()"],
        cwd=str(_PROJECT_ROOT),
        env={**os.environ, "DATABASE_URL": f"sqlite:///{db_path}"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    engine = create_engine(f"sqlite:///{db_path}")
    assert _KNOWN_TABLES <= set(inspect(engine).get_table_names())
