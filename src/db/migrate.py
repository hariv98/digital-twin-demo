"""Programmatic entry point for running this project's Alembic migrations -- used by
`api/main.py`'s startup (so the app's schema is always at `head` with zero manual setup step,
matching this project's existing "it just works" ergonomics) and available for a one-off CLI
call (`python -m src.db.migrate`) or a test that wants the same guarantee against a throwaway
database.

Deliberately replaces the earlier `Base.metadata.create_all(bind=engine)` call that used to run
here: `create_all()` only ever adds tables that don't exist yet and can never alter an existing
one, which is exactly the gap that forced Phase 9 to drop and recreate `digital_twins`/
`hypotheses` by hand instead of migrating them. Running real migrations here means any future
schema change applies correctly to an already-populated database too, no manual table surgery
needed -- see migrations/env.py's batch-mode note for how that actually works on SQLite.

Safe to call on a database already at `head` (e.g. the pre-populated demo database baked into
the Docker image, already stamped at this project's baseline revision) -- Alembic's `upgrade`
is a no-op in that case, same as it would be for any already-current database.
"""

from pathlib import Path

from alembic import command
from alembic.config import Config

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ALEMBIC_INI = _PROJECT_ROOT / "alembic.ini"


def run_migrations_to_head() -> None:
    alembic_cfg = Config(str(_ALEMBIC_INI))
    # Matches alembic.ini's own script_location (%(here)s/migrations, i.e. relative to
    # alembic.ini's own directory) -- set explicitly and absolutely here too so this still
    # resolves correctly regardless of the calling process's current working directory
    # (uvicorn's cwd inside Docker vs. a local dev shell vs. pytest's rootdir).
    alembic_cfg.set_main_option("script_location", str(_PROJECT_ROOT / "migrations"))
    command.upgrade(alembic_cfg, "head")


if __name__ == "__main__":
    run_migrations_to_head()
