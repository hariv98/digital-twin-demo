"""Alembic environment. Deliberately does NOT import src.db.session's already-constructed
`engine` singleton -- it resolves its own connection from the same `DATABASE_URL` constant
instead, so:
  - the normal CLI path (`alembic upgrade head` with no override) connects to exactly whatever
    DATABASE_URL the shell environment resolves to, matching the running app with zero extra
    config, the same "one env var, no code changes" convention used everywhere else in this
    project (see README.md's Database section)
  - a Python-driven caller (tests; api/main.py's own startup, see below) can still override the
    target DB explicitly via `alembic_cfg.set_main_option("sqlalchemy.url", ...)` without needing
    to mutate the process's environment variables first
"""

from logging.config import fileConfig
from pathlib import Path

from sqlalchemy import engine_from_config, pool

from alembic import context

# Makes `import src...` resolve regardless of the working directory `alembic` is invoked from
# (mirrors PYTHONPATH=/app in docker/Dockerfile for the same reason).
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.db.base import Base  # noqa: E402
from src.db.session import DATABASE_URL  # noqa: E402

# Imported for their side effect of registering every table on Base.metadata -- autogenerate
# (and the fresh-DB `upgrade head` path) only sees tables whose model module has been imported.
import src.digital_twin.models  # noqa: E402,F401
import src.fusion_layer.models  # noqa: E402,F401
import src.governance.models  # noqa: E402,F401

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _resolve_url() -> str:
    # An explicit override set directly on the Config object (as tests do) wins; otherwise fall
    # back to the project's own DATABASE_URL resolution (src/db/session.py).
    return config.get_main_option("sqlalchemy.url") or DATABASE_URL


def run_migrations_offline() -> None:
    url = _resolve_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    url = _resolve_url()
    # SQLite's connect_args mirror src/db/session.py's own engine construction exactly (the
    # `check_same_thread` flag it needs for multi-threaded use); nothing else about this engine
    # needs to match the app's engine instance -- Alembic always manages its own connection,
    # the same URL is what actually matters for pointing both at the same database.
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    connectable = engine_from_config(
        {"sqlalchemy.url": url},
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        connect_args=connect_args,
    )

    with connectable.connect() as connection:
        # render_as_batch: SQLite can't ALTER a table directly (no ADD/DROP COLUMN, no
        # constraint changes) -- Alembic's batch mode works around this by rebuilding the
        # table under the hood (copy to a temp table with the new schema, copy rows, swap).
        # This is the actual mechanism that fixes the Phase 9 problem (DigitalTwin's summary
        # columns needed a manual drop-and-recreate because nothing could ALTER a populated
        # SQLite table) -- harmless, and unnecessary, on Postgres, hence gating it on dialect.
        is_sqlite = connectable.dialect.name == "sqlite"
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=is_sqlite,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
