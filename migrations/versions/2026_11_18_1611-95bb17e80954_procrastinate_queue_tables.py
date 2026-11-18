"""procrastinate queue tables

Revision ID: 95bb17e80954
Revises: 9edd180f91ef
Create Date: 2026-11-18 16:11:14.026099

"""

from collections.abc import Sequence
from pathlib import Path

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "95bb17e80954"
down_revision: str | Sequence[str] | None = "9edd180f91ef"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# A fixed copy of Procrastinate 3.11.0's schema.sql, not the installed package's
# file: a migration must create the same schema every time it runs. Newer
# versions bring SQL migrations of their own, which need a new Alembic
# migration; tests/unit/test_migrate.py fails until one exists.
SCHEMA_FILE = Path(__file__).parents[1] / "sql" / "procrastinate_3.11.0_schema.sql"

# Everything schema.sql creates. Indexes and triggers go with their tables.
TABLES = [
    "procrastinate_events",
    "procrastinate_periodic_defers",
    "procrastinate_jobs",
    "procrastinate_workers",
]
FUNCTIONS = [
    "procrastinate_defer_jobs_v1",
    "procrastinate_defer_periodic_job_v2",
    "procrastinate_fetch_job_v2",
    "procrastinate_finish_job_v1",
    "procrastinate_cancel_job_v1",
    "procrastinate_retry_job_v1",
    "procrastinate_retry_job_v2",
    "procrastinate_notify_queue_job_inserted_v1",
    "procrastinate_notify_queue_abort_job_v1",
    "procrastinate_trigger_function_status_events_insert_v1",
    "procrastinate_trigger_function_status_events_update_v1",
    "procrastinate_trigger_function_scheduled_events_v1",
    "procrastinate_trigger_abort_requested_events_procedure_v1",
    "procrastinate_unlink_periodic_defers_v1",
    "procrastinate_register_worker_v1",
    "procrastinate_unregister_worker_v1",
    "procrastinate_update_heartbeat_v1",
    "procrastinate_prune_stalled_workers_v1",
]
TYPES = [
    "procrastinate_job_to_defer_v1",
    "procrastinate_job_event_type",
    "procrastinate_job_status",
]


def upgrade() -> None:
    """Upgrade schema."""
    # Without parameters, psycopg runs the file as one script, and the % in
    # its RAISE messages is not read as a placeholder.
    op.get_bind().execution_options(no_parameters=True).exec_driver_sql(
        SCHEMA_FILE.read_text(encoding="utf-8")
    )


def downgrade() -> None:
    """Downgrade schema."""
    # Functions first, as some return table rows. CASCADE only takes the
    # triggers that call them; tests/integration/test_schema.py checks that
    # nothing else is left.
    op.execute(f"DROP FUNCTION {', '.join(FUNCTIONS)} CASCADE")
    op.execute(f"DROP TABLE {', '.join(TABLES)}")
    op.execute(f"DROP TYPE {', '.join(TYPES)}")
