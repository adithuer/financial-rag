"""concept_map set_at

Revision ID: 9741276a2159
Revises: d95832eaf72c
Create Date: 2026-11-18 08:08:28.819943

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "9741276a2159"
down_revision: str | Sequence[str] | None = "d95832eaf72c"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # Existing rows get the time of the migration; the table is still empty.
    op.add_column(
        "concept_map",
        sa.Column(
            "set_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("concept_map", "set_at")
