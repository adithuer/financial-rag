"""documents file size and mtime

Revision ID: 9edd180f91ef
Revises: 9741276a2159
Create Date: 2026-11-18 14:07:27.176099

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "9edd180f91ef"
down_revision: str | Sequence[str] | None = "9741276a2159"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # NOT NULL without a default: fine while the table is still empty, as no
    # importer has written to it yet.
    op.add_column("documents", sa.Column("file_size", sa.BigInteger(), nullable=False))
    op.add_column(
        "documents", sa.Column("file_mtime", sa.DateTime(timezone=True), nullable=False)
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("documents", "file_mtime")
    op.drop_column("documents", "file_size")
