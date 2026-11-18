"""documents error

Revision ID: 8b24d15e1f92
Revises: 95bb17e80954
Create Date: 2026-11-18 22:17:00.172398

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "8b24d15e1f92"
down_revision: str | Sequence[str] | None = "95bb17e80954"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("documents", sa.Column("error", sa.Text(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("documents", "error")
