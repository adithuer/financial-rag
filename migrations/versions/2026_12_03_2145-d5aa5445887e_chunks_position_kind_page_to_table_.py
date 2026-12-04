"""chunks position kind page_to table_index searchable

Revision ID: d5aa5445887e
Revises: 4380bd8ee710
Create Date: 2026-12-03 21:45:37.690792

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d5aa5445887e"
down_revision: str | Sequence[str] | None = "4380bd8ee710"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # No defaults: nothing writes chunks before step 15, so the table is empty,
    # and a table that isn't fails here instead of getting invented values.
    op.add_column("chunks", sa.Column("position", sa.Integer(), nullable=False))
    op.add_column("chunks", sa.Column("kind", sa.Text(), nullable=False))
    op.add_column("chunks", sa.Column("page_to", sa.Integer(), nullable=False))
    op.add_column("chunks", sa.Column("table_index", sa.Integer(), nullable=True))
    op.add_column("chunks", sa.Column("searchable", sa.Boolean(), nullable=False))
    # The unique index also serves lookups by document_id.
    op.drop_index(op.f("ix_chunks_document_id"), table_name="chunks")
    op.create_index(
        "ix_chunks_document_id_position",
        "chunks",
        ["document_id", "position"],
        unique=True,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_chunks_document_id_position", table_name="chunks")
    op.create_index(
        op.f("ix_chunks_document_id"), "chunks", ["document_id"], unique=False
    )
    op.drop_column("chunks", "searchable")
    op.drop_column("chunks", "table_index")
    op.drop_column("chunks", "page_to")
    op.drop_column("chunks", "kind")
    op.drop_column("chunks", "position")
