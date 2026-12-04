"""chunks company_id and searchable_has_embedding

Revision ID: 69cc0044830e
Revises: d5aa5445887e
Create Date: 2026-12-04 10:10:52.180065

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "69cc0044830e"
down_revision: str | Sequence[str] | None = "d5aa5445887e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("chunks", sa.Column("company_id", sa.BigInteger(), nullable=True))
    op.create_index(
        op.f("ix_chunks_company_id"), "chunks", ["company_id"], unique=False
    )
    op.create_foreign_key(
        op.f("fk_chunks_company_id_companies"),
        "chunks",
        "companies",
        ["company_id"],
        ["id"],
    )
    # Written by hand: autogenerate doesn't detect CHECK constraints. Nothing
    # writes chunks before step 15, so no row can fail it.
    op.create_check_constraint(
        "searchable_has_embedding",
        "chunks",
        "embedding IS NOT NULL OR NOT searchable",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        op.f("ck_chunks_searchable_has_embedding"), "chunks", type_="check"
    )
    op.drop_constraint(
        op.f("fk_chunks_company_id_companies"), "chunks", type_="foreignkey"
    )
    op.drop_index(op.f("ix_chunks_company_id"), table_name="chunks")
    op.drop_column("chunks", "company_id")
