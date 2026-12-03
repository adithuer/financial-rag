"""drop companies name trigram index

Revision ID: 4380bd8ee710
Revises: 66e21fb81394
Create Date: 2026-12-03 21:08:00.394626

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "4380bd8ee710"
down_revision: str | Sequence[str] | None = "66e21fb81394"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # The company lookup looks for names inside a question, which this index
    # can't serve; pg_trgm itself stays for word_similarity.
    op.drop_index(
        op.f("ix_companies_name_trgm"),
        table_name="companies",
        postgresql_ops={"name": "gin_trgm_ops"},
        postgresql_using="gin",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.create_index(
        op.f("ix_companies_name_trgm"),
        "companies",
        ["name"],
        unique=False,
        postgresql_ops={"name": "gin_trgm_ops"},
        postgresql_using="gin",
    )
