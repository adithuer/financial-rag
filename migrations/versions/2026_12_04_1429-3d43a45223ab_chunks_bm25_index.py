"""chunks bm25 index

Revision ID: 3d43a45223ab
Revises: 69cc0044830e
Create Date: 2026-12-04 14:29:43.764746

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "3d43a45223ab"
down_revision: str | Sequence[str] | None = "69cc0044830e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # Autogenerate doesn't handle extensions. pg_textsearch must also be in
    # shared_preload_libraries (deploy/docker/postgres.Dockerfile).
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_textsearch")
    op.create_index(
        "ix_chunks_text_bm25",
        "chunks",
        ["text"],
        unique=False,
        postgresql_using="bm25",
        postgresql_with={"text_config": "english"},
        postgresql_where=sa.text("searchable"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        "ix_chunks_text_bm25",
        table_name="chunks",
        postgresql_using="bm25",
        postgresql_with={"text_config": "english"},
        postgresql_where=sa.text("searchable"),
    )
    op.execute("DROP EXTENSION IF EXISTS pg_textsearch")
