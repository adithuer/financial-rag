"""request_log answer details

Revision ID: 9a672c2fc1ed
Revises: 143a8d2ba4c1
Create Date: 2026-12-14 22:14:28.764216

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "9a672c2fc1ed"
down_revision: str | Sequence[str] | None = "143a8d2ba4c1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "request_log",
        sa.Column("companies", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    )
    op.add_column(
        "request_log",
        sa.Column("chunks", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    )
    op.add_column("request_log", sa.Column("reranker", sa.Boolean(), nullable=False))
    op.add_column("request_log", sa.Column("answer_kind", sa.Text(), nullable=False))
    op.add_column(
        "request_log",
        sa.Column("problems", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    )
    op.add_column("request_log", sa.Column("model", sa.Text(), nullable=False))
    op.add_column("request_log", sa.Column("llm_calls", sa.Integer(), nullable=False))
    op.add_column("request_log", sa.Column("input_tokens", sa.Integer(), nullable=True))
    op.add_column(
        "request_log", sa.Column("output_tokens", sa.Integer(), nullable=True)
    )
    op.add_column("request_log", sa.Column("duration_ms", sa.Integer(), nullable=False))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("request_log", "duration_ms")
    op.drop_column("request_log", "output_tokens")
    op.drop_column("request_log", "input_tokens")
    op.drop_column("request_log", "llm_calls")
    op.drop_column("request_log", "model")
    op.drop_column("request_log", "problems")
    op.drop_column("request_log", "answer_kind")
    op.drop_column("request_log", "reranker")
    op.drop_column("request_log", "chunks")
    op.drop_column("request_log", "companies")
