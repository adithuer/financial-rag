"""company_metrics

Revision ID: 143a8d2ba4c1
Revises: 3d43a45223ab
Create Date: 2026-12-12 09:41:19.183241

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "143a8d2ba4c1"
down_revision: str | Sequence[str] | None = "3d43a45223ab"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "company_metrics",
        sa.Column("metric", sa.Text(), nullable=False),
        sa.Column("fiscal_year", sa.Integer(), nullable=False),
        sa.Column("company_id", sa.BigInteger(), nullable=False),
        sa.Column("value", sa.Numeric(), nullable=False),
        sa.Column("unit", sa.Text(), nullable=False),
        sa.Column("method", sa.Text(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(
            ["company_id"],
            ["companies.id"],
            name=op.f("fk_company_metrics_company_id_companies"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name=op.f("fk_company_metrics_document_id_documents"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "metric", "fiscal_year", "company_id", name=op.f("pk_company_metrics")
        ),
    )
    op.create_index(
        op.f("ix_company_metrics_company_id"),
        "company_metrics",
        ["company_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_company_metrics_document_id"),
        "company_metrics",
        ["document_id"],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f("ix_company_metrics_document_id"), table_name="company_metrics")
    op.drop_index(op.f("ix_company_metrics_company_id"), table_name="company_metrics")
    op.drop_table("company_metrics")
