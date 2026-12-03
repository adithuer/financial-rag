"""documents title and report year, company aliases

Revision ID: 66e21fb81394
Revises: 8b24d15e1f92
Create Date: 2026-12-03 19:30:23.453713

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "66e21fb81394"
down_revision: str | Sequence[str] | None = "8b24d15e1f92"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "company_aliases",
        sa.Column("company_id", sa.BigInteger(), nullable=False),
        sa.Column("alias", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["company_id"],
            ["companies.id"],
            name=op.f("fk_company_aliases_company_id_companies"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("company_id", "alias", name=op.f("pk_company_aliases")),
    )
    op.create_unique_constraint(op.f("uq_companies_name"), "companies", ["name"])
    # Keep any aliases already stored; an array may repeat one.
    op.execute(
        "INSERT INTO company_aliases (company_id, alias)"
        " SELECT DISTINCT companies.id, aliases.alias"
        " FROM companies, unnest(companies.aliases) AS aliases(alias)"
    )
    op.drop_column("companies", "aliases")
    op.add_column("documents", sa.Column("title", sa.Text(), nullable=True))
    op.add_column("documents", sa.Column("report_year", sa.Integer(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("documents", "report_year")
    op.drop_column("documents", "title")
    op.add_column(
        "companies",
        sa.Column(
            "aliases",
            postgresql.ARRAY(sa.TEXT()),
            server_default=sa.text("'{}'::text[]"),
            autoincrement=False,
            nullable=False,
        ),
    )
    op.execute(
        "UPDATE companies SET aliases = grouped.aliases"
        " FROM (SELECT company_id, array_agg(alias ORDER BY alias) AS aliases"
        " FROM company_aliases GROUP BY company_id) AS grouped"
        " WHERE companies.id = grouped.company_id"
    )
    op.drop_constraint(op.f("uq_companies_name"), "companies", type_="unique")
    op.drop_table("company_aliases")
