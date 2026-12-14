from sqlalchemy import Table

from financial_rag.db.models import Base

TABLES = Base.metadata.tables


def test_tables_exist() -> None:
    assert set(TABLES) == {
        "companies",
        "company_aliases",
        "documents",
        "doc_tables",
        "concepts",
        "facts",
        "concept_map",
        "chunks",
        "review_items",
        "request_log",
        "company_metrics",
    }


def test_every_foreign_key_is_indexed() -> None:
    """Each foreign key column leads some index, so joins and deletes stay fast."""
    for table in TABLES.values():
        leading = {next(iter(index.columns)).name for index in table.indexes}
        # The primary key has an index of its own.
        leading.add(next(iter(table.primary_key.columns)).name)
        for fk in table.foreign_keys:
            assert fk.parent.name in leading, f"{table.name}.{fk.parent.name}"


def test_facts_has_screening_index() -> None:
    columns = [
        [column.name for column in index.columns] for index in TABLES["facts"].indexes
    ]
    assert ["concept_id", "period_end"] in columns


def test_chunk_positions_are_unique_per_document() -> None:
    (index,) = [
        index
        for index in TABLES["chunks"].indexes
        if index.name == "ix_chunks_document_id_position"
    ]
    assert [column.name for column in index.columns] == ["document_id", "position"]
    assert index.unique


def ondelete(table: Table, column: str) -> str | None:
    (fk,) = table.columns[column].foreign_keys
    return fk.ondelete


def test_cascade_only_where_a_row_belongs_to_its_parent() -> None:
    assert ondelete(TABLES["doc_tables"], "document_id") == "CASCADE"
    assert ondelete(TABLES["facts"], "table_id") == "CASCADE"
    assert ondelete(TABLES["chunks"], "document_id") == "CASCADE"
    assert ondelete(TABLES["review_items"], "document_id") == "CASCADE"
    assert ondelete(TABLES["company_aliases"], "company_id") == "CASCADE"
    assert ondelete(TABLES["company_metrics"], "company_id") == "CASCADE"
    assert ondelete(TABLES["company_metrics"], "document_id") == "CASCADE"
    assert ondelete(TABLES["documents"], "company_id") is None
    assert ondelete(TABLES["chunks"], "company_id") is None
    assert ondelete(TABLES["facts"], "concept_id") is None
    assert ondelete(TABLES["concepts"], "parent_id") is None
    assert ondelete(TABLES["concept_map"], "concept_id") is None
