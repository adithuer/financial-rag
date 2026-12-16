"""Parser: how it sets up Docling, and how it saves and reuses Docling's output.

A fake converter stands in for Docling, so no models are loaded.
"""

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import RapidOcrOptions
from docling_core.types.doc import DoclingDocument
from docling_docs import add_table, new_document

from financial_rag.ingestion.parsing.parser import Parser, to_parsed_document

PDF = b"%PDF-1.7 not a real PDF: the converter is a fake"
SAVED = hashlib.sha256(PDF).hexdigest() + ".json.gz"


def a_document() -> DoclingDocument:
    doc = new_document(pages=1)
    # A caption pulled into the table: what is saved is Docling's document,
    # before to_parsed_document moves the caption out.
    add_table(doc, 1, [["", "2024"], ["Kasse", "100"]], caption_above="in CHF")
    return doc


class FakeConverter:
    def __init__(self, doc: DoclingDocument | None) -> None:
        self.doc = doc
        self.calls = 0

    def convert(self, source: Any) -> SimpleNamespace:
        if self.doc is None:
            raise AssertionError("converted although the output was saved")
        self.calls += 1
        return SimpleNamespace(document=self.doc)


def parser(parsed_root: Path, converter: FakeConverter, ocr: bool = False) -> Parser:
    parser = Parser(Path("models"), parsed_root, ocr=ocr)
    parser.converter = converter  # type: ignore[assignment]
    return parser


def test_models_come_from_the_given_folder_and_ocr_is_off(tmp_path: Path) -> None:
    parser = Parser(tmp_path, tmp_path / "parsed")

    options = parser.converter.format_to_options[InputFormat.PDF].pipeline_options
    assert options.artifacts_path == tmp_path
    assert options.do_ocr is False


def test_ocr_reads_broken_pages_with_models_from_the_given_folder(
    tmp_path: Path,
) -> None:
    parser = Parser(tmp_path, tmp_path / "parsed", ocr=True)

    options = parser.converter.format_to_options[InputFormat.PDF].pipeline_options
    assert options.artifacts_path == tmp_path
    assert options.do_ocr is True
    ocr = options.ocr_options
    assert isinstance(ocr, RapidOcrOptions)
    assert ocr.replace_broken_text_layer is True
    assert ocr.backend == "torch"
    # No path of its own, so Docling looks in artifacts_path.
    assert ocr.det_model_path is None
    assert ocr.rec_model_path is None
    assert ocr.rec_keys_path is None
    assert ocr.cls_model_path is None


def test_output_with_ocr_is_saved_and_reused_under_its_own_name(
    tmp_path: Path,
) -> None:
    without = parser(tmp_path, FakeConverter(a_document())).parse(PDF)

    # Output without OCR is there, but the OCR parser converts the PDF itself.
    converter = FakeConverter(a_document())
    with_ocr = parser(tmp_path, converter, ocr=True).parse(PDF)
    again = parser(tmp_path, FakeConverter(None), ocr=True).parse(PDF)

    assert converter.calls == 1
    assert with_ocr == again == without
    ocr_saved = SAVED.removesuffix(".json.gz") + ".ocr.json.gz"
    assert sorted(path.name for path in tmp_path.iterdir()) == [SAVED, ocr_saved]


def test_loading_models_from_a_missing_folder_fails(tmp_path: Path) -> None:
    parser = Parser(tmp_path / "no-models", tmp_path / "parsed")

    with pytest.raises(RuntimeError, match="no-models"):
        parser.load_models()


def test_first_parse_converts_and_saves_one_file(tmp_path: Path) -> None:
    converter = FakeConverter(a_document())

    parsed = parser(tmp_path, converter).parse(PDF)

    assert converter.calls == 1
    assert parsed == to_parsed_document(a_document())
    # Named after the bytes' SHA-256; no temporary file left behind.
    assert [path.name for path in tmp_path.iterdir()] == [SAVED]


def test_saved_output_is_used_instead_of_converting_again(tmp_path: Path) -> None:
    first = parser(tmp_path, FakeConverter(a_document())).parse(PDF)

    # A new Parser, as after a worker restart; its converter must not run.
    second = parser(tmp_path, FakeConverter(None)).parse(PDF)

    assert second == first


def test_two_jobs_can_save_the_same_pdf_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replace = Path.replace
    second = FakeConverter(a_document())

    def second_job_first(temporary: Path, target: Path) -> Path:
        # The second job runs between the first one's write and its rename.
        monkeypatch.setattr(Path, "replace", replace)
        parser(tmp_path, second).parse(PDF)
        return replace(temporary, target)

    monkeypatch.setattr(Path, "replace", second_job_first)
    parser(tmp_path, FakeConverter(a_document())).parse(PDF)

    assert second.calls == 1
    assert [path.name for path in tmp_path.iterdir()] == [SAVED]


def test_missing_folders_are_created(tmp_path: Path) -> None:
    parsed_root = tmp_path / "data" / "parsed"

    parser(parsed_root, FakeConverter(a_document())).parse(PDF)

    assert (parsed_root / SAVED).is_file()
