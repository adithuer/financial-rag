import gzip
import hashlib
import itertools
from importlib.resources import files
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc.base import BoundingBox
from docling_core.types.doc.common.content_layer import ContentLayer
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.items.node import DocItem
from docling_core.types.doc.items.table.table import TableItem
from docling_core.types.doc.items.table.table_data import TableCell
from docling_core.types.doc.items.text import TextItem
from docling_core.types.doc.labels import DocItemLabel

from financial_rag.ingestion.parsing.model import (
    Box,
    Cell,
    Page,
    ParsedDocument,
    Table,
    TextBlock,
)

# PaddleOCR-VL's allowed labels between two table parts, mapped to docling labels.
# (Paddle's "number", "seal", "header_image" and "footer_image" have no docling label.)
ALLOWED_AFTER_PREV = {DocItemLabel.PAGE_FOOTER, DocItemLabel.FOOTNOTE}
ALLOWED_BEFORE_CURR = {DocItemLabel.PAGE_HEADER}
MAX_HEADER_ROWS = 5


class Parser:
    def __init__(self, models: Path, parsed_root: Path, ocr: bool = False) -> None:
        """Load Docling's models from `models` (make models fills it), never online.

        Without OCR, the text comes from the PDF's text layer. With OCR, Docling
        also reads regions that have no PDF text, and whole pages whose text its
        check finds broken, with the models RapidOCR's package ships.
        Docling's output is saved in `parsed_root`, named after the PDF's hash;
        with OCR as <hash>.ocr.json.gz, so the two outputs never mix.
        """
        options = PdfPipelineOptions(artifacts_path=models, do_ocr=ocr)
        if ocr:
            options.ocr_options = _rapidocr_options()
        self.converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )
        self.parsed_root = parsed_root
        self.suffix = ".ocr.json.gz" if ocr else ".json.gz"

    def load_models(self) -> None:
        """Load the models now, not at the first PDF; fails if they are missing."""
        self.converter.initialize_pipeline(InputFormat.PDF)

    def parse(self, pdf: bytes) -> ParsedDocument:
        """Parse a PDF; Docling runs only if its output for these bytes isn't saved yet."""
        # Hashed here, so a saved file always belongs to the bytes its name says.
        sha256 = hashlib.sha256(pdf).hexdigest()
        saved = self.parsed_root / f"{sha256}{self.suffix}"
        if saved.is_file():
            doc = DoclingDocument.model_validate_json(
                gzip.decompress(saved.read_bytes())
            )
        else:
            source = DocumentStream(name=f"{sha256}.pdf", stream=BytesIO(pdf))
            doc = self.converter.convert(source).document
            _save(doc, saved)
        return to_parsed_document(doc)


class TableExtractor:
    """Extract tables and merge tables that continue across pages (PaddleOCR-VL rules)."""

    def __init__(
        self,
        check_width: bool = True,
        max_width_diff: float = 0.1,
        check_position: bool = False,
        min_bottom: float = 0.8,
        max_top: float = 0.15,
    ) -> None:
        self.check_width = check_width
        self.max_width_diff = max_width_diff
        self.check_position = check_position
        self.min_bottom = min_bottom
        self.max_top = max_top

    def extract(self, doc: DoclingDocument) -> dict[str, Table]:
        """Return each (merged) table of a parsed document, by the ref of its first part."""
        # Without groups, iterate_items() yields only DocItems.
        items = [item for item, _ in doc.iterate_items() if isinstance(item, DocItem)]
        groups: list[list[TableItem]] = []
        for table in doc.tables:
            if groups and self._continues(doc, items, groups[-1][-1], table):
                groups[-1].append(table)
            else:
                groups.append([table])
        return {group[0].self_ref: self._merge(doc, group) for group in groups}

    def _continues(
        self,
        doc: DoclingDocument,
        items: list[DocItem],
        prev: TableItem,
        curr: TableItem,
    ) -> bool:
        """Decide whether `curr` continues `prev` on the next page."""
        # Rule 1: last table on one page and first table on the next, both non-empty.
        if curr.prov[0].page_no != prev.prov[0].page_no + 1:
            return False
        if not prev.data.num_rows or not curr.data.num_rows:
            return False
        # Rule 2 (optional): table widths differ by less than 10%.
        if self.check_width and not self._similar_width(prev, curr):
            return False
        # Rule 3: only page footers/footnotes after prev, only page headers before curr.
        if not self._only_allowed_between(items, prev, curr):
            return False
        # Rule 4: same column count, or same cell count in the rows at the page break.
        if not self._columns_match(prev, curr):
            return False
        # Rule 5 (optional): prev ends low on its page, curr starts high on its page.
        return not self.check_position or self._at_page_break(doc, prev, curr)

    def _similar_width(self, prev: TableItem, curr: TableItem) -> bool:
        # Annotated because docling's width property has no return type.
        w_prev: float = prev.prov[0].bbox.width
        w_curr: float = curr.prov[0].bbox.width
        if not w_prev or not w_curr:
            return False
        return abs(w_curr - w_prev) / min(w_prev, w_curr) < self.max_width_diff

    def _only_allowed_between(
        self, items: list[DocItem], prev: TableItem, curr: TableItem
    ) -> bool:
        refs = [item.self_ref for item in items]
        prev_page, curr_page = prev.prov[0].page_no, curr.prov[0].page_no
        for item in items[refs.index(prev.self_ref) + 1 : refs.index(curr.self_ref)]:
            if item.parent and item.parent.cref == prev.self_ref:
                continue  # prev's own caption or footnote
            page = item.prov[0].page_no if item.prov else None
            if page == prev_page and item.label in ALLOWED_AFTER_PREV:
                continue
            if page == curr_page and item.label in ALLOWED_BEFORE_CURR:
                continue
            return False
        return not curr.captions  # a caption above curr starts a new table

    def _columns_match(self, prev: TableItem, curr: TableItem) -> bool:
        if prev.data.num_cols == curr.data.num_cols:
            return True
        first = self._repeated_header_rows(prev, curr)  # first data row of curr
        if first >= curr.data.num_rows:
            return False
        last_cells = self._row_cells(prev, prev.data.num_rows - 1)
        first_cells = self._row_cells(curr, first)

        def span(cells: list[TableCell]) -> int:
            return sum(c.end_col_offset_idx - c.start_col_offset_idx for c in cells)

        return span(last_cells) == span(first_cells) or len(last_cells) == len(
            first_cells
        )

    def _at_page_break(
        self, doc: DoclingDocument, prev: TableItem, curr: TableItem
    ) -> bool:
        p, c = prev.prov[0], curr.prov[0]
        p_height = doc.pages[p.page_no].size.height
        c_height = doc.pages[c.page_no].size.height
        bottom = p.bbox.to_top_left_origin(p_height).b / p_height
        top = c.bbox.to_top_left_origin(c_height).t / c_height
        return bottom >= self.min_bottom and top <= self.max_top

    def _repeated_header_rows(self, prev: TableItem, curr: TableItem) -> int:
        """Count leading rows of curr identical to prev's (ignoring whitespace), at most 5."""
        count = 0
        for row_prev, row_curr in zip(
            self._rows(prev)[:MAX_HEADER_ROWS], self._rows(curr)
        ):
            if [_strip(t) for t in row_prev] != [_strip(t) for t in row_curr]:
                break
            count += 1
        return count

    @staticmethod
    def _rows(table: TableItem) -> list[list[str]]:
        return [[cell.text for cell in row] for row in table.data.grid]

    @staticmethod
    def _row_cells(table: TableItem, r: int) -> list[TableCell]:
        """Cells starting in row r; a merged cell counts once, like an HTML <td>."""
        return [
            c
            for j, c in enumerate(table.data.grid[r])
            if c.start_row_offset_idx == r and c.start_col_offset_idx == j
        ]

    def _merge(self, doc: DoclingDocument, parts: list[TableItem]) -> Table:
        """Join table parts; a later part leaves out the heading rows it repeats."""
        cells = _cells(doc, parts[0], skip=0, start=0)
        num_rows = parts[0].data.num_rows
        for prev, curr in itertools.pairwise(parts):
            skip = self._repeated_header_rows(prev, curr)
            cells += _cells(doc, curr, skip, start=num_rows)
            num_rows += curr.data.num_rows - skip
        num_cols = max(part.data.num_cols for part in parts)
        return Table(num_rows=num_rows, num_cols=num_cols, cells=cells)


def _rapidocr_options() -> RapidOcrOptions:
    """RapidOCR with the models its package ships, run by PyTorch, which Docling
    needs anyway (onnxruntime, its default, isn't installed).

    Pages whose text Docling's check finds broken are read in full by OCR.
    """
    models = files("rapidocr") / "models"
    return RapidOcrOptions(
        backend="torch",
        det_model_path=str(models / "PP-OCRv6_det_small.pth"),
        rec_model_path=str(models / "PP-OCRv6_rec_small.pth"),
        rec_keys_path=str(models / "ppocrv6_dict.txt"),
        cls_model_path=str(models / "ch_ppocr_mobile_v2.0_cls_mobile.pth"),
        replace_broken_text_layer=True,
    )


def _strip(text: str) -> str:
    return "".join(text.split())


def _save(doc: DoclingDocument, path: Path) -> None:
    """Docling's document as compact, gzip-compressed JSON.

    Written under a temporary name first, so a worker killed while writing
    leaves no half file that every retry would fail to load. The name is unique,
    because two jobs can save the same PDF at once. A process id wouldn't be:
    workers in different containers can have the same one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # The same fields as Docling's save_as_json, without its indentation.
    text = doc.model_dump_json(by_alias=True, exclude_none=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    temporary.write_bytes(gzip.compress(text.encode()))
    temporary.replace(path)


def to_parsed_document(doc: DoclingDocument) -> ParsedDocument:
    """Docling's document as the rest of the pipeline sees it, with tables merged.

    A caption that Docling pulled into a table comes right before the table.
    """
    doc = doc.model_copy(deep=True)  # _detach_captions changes it
    captions = _detach_captions(doc)
    tables = TableExtractor().extract(doc)
    items: list[TextBlock | Table] = []
    layers = {ContentLayer.BODY, ContentLayer.FURNITURE}
    for item, _ in doc.iterate_items(included_content_layers=layers):
        if isinstance(item, TableItem):
            if item.self_ref in captions:
                items.append(captions[item.self_ref])
            if item.self_ref in tables:  # not a later part of a merged table
                items.append(tables[item.self_ref])
        elif isinstance(item, TextItem):
            prov = item.prov[0]
            items.append(
                TextBlock(
                    label=item.label.value,
                    text=item.text,
                    page=prov.page_no,
                    box=_box(prov.bbox, doc.pages[prov.page_no].size.height),
                    furniture=item.content_layer == ContentLayer.FURNITURE,
                )
            )
    pages = [
        Page(number=number, width=page.size.width, height=page.size.height)
        for number, page in sorted(doc.pages.items())
    ]
    return ParsedDocument(pages=pages, items=items)


def _detach_captions(doc: DoclingDocument) -> dict[str, TextBlock]:
    """Take out the captions Docling pulled into the top-left cell of a table.

    Docling can widen a table to take in a short line printed right above it,
    such as the unit "in CHF", and put its text into the empty top-left cell.
    That cell then lies entirely above the rest of the first row, which never
    happens within one row. Removing it lets a header row repeated on the next
    page, printed without the line above it, match the first one.
    Returns the captions by the ref of their table.
    """
    captions: dict[str, TextBlock] = {}
    for table in doc.tables:
        first_row = [c for c in table.data.table_cells if c.start_row_offset_idx == 0]
        corner = [c for c in first_row if c.start_col_offset_idx == 0]
        if not corner or not corner[0].bbox:
            continue
        page = table.prov[0].page_no
        height = doc.pages[page].size.height
        box = _box(corner[0].bbox, height)
        rest = [
            _box(c.bbox, height) for c in first_row if c is not corner[0] and c.bbox
        ]
        if rest and box.bottom <= min(other.top for other in rest):
            table.data.table_cells.remove(corner[0])
            captions[table.self_ref] = TextBlock(
                label=DocItemLabel.CAPTION.value,
                text=corner[0].text,
                page=page,
                box=box,
                furniture=False,
            )
    return captions


def _cells(doc: DoclingDocument, part: TableItem, skip: int, start: int) -> list[Cell]:
    """The cells of a table part without its first `skip` rows, renumbered from row `start`."""
    page = part.prov[0].page_no
    height = doc.pages[page].size.height
    return [
        Cell(
            row=start + c.start_row_offset_idx - skip,
            col=c.start_col_offset_idx,
            row_span=c.row_span,
            col_span=c.col_span,
            text=c.text,
            page=page,
            box=_box(c.bbox, height) if c.bbox else None,
            header=c.column_header,
        )
        for c in part.data.table_cells
        if c.start_row_offset_idx >= skip
    ]


def _box(bbox: BoundingBox, page_height: float) -> Box:
    """Docling measures from the bottom-left or the top-left; we always use top-left."""
    b = bbox.to_top_left_origin(page_height)
    return Box(left=b.l, top=b.t, right=b.r, bottom=b.b)
