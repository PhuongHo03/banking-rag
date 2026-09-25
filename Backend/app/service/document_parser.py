from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from app.schemas.metadata import ChunkInput


class UnsupportedDocumentTypeError(ValueError):
    pass


@dataclass(slots=True)
class ParsedPage:
    text: str
    page_number: int | None = None


@dataclass(slots=True)
class ParsedDocument:
    pages: list[ParsedPage]
    parser_name: str
    parser_version: str
    detected_content_type: str
    warnings: list[str]

    @property
    def character_count(self) -> int:
        return sum(len(page.text) for page in self.pages)

    @property
    def requires_ocr(self) -> bool:
        return "ocr_required" in self.warnings


class _HTMLTextExtractor(HTMLParser):
    """Extract readable HTML text while retaining headings and table rows."""

    BLOCK_TAGS = {
        "address", "article", "blockquote", "br", "div", "h1", "h2", "h3",
        "h4", "h5", "h6", "li", "p", "section", "tr",
    }
    SKIP_TAGS = {"script", "style", "noscript", "template", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.current: list[str] = []
        self.current_prefix = ""
        self.table_row: list[str] | None = None
        self.table_cell: list[str] | None = None
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "tr":
            self._flush_current()
            self.table_row = []
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._flush_current()
            self.current_prefix = "#" * int(tag[1]) + " "
        elif tag in {"th", "td"} and self.table_row is not None:
            self.table_cell = []
        elif tag == "br":
            self._flush_current()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if self.skip_depth:
            return
        if tag in {"th", "td"} and self.table_row is not None and self.table_cell is not None:
            value = self._clean("".join(self.table_cell))
            self.table_row.append(value)
            self.table_cell = None
        elif tag == "tr" and self.table_row is not None:
            row = " | ".join(cell for cell in self.table_row if cell)
            if row:
                self.lines.append(row)
            self.table_row = None
            self.table_cell = None
        elif tag in self.BLOCK_TAGS:
            self._flush_current()

    def handle_data(self, data: str) -> None:
        if self.skip_depth or not data.strip():
            return
        if self.table_cell is not None:
            self.table_cell.append(data)
        else:
            self.current.append(data)

    def _flush_current(self) -> None:
        value = self._clean(" ".join(self.current))
        if value:
            self.lines.append(f"{self.current_prefix}{value}")
        self.current = []
        self.current_prefix = ""

    @staticmethod
    def _clean(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip()

    def text(self) -> str:
        self._flush_current()
        return "\n".join(line for line in self.lines if line)


class DocumentParser:
    """Built-in parser for the upload path.

    The parser returns the same page/chunk contract used by the external
    banking parser. It is suitable for text-based documents; scanned PDFs are
    detected and reported as requiring OCR.
    """

    PARSER_NAME = "builtin"
    PARSER_VERSION = "1.1.0"
    CHUNKING_VERSION = "1.0.0"
    TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".html", ".htm"}
    DOCX_CONTENT_TYPES = {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }

    def parse(
        self,
        filename: str,
        content_type: str | None,
        content: bytes,
    ) -> list[ParsedPage]:
        """Backward-compatible page-only API used by existing callers/tests."""
        return self.parse_document(filename, content_type, content).pages

    def parse_document(
        self,
        filename: str,
        content_type: str | None,
        content: bytes,
    ) -> ParsedDocument:
        if not content:
            raise ValueError("File rỗng")

        kind, detected_content_type = self._detect_type(filename, content_type, content)
        if kind == "pdf":
            pages = self._parse_pdf(content)
        elif kind == "docx":
            pages = self._parse_docx(content)
        elif kind == "csv":
            pages = [ParsedPage(text=self._parse_csv(content))]
        elif kind == "json":
            pages = [ParsedPage(text=self._parse_json(content))]
        elif kind == "html":
            pages = [ParsedPage(text=self._parse_html(content))]
        else:
            pages = [ParsedPage(text=self._decode_text(content))]

        warnings: list[str] = []
        if not any(page.text.strip() for page in pages):
            warnings.append("ocr_required" if kind == "pdf" else "no_extractable_text")

        return ParsedDocument(
            pages=pages,
            parser_name=self.PARSER_NAME,
            parser_version=self.PARSER_VERSION,
            detected_content_type=detected_content_type,
            warnings=warnings,
        )

    def _detect_type(
        self,
        filename: str,
        content_type: str | None,
        content: bytes,
    ) -> tuple[str, str]:
        suffix = Path(filename).suffix.lower()
        normalized_content_type = (content_type or "").split(";", 1)[0].strip().lower()
        is_pdf = content.startswith(b"%PDF-")
        is_docx = self._is_docx_zip(content)

        if suffix == ".pdf" or normalized_content_type == "application/pdf":
            if not is_pdf:
                raise ValueError("File có đuôi/MIME PDF nhưng nội dung không phải PDF hợp lệ")
            return "pdf", "application/pdf"
        if suffix == ".docx" or normalized_content_type in self.DOCX_CONTENT_TYPES:
            if not is_docx:
                raise ValueError("File có đuôi/MIME DOCX nhưng nội dung không phải DOCX hợp lệ")
            return "docx", next(iter(self.DOCX_CONTENT_TYPES))

        # A valid binary signature takes precedence over a misleading filename.
        if is_pdf:
            return "pdf", "application/pdf"
        if is_docx:
            return "docx", next(iter(self.DOCX_CONTENT_TYPES))

        if suffix == ".csv" or "csv" in normalized_content_type:
            return "csv", "text/csv"
        if suffix == ".json" or normalized_content_type == "application/json":
            return "json", "application/json"
        if suffix in {".html", ".htm"} or normalized_content_type in {
            "text/html", "application/xhtml+xml",
        }:
            return "html", "text/html"
        if suffix in {".txt", ".md"} or normalized_content_type.startswith("text/"):
            return "text", normalized_content_type or "text/plain"

        raise UnsupportedDocumentTypeError(
            "Định dạng chưa được hỗ trợ. Hiện hỗ trợ PDF, DOCX, TXT, MD, CSV, JSON và HTML."
        )

    @staticmethod
    def _is_docx_zip(content: bytes) -> bool:
        if not content.startswith(b"PK"):
            return False
        try:
            with ZipFile(BytesIO(content)) as archive:
                names = set(archive.namelist())
        except BadZipFile:
            return False
        return "[Content_Types].xml" in names and "word/document.xml" in names

    @staticmethod
    def _parse_pdf(content: bytes) -> list[ParsedPage]:
        try:
            reader = PdfReader(BytesIO(content))
            return [
                ParsedPage(text=page.extract_text() or "", page_number=index)
                for index, page in enumerate(reader.pages, start=1)
            ]
        except Exception as exc:  # pypdf exposes several parser-specific exceptions.
            raise ValueError(f"Không thể parse PDF: {exc}") from exc

    @classmethod
    def _parse_docx(cls, content: bytes) -> list[ParsedPage]:
        try:
            document = Document(BytesIO(content))
            blocks: list[str] = []
            for block in cls._iter_docx_blocks(document):
                if isinstance(block, Paragraph):
                    if block.text.strip():
                        style_name = str(block.style.name or "")
                        if style_name.lower().startswith("heading"):
                            match = re.search(r"(\d+)", style_name)
                            level = min(int(match.group(1)), 6) if match else 1
                            blocks.append(f"{'#' * level} {block.text}")
                        else:
                            blocks.append(block.text)
                elif isinstance(block, Table):
                    for row in block.rows:
                        values = [cell.text.strip() for cell in row.cells]
                        line = " | ".join(value for value in values if value)
                        if line:
                            blocks.append(line)

            # Headers/footers often contain useful document identifiers, but
            # add them only once per section to avoid repeating every page.
            for section in document.sections:
                for part in (section.header, section.footer):
                    text = "\n".join(p.text for p in part.paragraphs).strip()
                    if text and text not in blocks:
                        blocks.append(text)
            return [ParsedPage(text="\n".join(blocks))]
        except Exception as exc:
            raise ValueError(f"Không thể parse DOCX: {exc}") from exc

    @staticmethod
    def _iter_docx_blocks(document: Document):
        parent = document.element.body
        for child in parent.iterchildren():
            if child.tag.endswith("}p"):
                yield Paragraph(child, document)
            elif child.tag.endswith("}tbl"):
                yield Table(child, document)

    @classmethod
    def _parse_csv(cls, content: bytes) -> str:
        text = cls._decode_text(content)
        try:
            rows = csv.reader(StringIO(text, newline=""))
            return "\n".join(
                " | ".join(cls._clean_cell(cell) for cell in row).strip()
                for row in rows
                if any(cell.strip() for cell in row)
            )
        except csv.Error as exc:
            raise ValueError(f"Không thể parse CSV: {exc}") from exc

    @classmethod
    def _parse_json(cls, content: bytes) -> str:
        text = cls._decode_text(content)
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Không thể parse JSON: {exc.msg}") from exc
        return json.dumps(value, ensure_ascii=False, indent=2)

    @classmethod
    def _parse_html(cls, content: bytes) -> str:
        extractor = _HTMLTextExtractor()
        try:
            extractor.feed(cls._decode_text(content))
            extractor.close()
        except Exception as exc:
            raise ValueError(f"Không thể parse HTML: {exc}") from exc
        return extractor.text()

    @staticmethod
    def _clean_cell(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip()

    @staticmethod
    def _decode_text(content: bytes) -> str:
        try:
            return content.decode("utf-8-sig")
        except UnicodeDecodeError:
            return content.decode("cp1258", errors="replace")

    @staticmethod
    def _normalise_text(text: str) -> str:
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
        return "\n".join(line for line in lines if line).strip()

    def to_chunks(
        self,
        pages: list[ParsedPage],
        *,
        max_chars: int,
        overlap_chars: int,
    ) -> list[ChunkInput]:
        if max_chars < 1:
            raise ValueError("CHUNK_SIZE_CHARS phải lớn hơn 0")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("CHUNK_OVERLAP_CHARS phải nhỏ hơn CHUNK_SIZE_CHARS")

        chunks: list[ChunkInput] = []
        for page in pages:
            text = self._normalise_text(page.text)
            if not text:
                continue

            active_heading: str | None = None
            start = 0
            while start < len(text):
                proposed_end = min(start + max_chars, len(text))
                end = self._find_boundary(text, start, proposed_end, max_chars)
                chunk_text = text[start:end].strip()
                if chunk_text:
                    section_path = self._section_path(chunk_text)
                    if not section_path and active_heading:
                        section_path = [active_heading]
                    chunks.append(
                        ChunkInput(
                            content=chunk_text,
                            chunk_index=len(chunks),
                            page_number=page.page_number,
                            char_start=start,
                            char_end=end,
                            section_path=section_path,
                        )
                    )
                    heading_in_chunk = self._section_path(chunk_text)
                    if heading_in_chunk:
                        active_heading = heading_in_chunk[-1]

                if end >= len(text):
                    break
                start = max(end - overlap_chars, start + 1)

        if not chunks:
            raise ValueError(
                "File không chứa text có thể parse để tạo chunk; PDF scan có thể cần OCR"
            )
        return chunks

    @staticmethod
    def _find_boundary(text: str, start: int, proposed_end: int, max_chars: int) -> int:
        if proposed_end >= len(text):
            return len(text)

        lower_bound = start + max_chars // 2
        candidates = [
            text.rfind("\n\n", lower_bound, proposed_end),
            text.rfind("\n", lower_bound, proposed_end),
            text.rfind(". ", lower_bound, proposed_end),
        ]
        boundary = max(candidates)
        if boundary >= lower_bound:
            return boundary + (2 if text[boundary : boundary + 2] == ". " else 0)
        return proposed_end

    @classmethod
    def _section_path(cls, text: str) -> list[str]:
        headings = [
            heading
            for line in text.splitlines()
            if (heading := cls._heading_from_line(line))
        ]
        return [headings[-1]] if headings else []

    @staticmethod
    def _heading_from_line(line: str) -> str | None:
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            return heading or None
        return None
