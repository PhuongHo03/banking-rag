from io import BytesIO

import pytest
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT

from app.schemas.document import DocumentIngestResponse
from app.schemas.metadata import BankingDocumentMetadata
from app.service.document_parser import (
    DocumentParser,
    UnsupportedDocumentTypeError,
)
from app.service.document_upload_service import DocumentUploadService


def test_text_parser_creates_chunks_with_page_metadata() -> None:
    parser = DocumentParser()
    pages = parser.parse("policy.txt", "text/plain", b"# Phi\n" + b"Noi dung " * 80)

    chunks = parser.to_chunks(pages, max_chars=200, overlap_chars=20)

    assert len(chunks) > 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].section_path == ["Phi"]


def test_parser_rejects_unknown_extension() -> None:
    with pytest.raises(UnsupportedDocumentTypeError):
        DocumentParser().parse("policy.xlsx", None, b"not supported")


@pytest.mark.parametrize(
    ("filename", "content_type", "content", "expected"),
    [
        ("data.csv", "text/csv", b"name,fee\nCard,1000", "name | fee\nCard | 1000"),
        (
            "data.json",
            "application/json",
            b'{"title":"Card","limit":1000000}',
            '"title": "Card"',
        ),
        (
            "data.html",
            "text/html",
            b"<h1>Phi</h1><p>Khong dung script</p><script>bad()</script>",
            "Phi\nKhong dung script",
        ),
    ],
)
def test_parser_supports_structured_text_formats(
    filename: str,
    content_type: str,
    content: bytes,
    expected: str,
) -> None:
    parsed = DocumentParser().parse_document(filename, content_type, content)

    assert expected in parsed.pages[0].text
    assert parsed.warnings == []
    assert parsed.detected_content_type


def test_docx_parser_keeps_paragraphs_and_tables() -> None:
    document = Document()
    document.add_heading("Biểu phí", level=1)
    document.add_paragraph("Phí áp dụng cho khách hàng cá nhân.")
    table = document.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.rows[0].cells[0].text = "Kênh"
    table.rows[0].cells[1].text = "Phí"
    table.add_row().cells[0].text = "Mobile"
    table.rows[1].cells[1].text = "Miễn phí"

    parsed = DocumentParser().parse_document(
        "fees.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        _docx_bytes(document),
    )

    assert "Biểu phí" in parsed.pages[0].text
    assert "Kênh | Phí" in parsed.pages[0].text
    assert "Mobile | Miễn phí" in parsed.pages[0].text


def test_parser_rejects_fake_pdf_by_signature() -> None:
    with pytest.raises(ValueError, match="PDF hợp lệ"):
        DocumentParser().parse("fake.pdf", "application/pdf", b"not a pdf")


def test_parser_marks_scanned_pdf_as_ocr_required() -> None:
    # A syntactically valid PDF with no text is covered by the upload path's
    # quality gate; use a minimal stub to exercise the result contract here.
    parser = DocumentParser()
    parser._parse_pdf = lambda content: [type("Page", (), {"text": "", "page_number": 1})()]

    parsed = parser.parse_document("scan.pdf", "application/pdf", b"%PDF-1.7")

    assert parsed.requires_ocr is True
    assert parsed.warnings == ["ocr_required"]


def _docx_bytes(document: Document) -> bytes:
    output = BytesIO()
    document.save(output)
    return output.getvalue()


def test_upload_metadata_uses_standard_enum_values() -> None:
    metadata = BankingDocumentMetadata.model_validate(
        {
            "document_id": "DOC-1",
            "document_version": "1",
            "title": "Test",
            "document_type": "policy",
            "domain": ["card"],
            "status": "active",
            "effective_from": "2024-01-01",
            "source_uri": "s3://bucket/file.txt",
            "source_system": "upload_api",
            "channel": ["mobile_banking"],
            "service_scope": ["fee"],
            "access_level": "public",
        }
    )

    assert metadata.domain == ["card"]
    assert metadata.channel == ["mobile_banking"]


@pytest.mark.asyncio
async def test_upload_service_returns_parse_provenance_and_controls_source() -> None:
    class FakeStorage:
        bucket = "test-bucket"

        def __init__(self) -> None:
            self.put_calls: list[tuple[str, bytes, str]] = []

        async def put_object(self, object_name: str, content: bytes, content_type: str) -> None:
            self.put_calls.append((object_name, content, content_type))

        async def delete_object(self, object_name: str) -> None:
            del object_name

    class FakeIngestion:
        def __init__(self) -> None:
            self.metadata = None

        async def ingest(self, request):
            self.metadata = request.metadata
            return DocumentIngestResponse(
                document_key="DOC-1:1",
                document_id="DOC-1",
                document_version="1",
                indexed_chunks=len(request.chunks),
            )

    storage = FakeStorage()
    ingestion = FakeIngestion()
    service = DocumentUploadService(
        ingestion=ingestion,
        parser=DocumentParser(),
        storage=storage,
        llm=object(),
        max_upload_bytes=1024 * 1024,
        chunk_size_chars=200,
        chunk_overlap_chars=20,
    )

    response = await service.upload_and_ingest(
        file_name="policy.txt",
        content_type="text/plain",
        content=b"# Phi\nNoi dung chinh cua tai lieu ngan hang.",
        metadata_json=(
            '{"document_id":"DOC-1","document_version":"1",'
            '"title":"Policy","document_type":"policy",'
            '"effective_from":"2024-01-01","source_system":"caller",'
            '"source_uri":"https://caller.invalid/source"}'
        ),
    )

    assert response.indexed_chunks == 1
    assert response.parser_name == "builtin"
    assert response.parser_version == DocumentParser.PARSER_VERSION
    assert response.parsed_pages == 1
    assert response.parse_warnings == []
    assert response.metadata.source_system == "upload_api"
    assert response.metadata.source_uri.startswith("s3://test-bucket/documents/DOC-1/1/")
    assert response.metadata.content_hash.startswith("sha256:")
    assert response.metadata.chunk_count == 1
    assert ingestion.metadata is not None
    assert len(storage.put_calls) == 1
