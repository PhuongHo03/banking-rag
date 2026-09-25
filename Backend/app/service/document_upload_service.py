from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.repos.minio_file_repository import MinioFileRepository
from app.schemas.document import DocumentIngestRequest, DocumentUploadResponse
from app.schemas.metadata import (
    ACCESS_LEVELS,
    CHANNELS,
    CUSTOMER_SEGMENTS,
    DOCUMENT_STATUSES,
    DOCUMENT_TYPES,
    DOMAINS,
    PRODUCT_FAMILIES,
    REGULATORY_SCOPES,
    SERVICE_SCOPES,
    TRANSACTION_TYPES,
    BankingDocumentMetadata,
)
from app.service.document_parser import DocumentParser
from app.service.ingestion_service import IngestionService
from app.service.providers import LLMProvider

logger = logging.getLogger("app.document_upload")

AUTO_METADATA_FIELDS = {
    "title",
    "document_type",
    "domain",
    "language",
    "market",
    "status",
    "effective_from",
    "effective_to",
    "product_code",
    "product_family",
    "customer_segment",
    "channel",
    "transaction_type",
    "service_scope",
    "currency",
    "region",
    "regulatory_scope",
    "published_at",
    "last_updated_at",
    "access_level",
    "allowed_roles",
    "authoring_department",
    "institution_id",
    "institution_name",
    "institution_type",
}

ENUM_LIST_FIELDS = {
    "domain": DOMAINS,
    "customer_segment": CUSTOMER_SEGMENTS,
    "channel": CHANNELS,
    "transaction_type": TRANSACTION_TYPES,
    "service_scope": SERVICE_SCOPES,
    "regulatory_scope": REGULATORY_SCOPES,
}


class DocumentUploadService:
    def __init__(
        self,
        ingestion: IngestionService,
        parser: DocumentParser,
        storage: MinioFileRepository,
        llm: LLMProvider,
        max_upload_bytes: int,
        chunk_size_chars: int,
        chunk_overlap_chars: int,
    ) -> None:
        self.ingestion = ingestion
        self.parser = parser
        self.storage = storage
        self.llm = llm
        self.max_upload_bytes = max_upload_bytes
        self.chunk_size_chars = chunk_size_chars
        self.chunk_overlap_chars = chunk_overlap_chars

    async def upload_and_ingest(
        self,
        *,
        file_name: str,
        content_type: str | None,
        content: bytes,
        metadata_json: str | None = None,
    ) -> DocumentUploadResponse:
        if not content:
            raise ValueError("File rỗng")
        if len(content) > self.max_upload_bytes:
            raise ValueError(f"File vượt quá giới hạn {self.max_upload_bytes} bytes")

        parsed = self.parser.parse_document(file_name, content_type, content)
        pages = parsed.pages
        if parsed.requires_ocr:
            raise ValueError(
                "PDF không chứa lớp text có thể trích xuất; hãy OCR tài liệu trước khi upload"
            )
        chunks = self.parser.to_chunks(
            pages,
            max_chars=self.chunk_size_chars,
            overlap_chars=self.chunk_overlap_chars,
        )

        if metadata_json and metadata_json.strip():
            raw_metadata = self._load_metadata(metadata_json)
            metadata_source = "provided"
        else:
            raw_metadata = await self._build_metadata(file_name, pages, content)
            metadata_source = "auto"

        # Parser/chunking provenance is backend-controlled so downstream RAG
        # results can be audited even when metadata_json came from a caller.
        raw_metadata["parser_name"] = parsed.parser_name
        raw_metadata["parser_version"] = parsed.parser_version
        raw_metadata["chunk_count"] = len(chunks)
        raw_metadata["file_name"] = Path(file_name).name or "document"
        raw_metadata["content_type"] = content_type or parsed.detected_content_type
        raw_metadata["file_size"] = len(content)
        raw_metadata["parsed_pages"] = len(pages)
        raw_metadata["chunking_strategy"] = "boundary_overlap"
        raw_metadata["chunking_version"] = self.parser.CHUNKING_VERSION
        raw_metadata["parse_warnings"] = parsed.warnings
        raw_metadata["detected_content_type"] = parsed.detected_content_type

        document_id = self._required_metadata(raw_metadata, "document_id")
        document_version = self._required_metadata(raw_metadata, "document_version")
        safe_name = self._safe_part(Path(file_name).name or "document")
        object_name = (
            f"documents/{self._safe_part(document_id)}/"
            f"{self._safe_part(document_version)}/{uuid4()}-{safe_name}"
        )
        stored_uri = f"s3://{self.storage.bucket}/{object_name}"
        content_digest = hashlib.sha256(content).hexdigest()
        raw_metadata["source_uri"] = stored_uri
        raw_metadata["source_system"] = "upload_api"
        raw_metadata["content_hash"] = f"sha256:{content_digest}"
        raw_metadata["storage_key"] = object_name
        metadata = BankingDocumentMetadata.model_validate(raw_metadata)

        await self.storage.put_object(
            object_name,
            content,
            content_type or "application/octet-stream",
        )
        try:
            result = await self.ingestion.ingest(
                DocumentIngestRequest(metadata=metadata, chunks=chunks)
            )
        except Exception:
            await self.storage.delete_object(object_name)
            raise

        return DocumentUploadResponse(
            **result.model_dump(),
            file_name=file_name,
            content_type=content_type or "application/octet-stream",
            storage_key=object_name,
            source_uri=metadata.source_uri,
            parsed_characters=parsed.character_count,
            parsed_pages=len(parsed.pages),
            detected_content_type=parsed.detected_content_type,
            parser_name=parsed.parser_name,
            parser_version=parsed.parser_version,
            parse_warnings=parsed.warnings,
            metadata_source=metadata_source,
            metadata=metadata,
        )

    async def _build_metadata(
        self,
        file_name: str,
        pages: list[Any],
        content: bytes,
    ) -> dict[str, Any]:
        digest = hashlib.sha256(content).hexdigest()
        stem = Path(file_name).stem or "document"
        safe_stem = self._safe_part(stem)[:100]
        today = datetime.now(timezone.utc).date().isoformat()
        metadata: dict[str, Any] = {
            "document_id": f"UPLOAD-{safe_stem}-{digest[:10].upper()}",
            "document_version": digest[:16],
            "title": stem,
            "document_type": "other",
            "domain": [],
            "language": "vi",
            "market": "VN",
            "status": "active",
            "effective_from": today,
            "source_system": "upload_api",
            "access_level": "public",
            "content_hash": f"sha256:{digest}",
            "metadata_generation": "llm",
        }

        document_text = "\n\n".join(page.text for page in pages)
        try:
            extracted = await self.llm.extract_document_metadata(
                filename=file_name,
                text=document_text[:12000],
            )
            metadata.update(self._safe_extracted_values(extracted))
        except Exception as exc:
            logger.exception(
                "document_metadata_extraction_failed filename=%s",
                file_name,
            )
            raise RuntimeError(
                "LLM metadata extraction failed; document was not ingested"
            ) from exc

        # These identity/source fields are controlled by the backend, not by
        # the uploaded content or the metadata-extraction model.
        metadata["document_id"] = f"UPLOAD-{safe_stem}-{digest[:10].upper()}"
        metadata["document_version"] = digest[:16]
        metadata["source_system"] = "upload_api"
        metadata["content_hash"] = f"sha256:{digest}"
        metadata["effective_from"] = self._normalise_date(
            metadata.get("effective_from"), default=today
        )
        metadata["effective_to"] = self._normalise_date(metadata.get("effective_to"))
        return metadata

    @staticmethod
    def _safe_extracted_values(extracted: dict[str, object]) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for field in AUTO_METADATA_FIELDS:
            value = extracted.get(field)
            if value is None or value == "":
                continue
            if field in ENUM_LIST_FIELDS:
                items = value if isinstance(value, list) else [value]
                normalized = [
                    DocumentUploadService._normalise_enum_value(field, str(item))
                    for item in items
                    if item
                ]
                values[field] = list(
                    dict.fromkeys(
                        item
                        for item in normalized
                        if item is not None and item in ENUM_LIST_FIELDS[field]
                    )
                )
            elif field == "currency":
                items = value if isinstance(value, list) else [value]
                values[field] = [str(item).upper() for item in items if item]
            elif field in {"effective_from", "effective_to"}:
                values[field] = DocumentUploadService._normalise_date(value)
            elif field in {"published_at", "last_updated_at"}:
                normalized_datetime = DocumentUploadService._normalise_datetime(value)
                if normalized_datetime is not None:
                    values[field] = normalized_datetime
            elif field == "document_type":
                normalized = DocumentUploadService._normalise_enum_value(
                    field, str(value)
                )
                values[field] = normalized if normalized in DOCUMENT_TYPES else "other"
            elif field == "status":
                normalized = str(value).strip().lower()
                values[field] = normalized if normalized in DOCUMENT_STATUSES else "active"
            elif field == "product_family":
                normalized = DocumentUploadService._normalise_enum_value(
                    field, str(value)
                )
                if normalized in PRODUCT_FAMILIES:
                    values[field] = normalized
            elif field == "access_level":
                normalized = str(value).strip().lower()
                values[field] = normalized if normalized in ACCESS_LEVELS else "public"
            elif field in {"allowed_roles", "region"}:
                items = value if isinstance(value, list) else [value]
                values[field] = [str(item).strip() for item in items if str(item).strip()]
            elif isinstance(value, (str, int, float, bool)):
                values[field] = value
        return values

    @staticmethod
    def _normalise_enum_value(field: str, value: str) -> str | None:
        normalized = value.strip().lower().replace("-", "_")
        aliases = {
            "document_type": {
                "danh mục sản phẩm": "product_terms",
                "product catalog": "product_terms",
                "biểu phí": "fee_schedule",
                "lãi suất": "interest_rate",
                "quy trình": "procedure",
            },
            "domain": {
                "ngân hàng": "other",
                "banking": "other",
                "tài khoản": "account",
                "thẻ": "card",
                "chuyển khoản": "transfer",
                "thanh toán": "payment",
                "khoản vay": "loan",
            },
            "product_family": {
                "thẻ ngân hàng": "card",
                "thẻ": "card",
                "tài khoản": "account",
                "chuyển khoản": "transfer",
                "khoản vay": "loan",
            },
            "service_scope": {
                "phí": "fee",
                "lãi suất": "rate",
                "hạn mức": "limit",
                "điều kiện": "eligibility",
            },
        }
        if normalized in aliases.get(field, {}):
            return aliases[field][normalized]
        return normalized

    @staticmethod
    def _normalise_date(value: Any, default: str | None = None) -> str | None:
        if value is None or value == "":
            return default
        if isinstance(value, int) or (isinstance(value, str) and value.isdigit()):
            value_text = str(value)
            if len(value_text) == 4:
                return f"{value_text}-01-01"
        try:
            return date.fromisoformat(str(value)[:10]).isoformat()
        except ValueError:
            return default

    @staticmethod
    def _normalise_datetime(value: Any) -> str | None:
        if value is None or value == "":
            return None
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed.isoformat()

    @staticmethod
    def _load_metadata(metadata_json: str) -> dict[str, Any]:
        try:
            value = json.loads(metadata_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"metadata_json không phải JSON hợp lệ: {exc.msg}") from exc
        if not isinstance(value, dict):
            raise ValueError("metadata_json phải là một JSON object")
        return value

    @staticmethod
    def _required_metadata(metadata: dict[str, Any], field: str) -> str:
        value = metadata.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"metadata_json thiếu field bắt buộc: {field}")
        return value.strip()

    @staticmethod
    def _safe_part(value: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
        return safe or "document"
