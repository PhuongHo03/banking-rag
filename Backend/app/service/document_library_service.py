from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any

from app.repos.document_repository import DocumentRepository
from app.repos.minio_file_repository import MinioFileRepository
from app.repos.vector_repository import VectorRepository
from app.schemas.document import (
    DocumentChunkPreview,
    DocumentDetail,
    DocumentIngestRequest,
    DocumentLibraryItem,
    DocumentLibraryResponse,
    DocumentReindexResponse,
)
from app.schemas.metadata import BankingDocumentMetadata, ChunkInput
from app.service.ingestion_service import IngestionService


class DocumentLibraryService:
    """Read and manage the documents visible in the RAG library."""

    def __init__(
        self,
        *,
        repository: DocumentRepository,
        ingestion: IngestionService,
        vector_repository: VectorRepository,
        storage: MinioFileRepository,
    ) -> None:
        self.repository = repository
        self.ingestion = ingestion
        self.vector_repository = vector_repository
        self.storage = storage

    async def list_documents(
        self,
        *,
        query: str | None,
        status: str | None,
        limit: int,
        offset: int,
    ) -> DocumentLibraryResponse:
        rows, total, total_chunks = await self.repository.list_documents(
            query=query,
            status=status,
            limit=limit,
            offset=offset,
        )
        return DocumentLibraryResponse(
            documents=[
                self._to_item(document, indexed_chunks, page_count)
                for document, indexed_chunks, page_count in rows
            ],
            total=total,
            total_chunks=total_chunks,
            limit=limit,
            offset=offset,
        )

    async def get_document(
        self,
        document_key: str,
        *,
        chunk_limit: int,
    ) -> DocumentDetail | None:
        result = await self.repository.get_document(
            document_key,
            chunk_limit=chunk_limit,
        )
        if result is None:
            return None

        document, chunks = result
        indexed_chunks = await self.repository.count_chunks(document_key)
        page_count = await self.repository.count_pages(document_key)
        return self._to_detail(document, chunks, indexed_chunks, page_count)

    async def get_file(self, document_key: str) -> tuple[Any, str] | None:
        result = await self.repository.get_document(document_key, chunk_limit=0)
        if result is None:
            return None
        document, _ = result
        if not self._is_managed_storage_key(document.storage_key):
            return None
        return document, document.storage_key

    async def reindex_document(self, document_key: str) -> DocumentReindexResponse | None:
        result = await self.repository.get_document(document_key)
        if result is None:
            return None

        document, chunks = result
        metadata_values = dict(document.metadata_json or {})
        metadata_values.setdefault("document_id", document.document_id)
        metadata_values.setdefault("document_version", document.document_version)
        metadata_values.setdefault("title", document.title)
        metadata_values.setdefault("source_uri", document.source_uri)
        metadata_values.setdefault("source_system", document.source_system)
        metadata_values.setdefault("status", document.status)
        metadata_values.setdefault("effective_from", document.effective_from)
        metadata = BankingDocumentMetadata.model_validate(metadata_values)

        response = await self.ingestion.ingest(
            DocumentIngestRequest(
                metadata=metadata,
                chunks=[
                    ChunkInput(
                        chunk_id=chunk.chunk_id,
                        content=chunk.content,
                        chunk_index=chunk.chunk_index,
                        page_number=chunk.page_number,
                        section_path=chunk.section_path,
                        char_start=chunk.char_start,
                        char_end=chunk.char_end,
                        content_hash=chunk.content_hash,
                    )
                    for chunk in chunks
                ],
            )
        )
        return DocumentReindexResponse(
            **response.model_dump(),
            ingestion_status="indexed",
        )

    async def delete_document(self, document_key: str) -> bool | None:
        result = await self.repository.get_document(document_key, chunk_limit=0)
        if result is None:
            return None

        document, _ = result
        await self.vector_repository.delete_document(
            document.document_id,
            document.document_version,
        )
        if self._is_managed_storage_key(document.storage_key):
            await self.storage.delete_object(document.storage_key)
        return await self.repository.delete_document(document_key)

    @classmethod
    def _to_item(
        cls,
        document: Any,
        indexed_chunks: int,
        page_count: int,
    ) -> DocumentLibraryItem:
        metadata = document.metadata_json or {}
        file_name = cls._file_name(document.title, document.storage_key, metadata)
        parsed_pages = cls._as_int(metadata.get("parsed_pages")) or page_count or None
        return DocumentLibraryItem(
            document_key=document.document_key,
            document_id=document.document_id,
            document_version=document.document_version,
            title=document.title,
            file_name=file_name,
            content_type=cls._content_type(file_name, metadata),
            file_size=cls._as_int(metadata.get("file_size")),
            parsed_pages=parsed_pages,
            indexed_chunks=indexed_chunks,
            ingestion_status=str(metadata.get("ingestion_status") or "indexed"),
            document_type=document.document_type,
            source_uri=document.source_uri,
            source_system=document.source_system,
            status=document.status,
            effective_from=document.effective_from,
            effective_to=document.effective_to,
            parser_name=document.parser_name,
            parser_version=document.parser_version,
            embedding_model=document.embedding_model,
            created_at=document.created_at,
            updated_at=document.updated_at,
        )

    @classmethod
    def _to_detail(
        cls,
        document: Any,
        chunks: list[Any],
        indexed_chunks: int,
        page_count: int,
    ) -> DocumentDetail:
        item = cls._to_item(document, indexed_chunks, page_count)
        raw_metadata = document.metadata_json or {}
        metadata = {
            key: value
            for key, value in raw_metadata.items()
            if key not in {"storage_key", "content_hash"}
        }
        return DocumentDetail(
            **item.model_dump(),
            metadata=metadata,
            chunks=[
                DocumentChunkPreview(
                    chunk_id=chunk.chunk_id,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    section_path=chunk.section_path or [],
                    content=chunk.content[:2400],
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                )
                for chunk in chunks
            ],
            has_file=cls._is_managed_storage_key(document.storage_key),
            chunks_returned=len(chunks),
        )

    @staticmethod
    def _file_name(title: str, storage_key: str | None, metadata: dict[str, Any]) -> str:
        for key in ("file_name", "original_filename", "filename"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return Path(value).name

        if storage_key:
            stored_name = Path(storage_key).name
            # Upload keys use a UUID prefix before the original filename.
            if len(stored_name) > 37 and stored_name[36] == "-":
                stored_name = stored_name[37:]
            if stored_name:
                return stored_name
        return title or "Tài liệu không tên"

    @staticmethod
    def _content_type(file_name: str, metadata: dict[str, Any]) -> str | None:
        value = metadata.get("content_type") or metadata.get("detected_content_type")
        if isinstance(value, str) and value.strip():
            return value
        return mimetypes.guess_type(file_name)[0]

    @staticmethod
    def _is_managed_storage_key(storage_key: str | None) -> bool:
        return bool(storage_key and storage_key.startswith("documents/"))

    @staticmethod
    def _as_int(value: Any) -> int | None:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed >= 0 else None
