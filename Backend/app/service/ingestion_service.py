from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from typing import Any

from app.repos.document_repository import DocumentRepository
from app.repos.vector_repository import VectorRecord, VectorRepository
from app.schemas.document import DocumentIngestRequest, DocumentIngestResponse
from app.service.providers import EmbeddingProvider

logger = logging.getLogger("app.ingestion")


class IngestionService:
    def __init__(
        self,
        document_repository: DocumentRepository,
        vector_repository: VectorRepository,
        embedding: EmbeddingProvider,
    ) -> None:
        self.document_repository = document_repository
        self.vector_repository = vector_repository
        self.embedding = embedding

    async def ingest(self, request: DocumentIngestRequest) -> DocumentIngestResponse:
        metadata = request.metadata.model_dump(mode="json")
        # These fields are controlled by the ingestion pipeline and are useful
        # to the document library without adding a second status table.
        metadata["ingestion_status"] = "processing"
        document_id = metadata["document_id"]
        document_version = metadata["document_version"]
        document_key = f"{document_id}:{document_version}"

        records: list[VectorRecord] = []
        db_chunks: list[dict[str, Any]] = []
        try:
            await self.vector_repository.delete_document(document_id, document_version)

            for position, chunk in enumerate(request.chunks):
                chunk_id = chunk.chunk_id or f"{document_key}:{chunk.chunk_index:04d}"
                content_hash = chunk.content_hash or hashlib.sha256(
                    chunk.content.encode("utf-8")
                ).hexdigest()
                chunk_metadata = {
                    **metadata,
                    "chunk_id": chunk_id,
                    "chunk_index": chunk.chunk_index if chunk.chunk_id else position,
                    "page_number": chunk.page_number,
                    "section_path": chunk.section_path,
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                    "content_hash": content_hash,
                }
                vector = await self.embedding.embed(chunk.content)
                records.append(
                    VectorRecord(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        content=chunk.content,
                        metadata=chunk_metadata,
                        vector=vector,
                    )
                )
                db_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "content": chunk.content,
                        "chunk_index": chunk_metadata["chunk_index"],
                        "page_number": chunk_metadata["page_number"],
                        "section_path": chunk_metadata["section_path"],
                        "char_start": chunk_metadata["char_start"],
                        "char_end": chunk_metadata["char_end"],
                        "content_hash": content_hash,
                        "metadata": chunk_metadata,
                    }
                )

            await self.document_repository.upsert_document(
                document_key=document_key,
                document_id=document_id,
                document_version=document_version,
                title=metadata["title"],
                metadata=metadata,
                chunks=db_chunks,
            )
            await self.vector_repository.upsert(records)

            metadata["ingestion_status"] = "indexed"
            metadata["indexed_at"] = datetime.now(timezone.utc).isoformat()

            # Persist the final ingestion metadata after the vector write so
            # the library never labels a fully indexed document as processing.
            updated = await self.document_repository.update_metadata(
                document_key=document_key,
                metadata=metadata,
            )
            if not updated:
                raise RuntimeError(
                    f"Không thể cập nhật trạng thái index cho tài liệu {document_key}"
                )
        except Exception:
            # If the document row was already persisted as processing, do not
            # leave a permanent spinner when embedding/vector storage fails.
            failed_metadata = {
                **metadata,
                "ingestion_status": "failed",
                "ingestion_error": "ingestion_failed",
            }
            try:
                await self.document_repository.update_metadata(
                    document_key=document_key,
                    metadata=failed_metadata,
                )
            except Exception:
                logger.exception(
                    "failed_to_persist_ingestion_failure document_key=%s",
                    document_key,
                )
            raise

        return DocumentIngestResponse(
            document_key=document_key,
            document_id=document_id,
            document_version=document_version,
            indexed_chunks=len(records),
        )
