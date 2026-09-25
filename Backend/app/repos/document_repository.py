from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.orm.models import ChunkORM, DocumentORM


def _as_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_document(
        self,
        document_key: str,
        document_id: str,
        document_version: str,
        title: str,
        metadata: dict[str, Any],
        chunks: list[dict[str, Any]],
    ) -> None:
        document = await self.session.get(DocumentORM, document_key)
        if document is None:
            document = DocumentORM(
                document_key=document_key,
                document_id=document_id,
                document_version=document_version,
                title=title,
                document_type=metadata.get("document_type", "other"),
                source_uri=metadata["source_uri"],
                source_system=metadata["source_system"],
                status=metadata.get("status", "active"),
                effective_from=_as_date(metadata["effective_from"]),
                effective_to=(
                    _as_date(metadata["effective_to"])
                    if metadata.get("effective_to")
                    else None
                ),
                storage_key=metadata.get("storage_key"),
                content_hash=metadata.get("content_hash"),
                ingestion_batch_id=metadata.get("ingestion_batch_id"),
                parser_name=metadata.get("parser_name"),
                parser_version=metadata.get("parser_version"),
                embedding_model=metadata.get("embedding_model"),
                metadata_json=metadata,
            )
            self.session.add(document)
        else:
            document.document_id = document_id
            document.document_version = document_version
            document.title = title
            document.document_type = metadata.get("document_type", "other")
            document.source_uri = metadata["source_uri"]
            document.source_system = metadata["source_system"]
            document.status = metadata.get("status", "active")
            document.effective_from = _as_date(metadata["effective_from"])
            document.effective_to = (
                _as_date(metadata["effective_to"])
                if metadata.get("effective_to")
                else None
            )
            document.storage_key = metadata.get("storage_key")
            document.content_hash = metadata.get("content_hash")
            document.ingestion_batch_id = metadata.get("ingestion_batch_id")
            document.parser_name = metadata.get("parser_name")
            document.parser_version = metadata.get("parser_version")
            document.embedding_model = metadata.get("embedding_model")
            document.metadata_json = metadata
            await self.session.execute(
                delete(ChunkORM).where(ChunkORM.document_key == document_key)
            )

        for chunk in chunks:
            self.session.add(
                ChunkORM(
                    chunk_id=chunk["chunk_id"],
                    document_key=document_key,
                    content=chunk["content"],
                    chunk_index=chunk["chunk_index"],
                    page_number=chunk.get("page_number"),
                    section_path=chunk.get("section_path", []),
                    char_start=chunk.get("char_start"),
                    char_end=chunk.get("char_end"),
                    content_hash=chunk.get("content_hash"),
                    metadata_json=chunk["metadata"],
                    vector_id=chunk["chunk_id"],
                )
            )

        await self.session.commit()

    async def count_documents(self) -> int:
        result = await self.session.execute(select(DocumentORM.document_key))
        return len(result.all())

    async def list_documents(
        self,
        *,
        query: str | None,
        status: str | None,
        limit: int,
        offset: int,
    ) -> tuple[list[tuple[DocumentORM, int, int]], int, int]:
        filters = self._build_filters(query=query, status=status)

        total = int(
            await self.session.scalar(
                select(func.count(DocumentORM.document_key)).where(*filters)
            )
            or 0
        )
        total_chunks = int(
            await self.session.scalar(
                select(func.count(ChunkORM.chunk_id))
                .select_from(ChunkORM)
                .join(DocumentORM, ChunkORM.document_key == DocumentORM.document_key)
                .where(*filters)
            )
            or 0
        )

        result = await self.session.execute(
            select(
                DocumentORM,
                func.count(ChunkORM.chunk_id).label("indexed_chunks"),
                func.count(func.distinct(ChunkORM.page_number)).label("page_count"),
            )
            .outerjoin(ChunkORM, ChunkORM.document_key == DocumentORM.document_key)
            .where(*filters)
            .group_by(DocumentORM.document_key)
            .order_by(DocumentORM.updated_at.desc(), DocumentORM.document_key.asc())
            .offset(offset)
            .limit(limit)
        )
        documents = [
            (document, int(indexed_chunks or 0), int(page_count or 0))
            for document, indexed_chunks, page_count in result.all()
        ]
        return documents, total, total_chunks

    async def get_document(
        self,
        document_key: str,
        *,
        chunk_limit: int | None = None,
    ) -> tuple[DocumentORM, list[ChunkORM]] | None:
        document = await self.session.get(DocumentORM, document_key)
        if document is None:
            return None

        chunks_query = (
            select(ChunkORM)
            .where(ChunkORM.document_key == document_key)
            .order_by(ChunkORM.chunk_index.asc(), ChunkORM.chunk_id.asc())
        )
        if chunk_limit is not None:
            chunks_query = chunks_query.limit(chunk_limit)
        chunks = list((await self.session.scalars(chunks_query)).all())
        return document, chunks

    async def update_metadata(
        self,
        *,
        document_key: str,
        metadata: dict[str, Any],
    ) -> bool:
        # Use a direct UPDATE instead of relying on the ORM identity-map
        # instance. Ingestion and reindex both update the same document more
        # than once in one request (processing -> indexed); a stale ORM
        # instance can otherwise make the final JSON status look unchanged.
        statement = (
            update(DocumentORM)
            .where(DocumentORM.document_key == document_key)
            .values(
                metadata_json=metadata,
                status=str(metadata.get("status", "active")),
                updated_at=datetime.now(timezone.utc),
            )
        )
        result = await self.session.execute(statement)
        await self.session.commit()
        return bool(result.rowcount)

    async def count_chunks(self, document_key: str) -> int:
        return int(
            await self.session.scalar(
                select(func.count(ChunkORM.chunk_id)).where(
                    ChunkORM.document_key == document_key
                )
            )
            or 0
        )

    async def count_pages(self, document_key: str) -> int:
        return int(
            await self.session.scalar(
                select(func.count(func.distinct(ChunkORM.page_number))).where(
                    ChunkORM.document_key == document_key
                )
            )
            or 0
        )

    async def delete_document(self, document_key: str) -> bool:
        document = await self.session.get(DocumentORM, document_key)
        if document is None:
            return False

        await self.session.execute(
            delete(ChunkORM).where(ChunkORM.document_key == document_key)
        )
        await self.session.execute(
            delete(DocumentORM).where(DocumentORM.document_key == document_key)
        )
        await self.session.commit()
        return True

    @staticmethod
    def _build_filters(*, query: str | None, status: str | None):
        filters = []
        if status:
            filters.append(DocumentORM.status == status)
        if query and query.strip():
            pattern = f"%{query.strip()}%"
            filters.append(
                or_(
                    DocumentORM.title.ilike(pattern),
                    DocumentORM.document_id.ilike(pattern),
                    DocumentORM.document_version.ilike(pattern),
                    DocumentORM.storage_key.ilike(pattern),
                    DocumentORM.source_uri.ilike(pattern),
                )
            )
        return filters
