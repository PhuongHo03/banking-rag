from datetime import date

import pytest

from app.schemas.document import DocumentIngestRequest
from app.schemas.metadata import BankingDocumentMetadata, ChunkInput
from app.service.ingestion_service import IngestionService


class FakeDocumentRepository:
    def __init__(self) -> None:
        self.upsert_metadata = None
        self.updated_metadata = None

    async def upsert_document(self, **kwargs):
        self.upsert_metadata = dict(kwargs["metadata"])

    async def update_metadata(self, *, document_key, metadata):
        self.updated_metadata = metadata
        return True


class FakeVectorRepository:
    async def delete_document(self, document_id, document_version):
        pass

    async def upsert(self, records):
        pass


class FakeEmbedding:
    async def embed(self, text):
        return [1.0, 0.0]


@pytest.mark.asyncio
async def test_ingestion_marks_document_indexed_after_vector_write() -> None:
    repository = FakeDocumentRepository()
    service = IngestionService(repository, FakeVectorRepository(), FakeEmbedding())
    metadata = BankingDocumentMetadata(
        document_id="DOC-1",
        document_version="1",
        title="Test",
        effective_from=date(2026, 1, 1),
        source_uri="s3://bucket/test.txt",
        source_system="upload_api",
    )

    await service.ingest(
        DocumentIngestRequest(
            metadata=metadata,
            chunks=[ChunkInput(content="Nội dung test", chunk_index=0)],
        )
    )

    assert repository.upsert_metadata["ingestion_status"] == "processing"
    assert repository.updated_metadata["ingestion_status"] == "indexed"
    assert repository.updated_metadata["indexed_at"]
