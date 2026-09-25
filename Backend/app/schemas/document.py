from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.metadata import BankingDocumentMetadata, ChunkInput


class DocumentIngestRequest(BaseModel):
    metadata: BankingDocumentMetadata
    chunks: list[ChunkInput] = Field(min_length=1)


class DocumentIngestResponse(BaseModel):
    document_key: str
    document_id: str
    document_version: str
    indexed_chunks: int


class DocumentUploadResponse(DocumentIngestResponse):
    file_name: str
    content_type: str
    storage_key: str
    source_uri: str
    parsed_characters: int
    parsed_pages: int
    detected_content_type: str
    parser_name: str
    parser_version: str
    parse_warnings: list[str] = Field(default_factory=list)
    metadata_source: Literal["auto", "provided"]
    metadata: BankingDocumentMetadata


class DocumentChunkPreview(BaseModel):
    chunk_id: str
    chunk_index: int
    page_number: int | None = None
    section_path: list[str] = Field(default_factory=list)
    content: str
    char_start: int | None = None
    char_end: int | None = None


class DocumentLibraryItem(BaseModel):
    document_key: str
    document_id: str
    document_version: str
    title: str
    file_name: str
    content_type: str | None = None
    file_size: int | None = Field(default=None, ge=0)
    parsed_pages: int | None = Field(default=None, ge=0)
    indexed_chunks: int = Field(ge=0)
    ingestion_status: Literal["indexed", "processing", "failed"] = "indexed"
    document_type: str
    source_uri: str
    source_system: str
    status: str
    effective_from: date
    effective_to: date | None = None
    parser_name: str | None = None
    parser_version: str | None = None
    embedding_model: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentLibraryResponse(BaseModel):
    documents: list[DocumentLibraryItem]
    total: int
    total_chunks: int
    limit: int
    offset: int


class DocumentDetail(DocumentLibraryItem):
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunks: list[DocumentChunkPreview] = Field(default_factory=list)
    has_file: bool = False
    chunks_returned: int = Field(ge=0)


class DocumentReindexResponse(DocumentIngestResponse):
    ingestion_status: Literal["indexed"] = "indexed"
