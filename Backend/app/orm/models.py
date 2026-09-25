from datetime import date, datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.orm.base import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid4())


class DocumentORM(Base):
    """Canonical document registry owned by the ingestion pipeline.

    Milvus stores the searchable vector copy. PostgreSQL keeps the document
    identity, version and source metadata so that ingestion can be audited and
    chunks can be re-indexed when the vector index or embedding model changes.
    """

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "document_version",
            name="uq_documents_document_id_version",
        ),
        Index("ix_documents_status_effective_from", "status", "effective_from"),
    )

    document_key: Mapped[str] = mapped_column(String(300), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(200), index=True, nullable=False)
    document_version: Mapped[str] = mapped_column(String(100), nullable=False)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    document_type: Mapped[str] = mapped_column(String(80), nullable=False, default="other")
    source_uri: Mapped[str] = mapped_column(String(1000), nullable=False)
    source_system: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="active")
    effective_from: Mapped[date] = mapped_column(Date, nullable=False)
    effective_to: Mapped[date | None] = mapped_column(Date, nullable=True)
    storage_key: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    content_hash: Mapped[str | None] = mapped_column(String(200), nullable=True)
    ingestion_batch_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    parser_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    parser_version: Mapped[str | None] = mapped_column(String(100), nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    chunks: Mapped[list["ChunkORM"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )


class ChunkORM(Base):
    """PostgreSQL copy of parsed chunks; the vector lives in Milvus."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        Index("ix_document_chunks_document_position", "document_key", "chunk_index"),
    )

    chunk_id: Mapped[str] = mapped_column(String(350), primary_key=True)
    document_key: Mapped[str] = mapped_column(
        ForeignKey("documents.document_key", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_path: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    char_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content_hash: Mapped[str | None] = mapped_column(String(200), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    vector_id: Mapped[str] = mapped_column(String(350), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    document: Mapped[DocumentORM] = relationship(back_populates="chunks")


class ChatSessionORM(Base):
    """A conversation shown by the frontend."""

    __tablename__ = "chat_sessions"

    session_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    user_id: Mapped[str | None] = mapped_column(String(200), index=True, nullable=True)
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )
    last_message_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    messages: Mapped[list["ChatMessageORM"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ChatMessageORM.sequence_no",
    )


class ChatMessageORM(Base):
    """User and assistant messages persisted for history and audit."""

    __tablename__ = "chat_messages"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "sequence_no",
            name="uq_chat_messages_session_sequence",
        ),
        Index("ix_chat_messages_session_created", "session_id", "created_at"),
    )

    message_id: Mapped[str] = mapped_column(String(100), primary_key=True, default=new_id)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("chat_sessions.session_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    request_id: Mapped[str | None] = mapped_column(String(100), index=True, nullable=True)
    sequence_no: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    answerable: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    session: Mapped[ChatSessionORM] = relationship(back_populates="messages")
    citations: Mapped[list["MessageCitationORM"]] = relationship(
        back_populates="message",
        cascade="all, delete-orphan",
    )


class MessageCitationORM(Base):
    """Sources attached to an assistant message in the chat history."""

    __tablename__ = "message_citations"
    __table_args__ = (
        Index("ix_message_citations_message", "message_id"),
    )

    citation_id: Mapped[str] = mapped_column(String(100), primary_key=True, default=new_id)
    message_id: Mapped[str] = mapped_column(
        ForeignKey("chat_messages.message_id", ondelete="CASCADE"),
        nullable=False,
    )
    chunk_id: Mapped[str] = mapped_column(String(350), nullable=False)
    document_id: Mapped[str] = mapped_column(String(200), nullable=False)
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    source_uri: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    score: Mapped[float] = mapped_column(Float, nullable=False)

    message: Mapped[ChatMessageORM] = relationship(back_populates="citations")
