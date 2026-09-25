from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.rag import Citation


class ChatSessionSummary(BaseModel):
    session_id: str
    title: str | None = None
    created_at: datetime
    updated_at: datetime
    last_message_at: datetime | None = None
    message_count: int = Field(default=0, ge=0)


class ChatSessionRenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=500)

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("title must not be empty")
        return value


class ChatHistoryMessage(BaseModel):
    message_id: str
    request_id: str | None = None
    sequence_no: int = Field(ge=0)
    role: Literal["user", "assistant"]
    content: str
    answerable: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    citations: list[Citation] = Field(default_factory=list)


class ChatSessionDetail(ChatSessionSummary):
    messages: list[ChatHistoryMessage] = Field(default_factory=list)


class ChatSessionListResponse(BaseModel):
    sessions: list[ChatSessionSummary] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
