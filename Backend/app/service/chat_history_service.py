from __future__ import annotations

from typing import Any

from app.repos.chat_repository import ChatRepository
from app.schemas.chat import (
    ChatHistoryMessage,
    ChatSessionDetail,
    ChatSessionListResponse,
    ChatSessionSummary,
)
from app.schemas.rag import Citation


class ChatHistoryService:
    def __init__(self, repository: ChatRepository) -> None:
        self.repository = repository

    async def list_sessions(self, *, limit: int, offset: int) -> ChatSessionListResponse:
        sessions, total = await self.repository.list_sessions(
            limit=limit,
            offset=offset,
        )
        return ChatSessionListResponse(
            sessions=[
                self._to_summary(chat_session, message_count)
                for chat_session, message_count in sessions
            ],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def get_session(self, session_id: str) -> ChatSessionDetail | None:
        result = await self.repository.get_session(session_id)
        if result is None:
            return None

        chat_session, messages, citations_by_message = result
        return ChatSessionDetail(
            **self._to_summary(chat_session, len(messages)).model_dump(),
            messages=[
                ChatHistoryMessage(
                    message_id=message.message_id,
                    request_id=message.request_id,
                    sequence_no=message.sequence_no,
                    role=message.role,
                    content=message.content,
                    answerable=message.answerable,
                    metadata=message.metadata_json,
                    created_at=message.created_at,
                    citations=[
                        Citation(
                            chunk_id=citation.chunk_id,
                            document_id=citation.document_id,
                            title=citation.title,
                            source_uri=citation.source_uri,
                            filename=self._citation_detail(
                                message, citation.chunk_id, "filename"
                            ),
                            page_number=self._citation_detail(
                                message, citation.chunk_id, "page_number"
                            ),
                            section_path=self._citation_section_path(
                                message, citation.chunk_id
                            ),
                            snippet=self._citation_detail(
                                message, citation.chunk_id, "snippet"
                            ),
                            score=citation.score,
                        )
                        for citation in citations_by_message.get(message.message_id, [])
                    ],
                )
                for message in messages
            ],
        )

    @staticmethod
    def _citation_details(message) -> dict[str, dict[str, Any]]:
        metadata = message.metadata_json
        if not isinstance(metadata, dict):
            return {}

        raw_citations = metadata.get("citations")
        if not isinstance(raw_citations, list):
            return {}

        result: dict[str, dict[str, Any]] = {}
        for item in raw_citations:
            if not isinstance(item, dict):
                continue
            chunk_id = item.get("chunk_id")
            if isinstance(chunk_id, str) and chunk_id:
                result[chunk_id] = item
        return result

    @classmethod
    def _citation_detail(
        cls,
        message,
        chunk_id: str,
        field: str,
    ) -> Any:
        return cls._citation_details(message).get(chunk_id, {}).get(field)

    @classmethod
    def _citation_section_path(cls, message, chunk_id: str) -> list[str]:
        value = cls._citation_detail(message, chunk_id, "section_path")
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, str) and item.strip()]

    async def delete_session(self, session_id: str) -> bool:
        return await self.repository.delete_session(session_id)

    async def rename_session(
        self,
        session_id: str,
        title: str,
    ) -> ChatSessionSummary | None:
        chat_session = await self.repository.rename_session(session_id, title)
        if chat_session is None:
            return None
        message_count = await self.repository.count_messages(session_id)
        return self._to_summary(chat_session, message_count)

    @staticmethod
    def _to_summary(chat_session, message_count: int) -> ChatSessionSummary:
        return ChatSessionSummary(
            session_id=chat_session.session_id,
            title=chat_session.title,
            created_at=chat_session.created_at,
            updated_at=chat_session.updated_at,
            last_message_at=chat_session.last_message_at,
            message_count=message_count,
        )
