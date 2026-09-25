from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.orm.models import ChatMessageORM, ChatSessionORM, MessageCitationORM


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _session_title(question: str, *, max_chars: int = 80) -> str:
    """Create a readable auto-title without storing the whole first prompt."""

    value = " ".join(question.split())
    if len(value) <= max_chars:
        return value
    boundary = value[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,.;:!?\uFF0C\u3002")
    return f"{boundary or value[: max_chars - 1].rstrip()}\u2026"


class ChatRepository:
    """Persistence for the conversation currently used by the chat UI."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def _locked_session(
        self,
        *,
        session_id: str,
        question: str,
        created_at: datetime,
    ) -> ChatSessionORM:
        """Load a session under a row lock before allocating message numbers."""

        chat_session = await self.session.scalar(
            select(ChatSessionORM)
            .where(ChatSessionORM.session_id == session_id)
            .with_for_update()
        )
        if chat_session is None:
            chat_session = ChatSessionORM(
                session_id=session_id,
                title=_session_title(question),
                created_at=created_at,
            )
            self.session.add(chat_session)
            try:
                await self.session.flush()
            except IntegrityError:
                # Two first requests for a brand-new session can race before
                # either transaction has committed the parent row. Roll back
                # the failed insert, then take the row lock that serializes
                # sequence allocation for the winner's session.
                await self.session.rollback()
                chat_session = await self.session.scalar(
                    select(ChatSessionORM)
                    .where(ChatSessionORM.session_id == session_id)
                    .with_for_update()
                )
                if chat_session is None:
                    raise
        elif not chat_session.title:
            chat_session.title = _session_title(question)
        return chat_session

    async def _next_sequence(self, session_id: str) -> int:
        latest_sequence = await self.session.scalar(
            select(func.coalesce(func.max(ChatMessageORM.sequence_no), -1)).where(
                ChatMessageORM.session_id == session_id
            )
        )
        return (int(latest_sequence) if latest_sequence is not None else -1) + 1

    async def record_user_turn(
        self,
        *,
        session_id: str,
        request_id: str,
        question: str,
        question_created_at: datetime | None = None,
    ) -> None:
        """Persist the user turn before a potentially long model request.

        ``request_id`` makes this operation idempotent across reconnects. The
        assistant row is written later by ``save_exchange``.
        """

        question_at = question_created_at or utc_now()
        chat_session = await self._locked_session(
            session_id=session_id,
            question=question,
            created_at=question_at,
        )
        existing = await self.session.scalar(
            select(ChatMessageORM)
            .where(
                ChatMessageORM.session_id == session_id,
                ChatMessageORM.request_id == request_id,
                ChatMessageORM.role == "user",
            )
            .limit(1)
        )
        if existing is None:
            self.session.add(
                ChatMessageORM(
                    session_id=session_id,
                    request_id=request_id,
                    sequence_no=await self._next_sequence(session_id),
                    role="user",
                    content=question,
                    metadata_json={"request_status": "pending"},
                    created_at=question_at,
                )
            )
        chat_session.updated_at = question_at
        chat_session.last_message_at = question_at
        await self.session.commit()

    async def record_user_turn_detached(
        self,
        *,
        session_id: str,
        request_id: str,
        question: str,
        question_created_at: datetime | None = None,
    ) -> None:
        """Record a user turn using a fresh session after a DB interruption."""

        from app.database.session import SessionFactory

        async with SessionFactory() as session:
            await ChatRepository(session).record_user_turn(
                session_id=session_id,
                request_id=request_id,
                question=question,
                question_created_at=question_created_at,
            )

    async def save_exchange(
        self,
        *,
        session_id: str,
        request_id: str,
        question: str,
        answer: str,
        answerable: bool,
        assistant_metadata: dict[str, Any],
        citations: list[dict[str, Any]],
        question_created_at: datetime | None = None,
        answer_created_at: datetime | None = None,
    ) -> None:
        question_at = question_created_at or utc_now()
        answer_at = answer_created_at or utc_now()
        chat_session = await self._locked_session(
            session_id=session_id,
            question=question,
            created_at=question_at,
        )

        existing_assistant = await self.session.scalar(
            select(ChatMessageORM)
            .where(
                ChatMessageORM.session_id == session_id,
                ChatMessageORM.request_id == request_id,
                ChatMessageORM.role == "assistant",
            )
            .limit(1)
        )
        if existing_assistant is not None:
            return

        chat_session.updated_at = answer_at
        chat_session.last_message_at = answer_at

        user_message = await self.session.scalar(
            select(ChatMessageORM)
            .where(
                ChatMessageORM.session_id == session_id,
                ChatMessageORM.request_id == request_id,
                ChatMessageORM.role == "user",
            )
            .limit(1)
        )
        if user_message is None:
            user_message = ChatMessageORM(
                session_id=session_id,
                request_id=request_id,
                sequence_no=await self._next_sequence(session_id),
                role="user",
                content=question,
                metadata_json={"request_status": "completed"},
                created_at=question_at,
            )
            self.session.add(user_message)
            await self.session.flush()
        next_sequence = await self._next_sequence(session_id)
        assistant_message = ChatMessageORM(
            session_id=session_id,
            request_id=request_id,
            sequence_no=next_sequence,
            role="assistant",
            content=answer,
            answerable=answerable,
            metadata_json=assistant_metadata,
            created_at=answer_at,
        )
        self.session.add(assistant_message)
        await self.session.flush()
        user_metadata = dict(user_message.metadata_json or {})
        user_metadata.update(
            {
                "request_status": "completed",
                "assistant_message_id": assistant_message.message_id,
            }
        )
        user_message.metadata_json = user_metadata

        for citation in citations:
            self.session.add(
                MessageCitationORM(
                    message_id=assistant_message.message_id,
                    chunk_id=citation["chunk_id"],
                    document_id=citation["document_id"],
                    title=citation.get("title"),
                    source_uri=citation.get("source_uri"),
                    score=float(citation["score"]),
                )
            )

        await self.session.commit()

    async def save_exchange_detached(
        self,
        *,
        session_id: str,
        request_id: str,
        question: str,
        answer: str,
        answerable: bool,
        assistant_metadata: dict[str, Any],
        citations: list[dict[str, Any]],
        question_created_at: datetime | None = None,
        answer_created_at: datetime | None = None,
    ) -> None:
        """Retry an exchange on a fresh SQLAlchemy session.

        A timeout/cancellation can leave the request-scoped session in a
        failed transaction state. Retrying through that same object is unsafe;
        use a new session and retain the request-id idempotency check in
        ``save_exchange``.
        """

        from app.database.session import SessionFactory

        async with SessionFactory() as session:
            await ChatRepository(session).save_exchange(
                session_id=session_id,
                request_id=request_id,
                question=question,
                answer=answer,
                answerable=answerable,
                assistant_metadata=assistant_metadata,
                citations=citations,
                question_created_at=question_created_at,
                answer_created_at=answer_created_at,
            )

    async def mark_request_status(
        self,
        *,
        session_id: str,
        request_id: str,
        status: str,
    ) -> None:
        """Record cancellation/failure without manufacturing an assistant answer."""

        user_message = await self.session.scalar(
            select(ChatMessageORM)
            .where(
                ChatMessageORM.session_id == session_id,
                ChatMessageORM.request_id == request_id,
                ChatMessageORM.role == "user",
            )
            .limit(1)
        )
        if user_message is None:
            return
        metadata = dict(user_message.metadata_json or {})
        metadata["request_status"] = status
        user_message.metadata_json = metadata
        await self.session.commit()

    async def mark_request_status_detached(
        self,
        *,
        session_id: str,
        request_id: str,
        status: str,
    ) -> None:
        """Persist a terminal status using a fresh DB session.

        A client disconnect cancels the request task and can also invalidate
        the request-scoped asyncpg connection while FastAPI is unwinding its
        dependency stack. Cancellation bookkeeping therefore cannot rely on
        that same SQLAlchemy session; a short-lived independent session keeps
        the already-recorded user turn observable as cancelled/failed.
        """

        from app.database.session import SessionFactory

        async with SessionFactory() as session:
            await ChatRepository(session).mark_request_status(
                session_id=session_id,
                request_id=request_id,
                status=status,
            )

    async def save_partial_exchange(
        self,
        *,
        session_id: str,
        request_id: str,
        question: str,
        answer: str,
        assistant_metadata: dict[str, Any],
        question_created_at: datetime | None = None,
        answer_created_at: datetime | None = None,
    ) -> None:
        """Persist text emitted before a client cancellation.

        A partial assistant row is explicitly non-answerable and carries a
        cancelled execution status, so history readers never treat it as
        verified evidence. The user row remains visible and terminally
        cancelled; retries remain idempotent by request_id.
        """

        question_at = question_created_at or utc_now()
        answer_at = answer_created_at or utc_now()
        chat_session = await self._locked_session(
            session_id=session_id,
            question=question,
            created_at=question_at,
        )
        existing_assistant = await self.session.scalar(
            select(ChatMessageORM)
            .where(
                ChatMessageORM.session_id == session_id,
                ChatMessageORM.request_id == request_id,
                ChatMessageORM.role == "assistant",
            )
            .limit(1)
        )
        if existing_assistant is not None:
            return

        user_message = await self.session.scalar(
            select(ChatMessageORM)
            .where(
                ChatMessageORM.session_id == session_id,
                ChatMessageORM.request_id == request_id,
                ChatMessageORM.role == "user",
            )
            .limit(1)
        )
        if user_message is None:
            user_message = ChatMessageORM(
                session_id=session_id,
                request_id=request_id,
                sequence_no=await self._next_sequence(session_id),
                role="user",
                content=question,
                metadata_json={"request_status": "cancelled"},
                created_at=question_at,
            )
            self.session.add(user_message)
            await self.session.flush()

        metadata = dict(assistant_metadata)
        metadata.setdefault("execution_status", "cancelled")
        metadata.setdefault("partial", True)
        assistant_message = ChatMessageORM(
            session_id=session_id,
            request_id=request_id,
            sequence_no=await self._next_sequence(session_id),
            role="assistant",
            content=answer,
            answerable=False,
            metadata_json=metadata,
            created_at=answer_at,
        )
        self.session.add(assistant_message)
        await self.session.flush()
        user_metadata = dict(user_message.metadata_json or {})
        user_metadata.update(
            {
                "request_status": "cancelled",
                "partial_assistant_message_id": assistant_message.message_id,
            }
        )
        user_message.metadata_json = user_metadata
        chat_session.updated_at = answer_at
        chat_session.last_message_at = answer_at
        await self.session.commit()

    async def save_partial_exchange_detached(
        self,
        *,
        session_id: str,
        request_id: str,
        question: str,
        answer: str,
        assistant_metadata: dict[str, Any],
        question_created_at: datetime | None = None,
        answer_created_at: datetime | None = None,
    ) -> None:
        """Run partial persistence on a fresh session after disconnect."""

        from app.database.session import SessionFactory

        async with SessionFactory() as session:
            await ChatRepository(session).save_partial_exchange(
                session_id=session_id,
                request_id=request_id,
                question=question,
                answer=answer,
                assistant_metadata=assistant_metadata,
                question_created_at=question_created_at,
                answer_created_at=answer_created_at,
            )

    async def list_sessions(
        self,
        *,
        limit: int,
        offset: int,
    ) -> tuple[list[tuple[ChatSessionORM, int]], int]:
        total = int(
            await self.session.scalar(
                select(func.count()).select_from(ChatSessionORM)
            )
            or 0
        )

        message_count = (
            select(func.count(ChatMessageORM.message_id))
            .where(ChatMessageORM.session_id == ChatSessionORM.session_id)
            .correlate(ChatSessionORM)
            .scalar_subquery()
        )
        result = await self.session.execute(
            select(ChatSessionORM, message_count.label("message_count"))
            .order_by(
                ChatSessionORM.last_message_at.desc().nullslast(),
                ChatSessionORM.updated_at.desc(),
            )
            .offset(offset)
            .limit(limit)
        )
        sessions = [
            (chat_session, int(message_count_value or 0))
            for chat_session, message_count_value in result.all()
        ]
        return sessions, total

    async def get_session(
        self,
        session_id: str,
    ) -> tuple[ChatSessionORM, list[ChatMessageORM], dict[str, list[MessageCitationORM]]] | None:
        chat_session = await self.session.get(ChatSessionORM, session_id)
        if chat_session is None:
            return None

        messages = list(
            (
                await self.session.execute(
                    select(ChatMessageORM)
                    .where(ChatMessageORM.session_id == session_id)
                    .order_by(ChatMessageORM.sequence_no)
                )
            ).scalars()
        )
        message_ids = [message.message_id for message in messages]
        citations_by_message: dict[str, list[MessageCitationORM]] = {
            message_id: [] for message_id in message_ids
        }
        if message_ids:
            citations = (
                await self.session.execute(
                    select(MessageCitationORM).where(
                        MessageCitationORM.message_id.in_(message_ids)
                    )
                )
            ).scalars()
            for citation in citations:
                citations_by_message.setdefault(citation.message_id, []).append(citation)

        return chat_session, messages, citations_by_message

    async def get_recent_messages(
        self,
        session_id: str,
        *,
        limit: int = 1000,
    ) -> list[ChatMessageORM]:
        """Return prior messages in chronological order for RAG context.

        The current exchange is not persisted until the RAG response finishes,
        so this query naturally returns only history that precedes the current
        question.
        """

        messages = list(
            (
                await self.session.execute(
                    select(ChatMessageORM)
                    .where(ChatMessageORM.session_id == session_id)
                    .order_by(ChatMessageORM.sequence_no.desc())
                    .limit(limit)
                )
            ).scalars()
        )
        return list(reversed(messages))

    async def rename_session(self, session_id: str, title: str) -> ChatSessionORM | None:
        chat_session = await self.session.get(ChatSessionORM, session_id)
        if chat_session is None:
            return None

        chat_session.title = title
        chat_session.updated_at = utc_now()
        await self.session.commit()
        return chat_session

    async def count_messages(self, session_id: str) -> int:
        return int(
            await self.session.scalar(
                select(func.count(ChatMessageORM.message_id)).where(
                    ChatMessageORM.session_id == session_id
                )
            )
            or 0
        )

    async def delete_session(self, session_id: str) -> bool:
        message_ids = list(
            (
                await self.session.execute(
                    select(ChatMessageORM.message_id).where(
                        ChatMessageORM.session_id == session_id
                    )
                )
            ).scalars()
        )
        if message_ids:
            await self.session.execute(
                delete(MessageCitationORM).where(
                    MessageCitationORM.message_id.in_(message_ids)
                )
            )
            await self.session.execute(
                delete(ChatMessageORM).where(ChatMessageORM.session_id == session_id)
            )

        result = await self.session.execute(
            delete(ChatSessionORM).where(ChatSessionORM.session_id == session_id)
        )
        await self.session.commit()
        return bool(result.rowcount)
