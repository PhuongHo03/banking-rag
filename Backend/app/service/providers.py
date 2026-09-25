from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from app.schemas.rag import FinalAnswer, QueryUnderstanding, RetrievedChunk


@dataclass(slots=True)
class AnswerStreamEvent:
    """A visible answer delta plus the parsed result emitted at stream end."""

    text_delta: str = ""
    final: FinalAnswer | None = None


class LLMProvider(Protocol):
    async def extract_document_metadata(
        self,
        filename: str,
        text: str,
    ) -> dict[str, object]: ...

    async def understand_query(
        self,
        question: str,
        history_context: str = "",
        available_institutions: list[dict[str, str]] | None = None,
    ) -> QueryUnderstanding: ...

    async def generate_answer(
        self,
        question: str,
        understanding: QueryUnderstanding,
        chunks: list[RetrievedChunk],
        history_context: str = "",
    ) -> FinalAnswer: ...

    def stream_answer(
        self,
        question: str,
        understanding: QueryUnderstanding,
        chunks: list[RetrievedChunk],
        history_context: str = "",
    ) -> AsyncIterator[AnswerStreamEvent]: ...


class EmbeddingProvider(Protocol):
    async def embed(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    async def rerank(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]: ...
