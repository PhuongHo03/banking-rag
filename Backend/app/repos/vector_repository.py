from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol

from app.schemas.metadata import MetadataFilter


@dataclass(slots=True)
class VectorRecord:
    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any]
    vector: list[float]


@dataclass(slots=True)
class VectorSearchResult:
    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any]
    score: float


class VectorRepository(Protocol):
    async def upsert(self, records: list[VectorRecord]) -> None: ...

    async def delete_document(self, document_id: str, document_version: str) -> None: ...

    async def search(
        self,
        vector: list[float],
        filters: list[MetadataFilter],
        limit: int,
        as_of_date: date | None = None,
    ) -> list[VectorSearchResult]: ...

    async def keyword_search(
        self,
        query: str,
        filters: list[MetadataFilter],
        limit: int,
        as_of_date: date | None = None,
    ) -> list[VectorSearchResult]: ...

    async def expand_neighbors(
        self,
        seed_chunk_ids: list[str],
        radius: int,
        limit: int,
    ) -> list[VectorSearchResult]: ...

    async def list_institutions(self) -> list[dict[str, str]]: ...


def _as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _matches_filter(metadata: dict[str, Any], item: MetadataFilter) -> bool:
    actual = metadata.get(item.field)
    expected = item.value

    if actual is None:
        return False

    if item.operator == "eq":
        if isinstance(actual, list):
            return expected in actual or "all" in actual
        return actual == expected

    if item.operator == "in":
        expected_values = expected if isinstance(expected, list) else [expected]
        if isinstance(actual, list):
            return bool(set(actual).intersection(expected_values)) or "all" in actual
        return actual in expected_values

    if item.operator == "contains":
        if isinstance(actual, list):
            return expected in actual
        return str(expected).lower() in str(actual).lower()

    if item.operator in {"gte", "lte"}:
        actual_date = _as_date(actual)
        expected_date = _as_date(expected)
        left: Any = actual_date if actual_date and expected_date else actual
        right: Any = expected_date if actual_date and expected_date else expected
        if item.operator == "gte":
            return left >= right
        return left <= right

    return False


def _is_current(metadata: dict[str, Any], as_of_date: date | None) -> bool:
    if as_of_date is None:
        return True
    effective_from = _as_date(metadata.get("effective_from"))
    effective_to = _as_date(metadata.get("effective_to"))
    if effective_from and effective_from > as_of_date:
        return False
    if effective_to and effective_to < as_of_date:
        return False
    return True


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


_LEXICAL_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.IGNORECASE)
_LEXICAL_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "bao", "bằng", "bị", "báo", "các",
    "cho", "có", "của", "câu", "đang", "đã", "được", "gì", "gồm", "hay", "how",
    "in", "is", "là", "nào", "những", "of", "on", "or", "ra", "sao", "the", "thế",
    "thì", "trong", "từ", "và", "về", "what", "which", "with", "để", "này", "này",
}


def _lexical_tokens(value: str) -> set[str]:
    return {
        token.lower()
        for token in _LEXICAL_TOKEN_RE.findall(value)
        if len(token) >= 2 and token.lower() not in _LEXICAL_STOPWORDS
    }


def _lexical_score(query: str, content: str, metadata: dict[str, Any]) -> float:
    query_tokens = _lexical_tokens(query)
    if not query_tokens:
        return 0.0

    title = " ".join(
        str(metadata.get(field) or "")
        for field in ("title", "original_filename", "storage_key", "source_uri")
    )
    body_tokens = _lexical_tokens(content)
    title_tokens = _lexical_tokens(title)
    body_hits = len(query_tokens.intersection(body_tokens))
    title_hits = len(query_tokens.intersection(title_tokens))
    normalized_query = " ".join(query.lower().split())
    normalized_text = " ".join(f"{title} {content}".lower().split())
    phrase_bonus = (
        0.25
        if len(normalized_query) >= 6 and normalized_query in normalized_text
        else 0.0
    )

    # Body evidence is primary; title/filename matches receive a modest boost
    # so questions naming an uploaded report can reach the reranker.
    return (body_hits / len(query_tokens)) + (0.5 * title_hits / len(query_tokens)) + phrase_bonus


class InMemoryVectorRepository:
    """Local vector repository for development and tests.

    Production uses Milvus without changing the RAG service.
    """

    def __init__(self) -> None:
        self._records: dict[str, VectorRecord] = {}

    async def upsert(self, records: list[VectorRecord]) -> None:
        for record in records:
            self._records[record.chunk_id] = record

    async def delete_document(self, document_id: str, document_version: str) -> None:
        to_delete = [
            chunk_id
            for chunk_id, record in self._records.items()
            if record.document_id == document_id
            and record.metadata.get("document_version") == document_version
        ]
        for chunk_id in to_delete:
            del self._records[chunk_id]

    async def search(
        self,
        vector: list[float],
        filters: list[MetadataFilter],
        limit: int,
        as_of_date: date | None = None,
    ) -> list[VectorSearchResult]:
        results: list[VectorSearchResult] = []
        for record in self._records.values():
            if not all(_matches_filter(record.metadata, item) for item in filters):
                continue
            if not _is_current(record.metadata, as_of_date):
                continue
            results.append(
                VectorSearchResult(
                    chunk_id=record.chunk_id,
                    document_id=record.document_id,
                    content=record.content,
                    metadata=record.metadata,
                    score=_cosine_similarity(vector, record.vector),
                )
            )
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:limit]

    async def keyword_search(
        self,
        query: str,
        filters: list[MetadataFilter],
        limit: int,
        as_of_date: date | None = None,
    ) -> list[VectorSearchResult]:
        results: list[VectorSearchResult] = []
        for record in self._records.values():
            if not all(_matches_filter(record.metadata, item) for item in filters):
                continue
            if not _is_current(record.metadata, as_of_date):
                continue
            score = _lexical_score(query, record.content, record.metadata)
            if score <= 0.0:
                continue
            results.append(
                VectorSearchResult(
                    chunk_id=record.chunk_id,
                    document_id=record.document_id,
                    content=record.content,
                    metadata=record.metadata,
                    score=score,
                )
            )
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:limit]

    async def expand_neighbors(
        self,
        seed_chunk_ids: list[str],
        radius: int,
        limit: int,
    ) -> list[VectorSearchResult]:
        seeds = [self._records[item] for item in seed_chunk_ids if item in self._records]
        seed_positions = {
            (record.document_id, int(record.metadata.get("chunk_index", -1))): rank
            for rank, record in enumerate(seeds)
        }
        wanted: list[tuple[int, int, VectorRecord]] = []
        for record in self._records.values():
            try:
                index = int(record.metadata.get("chunk_index"))
            except (TypeError, ValueError):
                continue
            ranks = [
                rank
                for (document_id, seed_index), rank in seed_positions.items()
                if document_id == record.document_id
                and abs(index - seed_index) <= radius
            ]
            if ranks:
                wanted.append((min(ranks), index, record))
        wanted.sort(key=lambda item: (item[0], item[1], item[2].chunk_id))
        return [
            VectorSearchResult(
                chunk_id=record.chunk_id,
                document_id=record.document_id,
                content=record.content,
                metadata=record.metadata,
                score=0.0,
            )
            for _, _, record in wanted[:limit]
        ]

    async def list_institutions(self) -> list[dict[str, str]]:
        values: dict[str, dict[str, str]] = {}
        for record in self._records.values():
            institution_id = str(record.metadata.get("institution_id") or "").strip()
            if not institution_id or institution_id == "unknown":
                continue
            entry = values.setdefault(
                institution_id,
                {
                    "name": str(record.metadata.get("institution_name") or institution_id),
                    "institution_type": "unknown",
                },
            )
            kind = str(record.metadata.get("institution_type") or "unknown").strip()
            if kind != "unknown":
                entry["institution_type"] = kind
        return [
            {"id": institution_id, **values[institution_id]}
            for institution_id in sorted(values)
        ]

    @property
    def size(self) -> int:
        return len(self._records)
