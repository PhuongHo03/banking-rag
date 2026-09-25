from __future__ import annotations

import hashlib
import math
import re
from collections.abc import AsyncIterator, Iterable

from app.schemas.metadata import MetadataFilter
from app.schemas.rag import FinalAnswer, QueryUnderstanding, RetrievedChunk
from app.service.providers import AnswerStreamEvent

TOKEN_PATTERN = re.compile(r"[\wÀ-ỹ]+", re.UNICODE)
STOPWORDS = {
    "là",
    "có",
    "bao",
    "nhiêu",
    "của",
    "và",
    "thì",
    "từ",
    "này",
    "cho",
    "với",
    "một",
    "những",
    "các",
    "được",
    "trong",
    "tôi",
    "mình",
    "xin",
    "hỏi",
}


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


class HashEmbeddingProvider:
    """Deterministic local embedding for development only.

    It keeps the API runnable without a model/API key. Replace it with an
    actual multilingual embedding provider in production.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    async def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        tokens = tokenize(text)
        if not tokens:
            return vector
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


def _overlap_score(question: str, content: str) -> float:
    query_tokens = set(tokenize(question)) - STOPWORDS
    content_tokens = set(tokenize(content))
    if not query_tokens:
        return 0.0
    return len(query_tokens.intersection(content_tokens)) / len(query_tokens)


def _metadata_values(chunks: Iterable[RetrievedChunk], field: str) -> list[str]:
    values: set[str] = set()
    for chunk in chunks:
        raw_value = chunk.metadata.get(field)
        if isinstance(raw_value, list):
            values.update(str(value) for value in raw_value if value != "all")
        elif raw_value:
            values.add(str(raw_value))
    return sorted(values)


def _question_mentions_dimension(question: str, field: str, values: list[str]) -> bool:
    normalized = question.lower()
    synonyms = {
        "channel": {
            "mobile_banking": ["mobile", "ứng dụng", "app"],
            "internet_banking": ["internet banking", "ibanking", "web"],
            "branch": ["quầy", "chi nhánh"],
            "atm": ["atm"],
            "pos": ["pos"],
        },
        "customer_segment": {
            "individual": ["cá nhân"],
            "sme": ["sme", "doanh nghiệp vừa và nhỏ"],
            "corporate": ["doanh nghiệp", "corporate"],
        },
        "currency": {},
    }
    if field == "currency":
        return any(value.lower() in normalized for value in values)
    return any(
        synonym in normalized
        for value in values
        for synonym in synonyms.get(field, {}).get(value, [value])
    )


def _missing_information_from_context(
    question: str,
    understanding: QueryUnderstanding,
    chunks: list[RetrievedChunk],
) -> list[str]:
    if understanding.answer_mode == "count" and understanding.intent == "count_entities":
        if any(
            item.value == "card"
            for item in understanding.filters
            if item.field == "product_family"
        ):
            return ["count_semantics"]

    for field in ("channel", "customer_segment", "currency"):
        values = _metadata_values(chunks, field)
        if len(values) > 1 and not _question_mentions_dimension(question, field, values):
            return [field]

    if not chunks:
        if any(
            item.value == "card"
            for item in understanding.filters
            if item.field == "product_family"
        ):
            return ["card_scope"]
        if any(
            item.value == "fee"
            for item in understanding.filters
            if item.field == "service_scope"
        ):
            return ["transaction_scope"]
        return ["retrieval_scope"]

    return ["answer_scope"]


class LexicalReranker:
    """Local reranker fallback; replace with a cross-encoder/API in production."""

    async def rerank(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        for chunk in chunks:
            lexical = _overlap_score(question, chunk.content)
            retrieval = max(0.0, min(1.0, chunk.retrieval_score))
            # The local hash embedding is only a development fallback and can
            # produce a positive collision score for unrelated text. Require
            # lexical evidence here so the local mode can abstain safely.
            chunk.rerank_score = 0.75 * lexical + 0.25 * retrieval if lexical else 0.0
        return sorted(chunks, key=lambda item: item.rerank_score, reverse=True)


class HeuristicLLMProvider:
    """Local provider used for smoke tests and development.

    The production replacement should be an LLM adapter that returns the
    same Pydantic contracts.
    """

    async def extract_document_metadata(
        self,
        filename: str,
        text: str,
    ) -> dict[str, object]:
        normalized = f"{filename} {text}".lower()
        extracted: dict[str, object] = {
            "language": "vi",
            "market": "VN",
            "status": "active",
            "access_level": "public",
        }
        if "thẻ" in normalized or "card" in normalized:
            extracted["domain"] = ["card"]
            extracted["product_family"] = "card"
        if "phí" in normalized or "fee" in normalized:
            extracted["service_scope"] = ["fee"]
        if "lãi suất" in normalized or "interest" in normalized:
            extracted["service_scope"] = ["rate"]
        if "chuyển khoản" in normalized or "transfer" in normalized:
            extracted["domain"] = ["transfer"]
            extracted["product_family"] = "transfer"
        return extracted

    async def understand_query(
        self,
        question: str,
        history_context: str = "",
        available_institutions: list[dict[str, str]] | None = None,
    ) -> QueryUnderstanding:
        normalized = question.lower()
        keywords: list[str] = []
        filters: list[MetadataFilter] = []
        confidence: dict[str, float] = {}

        if "thẻ" in normalized:
            keywords.extend(["sản phẩm thẻ", "thẻ ngân hàng"])
            filters.append(MetadataFilter(field="product_family", operator="eq", value="card"))
            confidence["product_family"] = 0.98
        if "phí" in normalized or "chi phí" in normalized:
            keywords.append("phí dịch vụ")
            filters.append(MetadataFilter(field="service_scope", operator="contains", value="fee"))
            confidence["service_scope"] = 0.96
        if "chuyển khoản" in normalized or "chuyển tiền" in normalized:
            keywords.append("chuyển khoản")
            filters.append(MetadataFilter(field="domain", operator="contains", value="transfer"))
            confidence["domain"] = 0.96
        if "lãi suất" in normalized:
            keywords.append("lãi suất")
            filters.append(MetadataFilter(field="service_scope", operator="contains", value="rate"))
            confidence["service_scope"] = 0.96

        year_match = re.search(r"(?:từ|sau|kể từ)\s+năm?\s*(20\d{2})", normalized)
        if year_match:
            year = year_match.group(1)
            keywords.append(f"từ năm {year}")
            filters.append(
                MetadataFilter(
                    field="effective_from",
                    operator="gte",
                    value=f"{year}-01-01",
                )
            )
            confidence["effective_from"] = 0.90

        if not keywords:
            keywords = [token for token in tokenize(question) if token not in STOPWORDS][:12]

        if "bao nhiêu" in normalized or "số lượng" in normalized:
            answer_mode = "count"
            intent = "count_entities"
        elif "liệt kê" in normalized or "danh sách" in normalized:
            answer_mode = "list"
            intent = "list_entities"
        elif "so sánh" in normalized or "khác nhau" in normalized:
            answer_mode = "compare"
            intent = "compare_entities"
        else:
            answer_mode = "answer"
            intent = "banking_knowledge_question"

        embedding_text = " ".join(
            [intent.replace("_", " "), *keywords]
        ).strip()

        return QueryUnderstanding(
            original_question=question,
            resolved_question=question,
            intent=intent,
            route="rag",
            keywords=list(dict.fromkeys(keywords)),
            embedding_text=embedding_text or question,
            rerank_text=question,
            filters=filters,
            filter_confidence=confidence,
            answer_mode=answer_mode,
        )

    async def generate_answer(
        self,
        question: str,
        understanding: QueryUnderstanding,
        chunks: list[RetrievedChunk],
        history_context: str = "",
    ) -> FinalAnswer:
        if not chunks or max((chunk.rerank_score for chunk in chunks), default=0.0) <= 0.0:
            return FinalAnswer(
                answerable=False,
                missing_information=_missing_information_from_context(
                    question, understanding, chunks
                ),
            )

        for field in ("channel", "customer_segment", "currency"):
            values = _metadata_values(chunks, field)
            if len(values) > 1 and not _question_mentions_dimension(question, field, values):
                return FinalAnswer(
                    answerable=False,
                    missing_information=_missing_information_from_context(
                        question, understanding, chunks
                    ),
                )

        if understanding.answer_mode == "count":
            product_codes = distinct_values(chunks, "product_code")
            if not product_codes:
                return FinalAnswer(
                    answerable=False,
                    missing_information=_missing_information_from_context(
                        question, understanding, chunks
                    ),
                )

        excerpts = [chunk.content[:700].strip() for chunk in chunks[:3] if chunk.content.strip()]

        return FinalAnswer(
            answerable=True,
            answer="\n\n".join(excerpts) or None,
            used_source_ids=[chunk.chunk_id for chunk in chunks if chunk.chunk_id],
            coverage_status="complete",
        )

    async def stream_answer(
        self,
        question: str,
        understanding: QueryUnderstanding,
        chunks: list[RetrievedChunk],
        history_context: str = "",
    ) -> AsyncIterator[AnswerStreamEvent]:
        # The local smoke-test provider does not consume history. Keep this
        # call compatible with small test subclasses that override the old
        # three-argument method.
        final = await self.generate_answer(question, understanding, chunks)
        visible_text = final.answer if final.answerable else final.follow_up_question
        if visible_text:
            yield AnswerStreamEvent(text_delta=visible_text)
        yield AnswerStreamEvent(final=final)


def distinct_values(chunks: Iterable[RetrievedChunk], field: str) -> set[str]:
    values: set[str] = set()
    for chunk in chunks:
        value = chunk.metadata.get(field)
        if value:
            values.add(str(value))
    return values
