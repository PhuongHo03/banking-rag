from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from time import perf_counter
from uuid import uuid4

from app.config import Settings
from app.repos.chat_repository import ChatRepository
from app.repos.vector_repository import VectorRepository, VectorSearchResult
from app.schemas.metadata import MetadataFilter
from app.schemas.rag import (
    Citation,
    FinalAnswer,
    QueryUnderstanding,
    RagQueryRequest,
    RagQueryResponse,
    RetrievedChunk,
)
from app.service.filter_service import build_retrieval_filters
from app.service.institution_catalog import canonical_institutions
from app.service.providers import (
    AnswerStreamEvent,
    EmbeddingProvider,
    LLMProvider,
    Reranker,
)

logger = logging.getLogger("app.rag")

_CATALOG_METADATA_LEAK = re.compile(
    r"\s*\(?\s*(?:target_kind|institution_type|unknown_type_count|"
    r"completeness|catalog_data)\s*(?::|=|\bis\b|\blà\b)\s*"
    r"[^,;\n\)]*(?:\)|,)?",
    re.IGNORECASE,
)
_ANSWER_CONTRACT_LEAK = re.compile(
    r"(?im)(?:^|[\s(\[])"
    r"(?:answerable|able|answer|anwser|follow_up_question|clarification_options|"
    r"missing_information|coverage_status|used_source_ids|covered_facet_ids|"
    r"missing_facet_ids)\s*[:=]"
)


@dataclass(slots=True)
class RetrievalResult:
    understanding: QueryUnderstanding
    filters: list[MetadataFilter]
    embedding_vector: list[float]
    candidates: list[VectorSearchResult]
    ranked_chunks: list[RetrievedChunk]
    selected_chunks: list[RetrievedChunk]
    context_token_estimate: int
    retrieval_status: str = "ok"
    rerank_status: str = "ok"
    relaxation_reason: str | None = None


class RagService:
    def __init__(
        self,
        settings: Settings,
        llm: LLMProvider,
        embedding: EmbeddingProvider,
        reranker: Reranker,
        vector_repository: VectorRepository,
        chat_repository: ChatRepository | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.embedding = embedding
        self.reranker = reranker
        self.vector_repository = vector_repository
        self.chat_repository = chat_repository
        self._reranker_admission = asyncio.Semaphore(settings.reranker_max_concurrency)
        self._answer_admission = asyncio.Semaphore(settings.llm_answer_max_concurrency)
        self._planner_admission = asyncio.Semaphore(settings.llm_planner_max_concurrency)

    async def query(self, request: RagQueryRequest) -> RagQueryResponse:
        request_id = str(uuid4())
        session_id = request.session_id or str(uuid4())
        question_at = datetime.now(timezone.utc)
        started = perf_counter()
        self._log_start(request_id)
        # Stage/network providers retain their own connection and idle
        # timeouts. A single elapsed-time budget must not cancel a healthy
        # answer after planner/retrieval consumed most of the request.
        history = await self._load_history(session_id)
        await self._record_user_turn(
            session_id=session_id,
            request_id=request_id,
            question=request.question,
            question_at=question_at,
        )
        history_context = self._build_history_context(history)
        answer_history_context = self._build_answer_history_context(history_context)
        planner_history = self._build_planner_history(history, request.previous_question)
        try:
            understanding = await self._understand_query(
                request.question,
                planner_history,
            )
        except Exception:
            logger.exception("rag_planner_failed request_id=%s", request_id)
            understanding = self._timeout_understanding(request.question)
            understanding.intent = "planner_error"
            retrieval = self._empty_retrieval(understanding)
            final = self._answer_generation_failure("query_planner_error")
            return await self._complete(
                request=request,
                request_id=request_id,
                session_id=session_id,
                question_at=question_at,
                started=started,
                retrieval=retrieval,
                final=final,
            )
        self._log_query_plan(request_id, understanding)
        turn_question = self._turn_question(request.question, understanding)
        try:
            understanding, retrieval = await self._prepare_retrieval(
                request=request,
                question=turn_question,
                understanding=understanding,
            )
        except Exception:
            logger.exception("rag_retrieval_failed request_id=%s", request_id)
            retrieval = self._empty_retrieval(understanding)
            final = self._answer_generation_failure("retrieval_error")
            return await self._complete(
                request=request,
                request_id=request_id,
                session_id=session_id,
                question_at=question_at,
                started=started,
                retrieval=retrieval,
                final=final,
            )
        if understanding.route != "rag":
            if understanding.source_mode == "system_catalog":
                final = self._catalog_final_answer(understanding)
            elif self._catalog_answer_enabled(understanding):
                try:
                    final = await self._generate_answer_admitted(
                        question=turn_question,
                        understanding=understanding,
                        chunks=[],
                        history_context=answer_history_context,
                    )
                except Exception:
                    logger.exception(
                        "catalog_answer_failed execution_status=error route=%s",
                        understanding.route,
                    )
                    final = self._catalog_generation_fallback()
            elif self._empty_route_answer_enabled(understanding):
                try:
                    final = await self._generate_answer_admitted(
                        question=turn_question,
                        understanding=understanding,
                        chunks=[],
                        history_context=answer_history_context,
                    )
                except Exception:
                    logger.exception(
                        "route_answer_generation_failed execution_status=error "
                        "request_id=%s route=%s",
                        request_id,
                        understanding.route,
                    )
                    final = self._answer_generation_failure("route_answer_generation")
            else:
                final = self._route_answer(understanding)
        else:
            try:
                final = await self._generate_answer_admitted(
                    question=turn_question,
                    understanding=retrieval.understanding,
                    chunks=retrieval.selected_chunks,
                    history_context=answer_history_context,
                )
            except Exception:
                logger.exception(
                    "rag_answer_failed execution_status=error request_id=%s",
                    request_id,
                )
                final = self._answer_generation_failure("answer_generation_error")
        return await self._complete(
            request=request,
            request_id=request_id,
            session_id=session_id,
            question_at=question_at,
            started=started,
            retrieval=retrieval,
            final=final,
        )

    def _catalog_answer_enabled(self, understanding: QueryUnderstanding) -> bool:
        """Use the answer model only for catalog presentation in HTTP runtime."""

        return bool(
            self.settings.answer_v2_enabled
            and self.settings.llm_provider == "http"
            and understanding.source_mode == "system_catalog"
            and callable(getattr(self.llm, "generate_answer", None))
        )

    def _empty_route_answer_enabled(self, understanding: QueryUnderstanding) -> bool:
        """Repair a malformed empty non-RAG plan through the answer model.

        Normal direct/social and catalog turns keep their fast paths. This
        fallback is only for a planner that selected a conversational route
        but supplied no visible text; the answer model receives the question
        and planner trace instead of the backend manufacturing a hardcoded
        sentence.
        """

        return bool(
            self.settings.answer_v2_enabled
            and self.settings.llm_provider == "http"
            and understanding.route != "rag"
            and understanding.source_mode != "system_catalog"
            and not (understanding.direct_answer or "").strip()
            and callable(getattr(self.llm, "generate_answer", None))
        )

    @staticmethod
    def _catalog_generation_fallback() -> FinalAnswer:
        """Expose an operational failure without inventing catalog prose."""

        return RagService._answer_generation_failure("catalog_answer_generation")

    @staticmethod
    def _catalog_final_answer(understanding: QueryUnderstanding) -> FinalAnswer:
        """Render inventory answers from the application-owned catalog.

        Count/list questions are finite-data operations.  Rendering them here
        avoids a second LLM call, prevents hallucinated names, and makes a
        follow-up such as ``liệt kê tên`` deterministic.
        """

        all_items = [dict(item) for item in understanding.available_institutions]
        requested_type = understanding.catalog_entity_type
        items = (
            all_items
            if requested_type == "any"
            else [
                item
                for item in all_items
                if item.get("institution_type") == requested_type
            ]
        )
        names = ", ".join(str(item["name"]) for item in items)
        operation = understanding.catalog_operation
        if operation == "none":
            operation = understanding.answer_mode if understanding.answer_mode in {
                "count",
                "list",
            } else "list"

        type_label = {
            "bank": "ngân hàng",
            "financial_institution": "tổ chức tài chính",
            "payment_provider": "đơn vị cung cấp thanh toán",
            "regulator": "cơ quan quản lý",
            "corporate": "doanh nghiệp",
            "unknown": "tổ chức chưa phân loại",
            "any": "tổ chức liên quan đến ngân hàng",
        }.get(requested_type, "tổ chức")
        if operation == "count":
            answer = f"Hệ thống hiện có {len(items)} {type_label}."
        elif operation == "count_and_list":
            answer = f"Hệ thống hiện có {len(items)} {type_label}: {names}."
        else:
            answer = f"Danh sách {type_label} gồm {len(items)} mục: {names}."
        return FinalAnswer(
            answerable=True,
            answer=answer,
            coverage_status="complete",
        )

    @staticmethod
    def _answer_generation_failure(
        reason: str,
        *,
        execution_status: str = "error",
    ) -> FinalAnswer:
        return FinalAnswer(
            answerable=False,
            execution_status=execution_status,
            coverage_status="unknown",
            evidence_gaps=[reason],
            missing_information=[reason],
        )

    async def stream_query(
        self,
        request: RagQueryRequest,
    ) -> AsyncIterator[dict[str, object]]:
        """Run retrieval once, then stream visible final-answer text deltas."""

        request_id = str(uuid4())
        session_id = request.session_id or str(uuid4())
        question_at = datetime.now(timezone.utc)
        started = perf_counter()
        stream_partial_text = ""
        stream_understanding: QueryUnderstanding | None = None
        stream_retrieval: RetrievalResult | None = None
        self._log_start(request_id)
        yield {
            "type": "start",
            "request_id": request_id,
            "session_id": session_id,
            "question_at": question_at.isoformat(),
        }

        try:
            history = await self._load_history(session_id)
            await self._record_user_turn(
                session_id=session_id,
                request_id=request_id,
                question=request.question,
                question_at=question_at,
            )
            history_context = self._build_history_context(history)
            answer_history_context = self._build_answer_history_context(history_context)
            planner_history = self._build_planner_history(
                history,
                request.previous_question,
            )
            understanding = await self._understand_query(
                request.question,
                planner_history,
            )
            stream_understanding = understanding
            self._log_query_plan(request_id, understanding)
            turn_question = self._turn_question(request.question, understanding)
            understanding, retrieval = await self._prepare_retrieval(
                request=request,
                question=turn_question,
                understanding=understanding,
            )
            stream_understanding = understanding
            stream_retrieval = retrieval
            if understanding.source_mode == "system_catalog":
                yield {
                    "type": "retrieval",
                    "request_id": request_id,
                    "session_id": session_id,
                    "intent": understanding.intent,
                    "route": understanding.route,
                    "source_mode": understanding.source_mode,
                    "candidate_count": 0,
                    "selected_count": 0,
                    "retrieval_status": retrieval.retrieval_status,
                    "rerank_status": retrieval.rerank_status,
                    "relaxation_reason": retrieval.relaxation_reason,
                    "missing_information": [],
                    "clarification_options": [],
                    "citations": [],
                }
                final = self._catalog_final_answer(understanding)
                visible_text = self._visible_final_text(final)
                if visible_text:
                    yield {
                        "type": "text_delta",
                        "request_id": request_id,
                        "delta": visible_text,
                    }
                response = await self._complete(
                    request=request,
                    request_id=request_id,
                    session_id=session_id,
                    question_at=question_at,
                    started=started,
                    retrieval=retrieval,
                    final=final,
                )
                yield {
                    "type": "complete",
                    "request_id": request_id,
                    "session_id": session_id,
                    "response": response.model_dump(mode="json"),
                }
                return
            if (
                understanding.route != "rag"
                and not self._catalog_answer_enabled(understanding)
                and not self._empty_route_answer_enabled(understanding)
            ):
                yield {
                    "type": "retrieval",
                    "request_id": request_id,
                    "session_id": session_id,
                    "intent": understanding.intent,
                    "route": understanding.route,
                    "source_mode": understanding.source_mode,
                    "candidate_count": 0,
                    "selected_count": 0,
                    "retrieval_status": retrieval.retrieval_status,
                    "rerank_status": retrieval.rerank_status,
                    "relaxation_reason": retrieval.relaxation_reason,
                    "missing_information": understanding.missing_information,
                    "clarification_options": understanding.clarification_options,
                    "citations": [],
                }
                final = self._route_answer(understanding)
                visible_text = self._visible_final_text(final)
                if visible_text:
                    yield {
                        "type": "text_delta",
                        "request_id": request_id,
                        "delta": visible_text,
                    }
                response = await self._complete(
                    request=request,
                    request_id=request_id,
                    session_id=session_id,
                    question_at=question_at,
                    started=started,
                    retrieval=retrieval,
                    final=final,
                )
                yield {
                    "type": "complete",
                    "request_id": request_id,
                    "session_id": session_id,
                    "response": response.model_dump(mode="json"),
                }
                return

            if understanding.route != "rag":
                yield {
                    "type": "retrieval",
                    "request_id": request_id,
                    "session_id": session_id,
                    "intent": understanding.intent,
                    "route": understanding.route,
                    "source_mode": understanding.source_mode,
                    "candidate_count": 0,
                    "selected_count": 0,
                    "retrieval_status": retrieval.retrieval_status,
                    "rerank_status": retrieval.rerank_status,
                    "relaxation_reason": retrieval.relaxation_reason,
                    "missing_information": understanding.missing_information,
                    "clarification_options": understanding.clarification_options,
                    "citations": [],
                }
                final: FinalAnswer | None = None
                emitted_text = False
                route_stream_text = ""
                try:
                    async for event in self._stream_answer_admitted(
                        question=turn_question,
                        understanding=understanding,
                        chunks=[],
                        history_context=answer_history_context,
                    ):
                        if event.text_delta:
                            # Buffer non-RAG output until the final contract;
                            # catalog and malformed clarification streams both
                            # need the same contract-leak protection.
                            route_stream_text += event.text_delta
                            stream_partial_text += event.text_delta
                        if event.final is not None:
                            final = event.final
                except TimeoutError:
                    logger.warning("route_stream_idle_timeout request_id=%s", request_id)
                    final = self._answer_generation_failure(
                        "route_answer_timeout",
                        execution_status="timeout",
                    )
                except Exception:
                    logger.exception("route_stream_failed execution_status=error")
                if final is None:
                    final = (
                        self._catalog_generation_fallback()
                        if self._catalog_answer_enabled(understanding)
                        else self._answer_generation_failure("route_answer_generation")
                    )
                if final.answer is None and route_stream_text:
                    final.answer = self._sanitize_catalog_text(route_stream_text)
                    final.answerable = bool(final.answer)
                visible_text = self._visible_final_text(final)
                if visible_text:
                    yield {
                        "type": "text_delta",
                        "request_id": request_id,
                        "delta": visible_text,
                    }
                response = await self._complete(
                    request=request,
                    request_id=request_id,
                    session_id=session_id,
                    question_at=question_at,
                    started=started,
                    retrieval=retrieval,
                    final=final,
                )
                yield {
                    "type": "complete",
                    "request_id": request_id,
                    "session_id": session_id,
                    "response": response.model_dump(mode="json"),
                }
                return

            yield {
                "type": "retrieval",
                "request_id": request_id,
                "session_id": session_id,
                "intent": retrieval.understanding.intent,
                "route": retrieval.understanding.route,
                "source_mode": retrieval.understanding.source_mode,
                "candidate_count": len(retrieval.candidates),
                "selected_count": len(retrieval.selected_chunks),
                "retrieval_status": retrieval.retrieval_status,
                "rerank_status": retrieval.rerank_status,
                "relaxation_reason": retrieval.relaxation_reason,
                # Retrieval candidates are not evidence attribution. The
                # complete event carries citations after the answer provider
                # reports and the backend validates used_source_ids.
                "citations": [],
            }

            final: FinalAnswer | None = None
            emitted_text = False
            emitted_text_value = ""
            try:
                async for event in self._stream_answer_admitted(
                    question=turn_question,
                    understanding=retrieval.understanding,
                    chunks=retrieval.selected_chunks,
                    history_context=answer_history_context,
                ):
                    if event.text_delta:
                        emitted_text = True
                        emitted_text_value += event.text_delta
                        stream_partial_text = emitted_text_value
                        yield {
                            "type": "text_delta",
                            "request_id": request_id,
                            "delta": event.text_delta,
                        }
                    if event.final is not None:
                        final = event.final
            except TimeoutError:
                logger.warning(
                    "rag_stream_answer_idle_timeout request_id=%s elapsed_ms=%.1f",
                    request_id,
                    (perf_counter() - started) * 1000,
                )
                final = self._answer_timeout_fallback(
                    retrieval,
                    emitted_text_value,
                )
            except Exception:
                logger.exception(
                    "rag_stream_answer_failed execution_status=error request_id=%s",
                    request_id,
                )
                final = self._answer_generation_failure("answer_generation_error")

            if final is None:
                final = self._answer_timeout_fallback(retrieval, emitted_text_value)

            fallback_text = self._visible_final_text(final)
            if not final.answerable and fallback_text:
                # A timeout may have emitted a partial answer before the
                # fallback was built. Complete the visible answer first, then
                # append its follow-up; never suppress the grounded excerpt
                # merely because the follow-up was emitted earlier.
                missing_text = fallback_text
                if emitted_text_value and missing_text.startswith(emitted_text_value):
                    missing_text = missing_text[len(emitted_text_value) :].lstrip()
                if missing_text:
                    emitted_text = True
                    yield {
                        "type": "text_delta",
                        "request_id": request_id,
                        "delta": ("\n\n" if emitted_text_value else "") + missing_text,
                    }

            # If the provider returned a non-string JSON answer (for example a
            # list), the normalizer still has a usable answer; emit it once at
            # the end rather than showing raw JSON to the user.
            if not emitted_text:
                if fallback_text:
                    yield {
                        "type": "text_delta",
                        "request_id": request_id,
                        "delta": fallback_text,
                    }

            response = await self._complete(
                request=request,
                request_id=request_id,
                session_id=session_id,
                question_at=question_at,
                started=started,
                retrieval=retrieval,
                final=final,
            )
            yield {
                "type": "complete",
                "request_id": request_id,
                "session_id": session_id,
                "response": response.model_dump(mode="json"),
            }
        except TimeoutError:
            logger.warning(
                "rag_stream_timeout request_id=%s elapsed_ms=%.1f",
                request_id,
                (perf_counter() - started) * 1000,
            )
            retrieval = self._empty_retrieval(self._timeout_understanding(request.question))
            final = self._answer_timeout_fallback(retrieval, "")
            response = await self._complete(
                request=request,
                request_id=request_id,
                session_id=session_id,
                question_at=question_at,
                started=started,
                retrieval=retrieval,
                final=final,
            )
            yield {
                "type": "complete",
                "request_id": request_id,
                "session_id": session_id,
                "response": response.model_dump(mode="json"),
            }
        except asyncio.CancelledError:
            # Uvicorn cancels the request task as soon as the downstream
            # client disconnects. Schedule cancellation bookkeeping in a
            # fresh DB session: the request-scoped asyncpg connection may be
            # invalidated while the response task is unwinding. The shielded
            # child survives this task's cancellation and re-raise keeps the
            # HTTP lifecycle honest.
            status_task = asyncio.create_task(
                self._persist_cancelled_stream(
                    session_id=session_id,
                    request_id=request_id,
                    question=request.question,
                    question_at=question_at,
                    partial_answer=stream_partial_text,
                    understanding=stream_understanding,
                    retrieval=stream_retrieval,
                )
            )
            try:
                await asyncio.shield(status_task)
            except asyncio.CancelledError:
                logger.info(
                    "chat_request_status_detached request_id=%s status=cancelled",
                    request_id,
                )
            finally:
                raise
        except Exception:
            logger.exception(
                "rag_stream_failed request_id=%s session_id=%s",
                request_id,
                session_id,
            )
            await self._mark_request_status(
                session_id=session_id,
                request_id=request_id,
                status="failed",
            )
            yield {
                "type": "error",
                "request_id": request_id,
                "session_id": session_id,
                "error": "RAG stream failed. Check backend logs for details.",
            }

    @staticmethod
    def _empty_retrieval(understanding: QueryUnderstanding) -> RetrievalResult:
        return RetrievalResult(
            understanding=understanding,
            filters=[],
            embedding_vector=[],
            candidates=[],
            ranked_chunks=[],
            selected_chunks=[],
            context_token_estimate=0,
        )

    @staticmethod
    def _timeout_understanding(question: str) -> QueryUnderstanding:
        """Conservative plan used only when a provider fails before planning."""

        return QueryUnderstanding(
            original_question=question,
            resolved_question=question,
            intent="request_timeout",
            route="rag",
            source_mode="documents",
            embedding_text=question,
            rerank_text=question,
            focused_question=question,
        )

    def _answer_timeout_fallback(
        self,
        retrieval: RetrievalResult,
        partial_answer: str,
    ) -> FinalAnswer:
        """Return only already-emitted evidence on timeout.

        This path is an execution fallback, not a second answer writer. It must
        never manufacture a domain sentence or a generic invitation that the
        answer model did not produce.
        """

        answer = partial_answer.strip()
        source_signal = False
        used_source_ids: list[str] = []
        if not answer and retrieval.selected_chunks:
            strongest = max(
                retrieval.selected_chunks,
                key=lambda chunk: (chunk.rerank_score, chunk.retrieval_score),
            )
            # The relevance gate has already accepted this context. Expose a
            # bounded raw excerpt with its exact source id rather than writing
            # a synthetic conclusion after the answer deadline.
            if strongest.rerank_score >= self.settings.rerank_min_score:
                answer = self._truncate_text(strongest.content, 700)
                used_source_ids = [
                    value for value in (strongest.chunk_id, strongest.document_id) if value
                ]
                source_signal = bool(answer and used_source_ids)
        return self._guide_incomplete_answer(
            FinalAnswer(
                answerable=False,
                execution_status="timeout",
                answer=answer or None,
                coverage_status="partial" if source_signal else "no_evidence",
                missing_information=[
                    "answer_generation_timeout",
                ],
                used_source_ids=used_source_ids,
            )
        )

    @staticmethod
    def _turn_question(
        question: str,
        understanding: QueryUnderstanding,
    ) -> str:
        # Retrieval keeps the planner's normalized embedding/rerank fields,
        # while answer generation should see the user's current wording for a
        # new topic. This prevents an uncertain rewrite from changing the
        # requested product or action; continuation turns still use the
        # planner's focused task so a short confirmation can progress it.
        if understanding.route == "rag" and understanding.action in {
            "new_topic",
            "replace_scope",
        }:
            return question
        focused = (understanding.focused_question or "").strip()
        return focused or question

    @staticmethod
    def _route_answer(understanding: QueryUnderstanding) -> FinalAnswer:
        """Turn the model-owned non-RAG route into the normal answer contract."""

        if understanding.source_mode == "system_catalog":
            # Catalog answers are generated from the structured payload by the
            # answer provider. A local/failed provider must not fabricate a
            # business sentence from a hardcoded count/list template.
            return RagService._catalog_generation_fallback()

        # Deferred work is persisted as structured next_action metadata. Do
        # not append a fixed promise to the visible answer; the planner/answer
        # model can mention a concrete next step when it is actually useful.
        answer = RagService._sanitize_catalog_text(understanding.direct_answer or "")
        return FinalAnswer(
            answerable=understanding.route == "direct" and bool(answer.strip()),
            answer=answer,
            missing_information=understanding.missing_information,
            clarification_options=understanding.clarification_options,
        )

    async def _prepare_retrieval(
        self,
        *,
        request: RagQueryRequest,
        question: str,
        understanding: QueryUnderstanding,
    ) -> tuple[QueryUnderstanding, RetrievalResult]:
        """Retrieve only when the planner has selected the document route.

        A clarification plan is a semantic decision: the planner has judged
        that retrieving without one more scope detail could mix unrelated
        documents. Probing the whole collection and promoting that plan to RAG
        defeats the planner and can produce a fluent but cross-institution
        answer. The next user turn supplies the missing scope and is planned
        again with the conversation context.
        """

        if understanding.route == "rag":
            retrieval = await self._retrieve(
                request,
                question=question,
                understanding=understanding,
            )
            if not self._has_relevant_evidence(retrieval):
                logger.info(
                    "retrieval_no_relevant_evidence question=%r candidates=%d "
                    "selected=%d strongest_score=%.4f",
                    question[:200],
                    len(retrieval.candidates),
                    len(retrieval.selected_chunks),
                    self._strongest_retrieval_score(retrieval),
                )
                # Preserve candidate diagnostics and degradation state. The
                # answer stage still receives no selected evidence, but
                # operators can distinguish an empty corpus from candidates
                # that failed the relevance gate.
                retrieval.selected_chunks = []
                retrieval.retrieval_status = "empty" if not retrieval.candidates else "degraded"
                retrieval.understanding.retrieval_trace.update(
                    {
                        "selected_count": 0,
                        "retrieval_status": retrieval.retrieval_status,
                    }
                )
                return understanding, retrieval
            return (
                understanding,
                retrieval,
            )

        understanding.retrieval_trace = {
            "strategy": "no_retrieval",
            "candidate_count": 0,
            "selected_count": 0,
            "retrieval_status": "skipped",
            "rerank_status": "skipped",
        }
        return understanding, self._empty_retrieval(understanding)

    def _has_relevant_evidence(self, retrieval: RetrievalResult) -> bool:
        return bool(retrieval.selected_chunks) and (
            self._strongest_retrieval_score(retrieval) >= self.settings.rerank_min_score
        )

    @staticmethod
    def _strongest_retrieval_score(retrieval: RetrievalResult) -> float:
        return max(
            (chunk.rerank_score for chunk in retrieval.ranked_chunks if chunk.content.strip()),
            default=0.0,
        )

    def _log_start(self, request_id: str) -> None:
        logger.info(
            "rag_start request_id=%s llm_provider=%s embedding_provider=%s reranker_provider=%s",
            request_id,
            type(self.llm).__name__,
            type(self.embedding).__name__,
            type(self.reranker).__name__,
        )

    @staticmethod
    def _log_query_plan(request_id: str, understanding: QueryUnderstanding) -> None:
        logger.info(
            "query_plan request_id=%s route=%s task_class=%s source_mode=%s "
            "scope_mode=%s broad_evidence=%s "
            "catalog_entity_type=%s "
            "plan_version=%s action=%s intent=%s resolved=%r focused=%r deferred=%s "
            "facets=%s embedding_text=%r "
            "rerank_text=%r filters=%s",
            request_id,
            understanding.route,
            understanding.task_class,
            understanding.source_mode,
            understanding.scope_mode,
            understanding.requires_broad_evidence,
            understanding.catalog_entity_type,
            understanding.plan_version,
            understanding.action,
            understanding.intent,
            understanding.resolved_question,
            understanding.focused_question,
            understanding.deferred_questions,
            understanding.facets,
            understanding.embedding_text,
            understanding.rerank_text,
            [item.model_dump(mode="json") for item in understanding.filters],
        )

    async def _load_history(self, session_id: str) -> list[object]:
        if self.chat_repository is None:
            return []
        try:
            return await self.chat_repository.get_recent_messages(session_id)
        except Exception:
            logger.exception("chat_history_load_failed session_id=%s", session_id)
            return []

    async def _record_user_turn(
        self,
        *,
        session_id: str,
        request_id: str,
        question: str,
        question_at: datetime,
    ) -> None:
        if self.chat_repository is None:
            return
        repository = self.chat_repository

        async def operation() -> None:
            await repository.record_user_turn(
                session_id=session_id,
                request_id=request_id,
                question=question,
                question_created_at=question_at,
            )

        detached_method = getattr(repository, "record_user_turn_detached", None)
        detached_operation = None
        if callable(detached_method):

            async def detached_operation() -> None:
                await detached_method(
                    session_id=session_id,
                    request_id=request_id,
                    question=question,
                    question_created_at=question_at,
                )

        persisted = await self._run_persistence_call(
            operation=operation,
            detached_operation=detached_operation,
            request_id=request_id,
            stage="user_turn",
        )
        if not persisted:
            logger.error(
                "chat_user_turn_persist_failed request_id=%s session_id=%s",
                request_id,
                session_id,
            )

    async def _run_persistence_call(
        self,
        *,
        operation: Callable[[], Awaitable[None]],
        detached_operation: Callable[[], Awaitable[None]] | None,
        request_id: str,
        stage: str,
    ) -> bool:
        """Run a DB write with a bounded DB-only budget and fresh-session retry.

        This budget starts after answer generation (or before planner for the
        early user row); it is never shared with or subtracted from model
        generation. ``CancelledError`` is deliberately re-raised so client
        disconnect handling can persist its terminal cancellation state.
        """

        attempts = self.settings.chat_persistence_retries + 1
        for attempt in range(attempts):
            callback = (
                operation
                if attempt == 0 or detached_operation is None
                else detached_operation
            )
            try:
                async with asyncio.timeout(self.settings.chat_persistence_timeout_seconds):
                    await callback()
                if attempt:
                    logger.info(
                        "chat_persistence_retry_recovered request_id=%s stage=%s attempt=%d",
                        request_id,
                        stage,
                        attempt + 1,
                    )
                return True
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "chat_persistence_attempt_failed request_id=%s stage=%s attempt=%d/%d",
                    request_id,
                    stage,
                    attempt + 1,
                    attempts,
                    exc_info=True,
                )
                if attempt + 1 < attempts:
                    await asyncio.sleep(self.settings.chat_persistence_retry_backoff_seconds)
        return False

    async def _save_exchange_with_policy(
        self,
        *,
        session_id: str,
        request_id: str,
        question: str,
        answer: str,
        answerable: bool,
        assistant_metadata: dict[str, object],
        citations: list[dict[str, object]],
        question_created_at: datetime,
        answer_created_at: datetime,
    ) -> None:
        repository = self.chat_repository
        if repository is None:
            return

        async def operation() -> None:
            await repository.save_exchange(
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

        detached_method = getattr(repository, "save_exchange_detached", None)
        detached_operation = None
        if callable(detached_method):

            async def detached_operation() -> None:
                await detached_method(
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

        persisted = await self._run_persistence_call(
            operation=operation,
            detached_operation=detached_operation,
            request_id=request_id,
            stage="exchange",
        )
        if not persisted:
            # Keep a durable terminal marker when the request-scoped session
            # was slow/broken. This call uses its own session when available;
            # it does not turn a generated answer into a transport failure.
            await self._mark_request_status(
                session_id=session_id,
                request_id=request_id,
                status="persistence_failed",
                detached=True,
            )

    async def _mark_request_status(
        self,
        *,
        session_id: str,
        request_id: str,
        status: str,
        detached: bool = False,
    ) -> None:
        if self.chat_repository is None:
            return
        try:
            method_name = (
                "mark_request_status_detached"
                if detached and hasattr(self.chat_repository, "mark_request_status_detached")
                else "mark_request_status"
            )
            async with asyncio.timeout(self.settings.chat_persistence_timeout_seconds):
                await getattr(self.chat_repository, method_name)(
                    session_id=session_id,
                    request_id=request_id,
                    status=status,
                )
        except Exception:
            logger.exception(
                "chat_request_status_persist_failed request_id=%s status=%s",
                request_id,
                status,
            )

    async def _persist_cancelled_stream(
        self,
        *,
        session_id: str,
        request_id: str,
        question: str,
        question_at: datetime,
        partial_answer: str,
        understanding: QueryUnderstanding | None,
        retrieval: RetrievalResult | None,
    ) -> None:
        """Persist a non-answerable partial stream, or just cancellation state."""

        if (
            self.chat_repository is None
            or not partial_answer.strip()
            or not hasattr(self.chat_repository, "save_partial_exchange_detached")
        ):
            await self._mark_request_status(
                session_id=session_id,
                request_id=request_id,
                status="cancelled",
                detached=True,
            )
            return

        route = understanding.route if understanding is not None else None
        source_mode = understanding.source_mode if understanding is not None else None
        retrieval_status = retrieval.retrieval_status if retrieval is not None else "unknown"
        try:
            async def save_partial() -> None:
                await self.chat_repository.save_partial_exchange_detached(
                    session_id=session_id,
                    request_id=request_id,
                    question=question,
                    answer=partial_answer.strip(),
                    assistant_metadata={
                        "execution_status": "cancelled",
                        "partial": True,
                        "route": route,
                        "source_mode": source_mode,
                        "retrieval_status": retrieval_status,
                        "coverage_status": "unknown",
                        "used_source_ids": [],
                        "contract_version": "rag-v2"
                        if self.settings.answer_v2_enabled
                        else "rag-v1",
                        "timing": {
                            "question_at": question_at.isoformat(),
                            "answer_at": datetime.now(timezone.utc).isoformat(),
                        },
                    },
                    question_created_at=question_at,
                    answer_created_at=datetime.now(timezone.utc),
                )

            persisted = await self._run_persistence_call(
                operation=save_partial,
                detached_operation=None,
                request_id=request_id,
                stage="partial_exchange",
            )
            if not persisted:
                await self._mark_request_status(
                    session_id=session_id,
                    request_id=request_id,
                    status="cancelled",
                    detached=True,
                )
        except Exception:
            # A database outage must not turn a client disconnect into an
            # unhandled error. Preserve the terminal user status as the
            # minimum durable record when partial exchange persistence fails.
            logger.exception(
                "chat_partial_exchange_persist_failed request_id=%s session_id=%s",
                request_id,
                session_id,
            )
            await self._mark_request_status(
                session_id=session_id,
                request_id=request_id,
                status="cancelled",
                detached=True,
            )

    async def _understand_query(
        self,
        question: str,
        history_context: str,
    ) -> QueryUnderstanding:
        method = self.llm.understand_query
        parameters = inspect.signature(method).parameters
        kwargs: dict[str, object] = {}
        available_institutions = canonical_institutions()
        if "history_context" in parameters:
            kwargs["history_context"] = history_context
        if "available_institutions" in parameters:
            kwargs["available_institutions"] = available_institutions
        admission_started = perf_counter()
        async with self._planner_admission:
            logger.info(
                "planner_admission queue_wait_ms=%.1f concurrency_limit=%d",
                (perf_counter() - admission_started) * 1000,
                self.settings.llm_planner_max_concurrency,
            )
            understanding = await method(question, **kwargs)
        understanding = self._enforce_work_scope(
            understanding,
            available_institutions=available_institutions,
        )
        # Keep the catalog attached to the plan so system-inventory answers
        # are rendered from exact repository data, never from model memory.
        understanding.available_institutions = available_institutions
        return understanding

    @staticmethod
    def _enforce_work_scope(
        understanding: QueryUnderstanding,
        available_institutions: list[dict[str, str]] | None = None,
    ) -> QueryUnderstanding:
        """Compatibility hook; semantic scope belongs to the planner.

        Older providers used this hook to cap a list to two targets. That
        silently changed aggregate requests and made one entity class special.
        Keep the call site for schema compatibility, but never rewrite the
        planner's scope or filters here.
        """

        return understanding

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        # A conservative estimate for Vietnamese JSON/text. Qwen tokenization
        # can use more tokens than a simple English chars/token heuristic, so
        # reserve roughly two characters per token.
        return max(1, (len(text) + 1) // 2)

    @staticmethod
    def _clean_history_content(content: str) -> str:
        text = " ".join(content.split())
        marker = "Thông tin bổ sung của người dùng:"
        if text.startswith("Câu hỏi trước:") and marker in text:
            return text.rsplit(marker, 1)[-1].strip()
        while text.startswith("Câu hỏi trước:"):
            text = text[len("Câu hỏi trước:") :].strip()
        return text

    def _build_history_context(self, messages: list[object]) -> str:
        """Keep recent turns verbatim and compact distant turns.

        The recent slice gets 65% of the history budget and remains faithful to
        the original dialogue. The older 35% is represented by chronological,
        extractive continuity notes: user intent, answer scope and the head/tail
        of the prior answer. This prevents old turns from disappearing entirely
        while protecting the answer model's context window.
        """

        budget = self.settings.history_max_tokens
        recent_budget = max(1, int(budget * self.settings.history_recent_ratio))
        entries: list[tuple[object, str, int]] = []
        for message in reversed(messages):
            role = getattr(message, "role", "assistant")
            metadata = getattr(message, "metadata_json", {}) or {}
            # A previous unanswerable response is not evidence and can prime
            # the answer model to repeat a stale refusal after a document has
            # since been uploaded. Keep the user's question for continuity,
            # but omit that failed assistant turn from answer-generation
            # history.
            if role == "assistant" and getattr(message, "answerable", True) is False:
                continue
            # Direct/conversational output is not a durable factual source.
            # Excluding it prevents an old model guess (for example a count
            # that was never read from a catalog) from becoming evidence for a
            # later answer. The user's original question remains in history,
            # so the planner can still understand the conversation.
            if role == "assistant" and isinstance(metadata, dict):
                route = str(metadata.get("route") or "").strip().lower()
                source_mode = str(metadata.get("source_mode") or "").strip().lower()
                if route in {"direct", "unsupported"} and source_mode != "documents":
                    continue
            content = self._clean_history_content(str(getattr(message, "content", "")))
            if not content:
                continue
            label = "USER" if role == "user" else "ASSISTANT"
            line = f"{label}: {content}"
            entries.append((message, line, self._estimate_tokens(line)))

        entries.reverse()
        recent_entries: list[tuple[object, str, int]] = []
        used_recent = 0
        for entry in reversed(entries):
            if used_recent + entry[2] > recent_budget:
                break
            recent_entries.append(entry)
            used_recent += entry[2]
        recent_entries.reverse()

        older_count = len(entries) - len(recent_entries)
        older_entries = entries[:older_count]
        compact_header = "TÓM TẮT HỘI THOẠI CŨ (dùng để giữ mạch, không thay thế nguồn dữ liệu):"
        compacted = self._compact_history_entries(
            older_entries,
            max(
                0,
                budget
                - used_recent
                - self._estimate_tokens(compact_header)
                # Reserve a small hard-cap margin for newlines, labels and
                # the estimator's ceil rounding.
                - 32,
            ),
        )
        selected: list[str] = []
        if compacted:
            selected.append(f"{compact_header}\n{compacted}")
        selected.extend(entry[1] for entry in recent_entries)
        final_context = "\n".join(selected)
        logger.info(
            "history_ready messages=%d recent_messages=%d compacted_messages=%d "
            "estimated_tokens=%d budget=%d",
            len(messages),
            len(recent_entries),
            len(older_entries),
            self._estimate_tokens(final_context),
            budget,
        )
        return final_context or "(không có lịch sử trước đó)"

    def _build_answer_history_context(self, history_context: str) -> str:
        """Select a recent task-aware history slice without cutting by chars.

        The planner needs structured recent history to resolve follow-up
        questions, but the answer model only needs a short conversational
        tail. Sending the full history to both calls needlessly increases the
        answer model's prefill latency as a session grows.
        """

        budget = self.settings.answer_history_max_tokens
        if self._estimate_tokens(history_context) <= budget:
            return history_context
        lines = [line for line in history_context.splitlines() if line.strip()]
        selected: list[str] = []
        used = 0
        for line in reversed(lines):
            remaining = budget - used
            if remaining <= 0:
                break
            cost = self._estimate_tokens(line)
            if cost > remaining:
                if not selected:
                    line = self._truncate_text(line, max(100, remaining * 2))
                    cost = self._estimate_tokens(line)
                else:
                    break
            if cost <= 0 or used + cost > budget:
                break
            selected.append(line)
            used += cost
        selected.reverse()
        return "(lược bớt lịch sử cũ theo tác vụ)\n" + "\n".join(selected)

    def _compact_history_entries(
        self,
        entries: list[tuple[object, str, int]],
        budget: int,
    ) -> str:
        if not entries or budget <= 0:
            return ""

        selected: list[str] = []
        used = 0
        # Turns nearest to the verbatim slice retain more detail. The oldest
        # turns are deliberately compressed harder to preserve long-term scope
        # without flooding the current question with stale prose.
        total = len(entries)
        for index, (message, line, _) in reversed(list(enumerate(entries))):
            proximity = (index + 1) / total
            target_tokens = 320 if proximity >= 0.5 else 150
            remaining = budget - used
            if remaining <= 0:
                break
            target_tokens = min(target_tokens, remaining)
            compact_line = self._compact_history_line(message, line, target_tokens)
            if not compact_line:
                continue
            cost = self._estimate_tokens(compact_line)
            if cost > remaining:
                compact_line = self._truncate_text(compact_line, remaining * 2)
                cost = self._estimate_tokens(compact_line)
            if cost <= 0:
                continue
            selected.append(compact_line)
            used += cost

        selected.reverse()
        return "\n".join(selected)

    def _compact_history_line(
        self,
        message: object,
        line: str,
        target_tokens: int,
    ) -> str:
        max_chars = max(100, target_tokens * 2)
        role = getattr(message, "role", "assistant")
        content = self._truncate_text(line.split(": ", 1)[-1], max_chars)
        if role != "assistant":
            return f"USER (đã rút gọn): {content}"

        metadata = getattr(message, "metadata_json", {}) or {}
        scope = ""
        if isinstance(metadata, dict):
            resolved = metadata.get("resolved_question")
            filters = metadata.get("filters")
            scope_parts: list[str] = []
            if isinstance(resolved, str) and resolved.strip():
                scope_parts.append(f"chủ đề={resolved.strip()}")
            if isinstance(filters, list):
                filter_parts = []
                for item in filters:
                    if not isinstance(item, dict):
                        continue
                    field = item.get("field")
                    value = item.get("value")
                    if field and value is not None:
                        filter_parts.append(f"{field}={value}")
                if filter_parts:
                    scope_parts.append("phạm vi=" + "; ".join(filter_parts))
            if scope_parts:
                scope = " | " + " | ".join(scope_parts)
        return f"ASSISTANT (đã rút gọn){scope}: {content}"

    @staticmethod
    def _truncate_text(text: str, max_chars: int) -> str:
        value = " ".join(text.split())
        if len(value) <= max_chars:
            return value
        if max_chars < 40:
            return value[:max_chars].rstrip() + "…"
        head = max(24, int(max_chars * 0.68))
        tail = max(12, max_chars - head - 5)
        return f"{value[:head].rstrip()} … {value[-tail:].lstrip()}"

    def _build_planner_history(
        self,
        messages: list[object],
        explicit_previous_question: str | None,
    ) -> str:
        """Keep only compact recent QA for query disambiguation.

        This string is sent to the planner only. It is never embedded and never
        sent to the reranker, so old entities cannot pollute current retrieval.
        """

        budget = self.settings.planner_history_max_tokens
        lines: list[str] = []
        used = 0
        if explicit_previous_question:
            previous = self._clean_history_content(explicit_previous_question)
            previous_line = f"PREVIOUS_USER: {previous}"
            lines.append(previous_line)
            used += self._estimate_tokens(previous_line)
        for message in reversed(messages):
            content = self._clean_history_content(str(getattr(message, "content", "")))
            if not content:
                continue
            role = "USER" if getattr(message, "role", "") == "user" else "ASSISTANT"
            if role == "ASSISTANT":
                metadata = getattr(message, "metadata_json", {}) or {}
                scope: list[str] = []
                resolved = ""
                missing: list[str] = []
                user_slots: list[str] = []
                evidence_gaps: list[str] = []
                follow_up = ""
                prior_action = ""
                prior_facets: list[str] = []
                prior_catalog_operation = ""
                prior_catalog_entity_type = ""
                prior_broad_evidence = False
                prior_task_class = ""
                if isinstance(metadata, dict):
                    resolved = self._clean_history_content(
                        str(
                            metadata.get("focused_question")
                            or metadata.get("resolved_question")
                            or ""
                        )
                    )
                    for item in metadata.get("filters", []):
                        if not isinstance(item, dict):
                            continue
                        field = item.get("field")
                        if field not in {
                            "institution_id",
                            "domain",
                            "product_family",
                            "customer_segment",
                            "service_scope",
                            "transaction_type",
                            "channel",
                        }:
                            continue
                        value = item.get("value")
                        if value is not None:
                            scope.append(f"{field}={value}")
                    missing = [
                        self._clean_history_content(str(item))
                        for item in metadata.get("missing_information", [])
                        if str(item).strip()
                    ]
                    user_slots = [
                        self._clean_history_content(str(item))
                        for item in metadata.get("user_slots", [])
                        if str(item).strip()
                    ]
                    evidence_gaps = [
                        self._clean_history_content(str(item))
                        for item in metadata.get("evidence_gaps", [])
                        if str(item).strip()
                    ]
                    follow_up = self._clean_history_content(
                        str(metadata.get("follow_up_question") or "")
                    )
                    prior_action = str(metadata.get("action") or "").strip()
                    prior_catalog_operation = str(
                        metadata.get("catalog_operation") or ""
                    ).strip()
                    prior_catalog_entity_type = str(
                        metadata.get("catalog_entity_type") or ""
                    ).strip()
                    prior_task_class = str(metadata.get("task_class") or "").strip()
                    prior_broad_evidence = bool(metadata.get("requires_broad_evidence"))
                    for facet in metadata.get("facets", []):
                        if not isinstance(facet, dict):
                            continue
                        facet_id = str(facet.get("id") or "").strip()
                        description = self._clean_history_content(
                            str(facet.get("description") or "")
                        )
                        if facet_id and description:
                            prior_facets.append(
                                f"{facet_id}={self._truncate_text(description, 160)}"
                            )
                # Preserve the previous semantic topic and pending next step,
                # not the old answer prose. This lets the planner resolve an
                # entity-only turn or a confirmation without another LLM call
                # or a hard-coded conversational template.
                next_action = metadata.get("next_action") if isinstance(metadata, dict) else None
                has_pending_action = (
                    isinstance(next_action, dict)
                    and next_action.get("status") == "pending"
                )
                if not scope and not resolved and not follow_up and not has_pending_action:
                    continue
                parts: list[str] = []
                if resolved:
                    parts.append(f"topic={self._truncate_text(resolved, 360)}")
                if scope:
                    parts.append(f"scope={'; '.join(scope)}")
                if missing:
                    parts.append(f"missing={'; '.join(missing)}")
                if user_slots:
                    parts.append(f"user_slots={'; '.join(user_slots)}")
                if evidence_gaps:
                    parts.append(f"evidence_gaps={'; '.join(evidence_gaps)}")
                if follow_up:
                    parts.append(f"next_step={self._truncate_text(follow_up, 240)}")
                if prior_action:
                    parts.append(f"action={prior_action}")
                if prior_catalog_operation:
                    parts.append(f"catalog_operation={prior_catalog_operation}")
                if prior_catalog_entity_type:
                    parts.append(f"catalog_entity_type={prior_catalog_entity_type}")
                if prior_task_class and prior_task_class != "unknown":
                    parts.append(f"task_class={prior_task_class}")
                if prior_broad_evidence:
                    parts.append("broad_evidence=true")
                if prior_facets:
                    parts.append(f"facets={'; '.join(prior_facets)}")
                if isinstance(next_action, dict) and next_action.get("status") == "pending":
                    action_kind = str(next_action.get("kind") or "follow_up")
                    action_id = str(next_action.get("id") or "")
                    action_target = self._truncate_text(
                        str(next_action.get("target") or ""),
                        220,
                    )
                    action_value = ":".join(
                        item for item in (action_kind, action_id, action_target) if item
                    )
                    if action_value:
                        parts.append(f"next_action={action_value}")
                line = "PRIOR_TURN: " + " | ".join(parts)
            else:
                line = f"USER: {content}"
            cost = self._estimate_tokens(line)
            if used + cost > budget:
                break
            lines.append(line)
            used += cost
        lines.reverse()
        return "\n".join(lines) or "(không có lịch sử liên quan)"

    async def _retrieve(
        self,
        request: RagQueryRequest,
        *,
        question: str,
        understanding: QueryUnderstanding | None = None,
    ) -> RetrievalResult:
        if understanding is None:
            understanding = await self._understand_query(question, "")
        filters = build_retrieval_filters(understanding)

        retrieval_started = perf_counter()
        # Preserve both the planner's normalized intent and the user's exact
        # surface. This is especially important when an unaccented/typo query
        # was rewritten toward a nearby product; no special-case vocabulary is
        # needed and only one embedding request is made.
        embedding_query = self._combined_retrieval_text(
            question,
            understanding.embedding_text,
        )
        rerank_query = self._combined_retrieval_text(
            question,
            understanding.rerank_text,
        )
        keyword_query = f"{question} {understanding.embedding_text}".strip()
        # Keep the exact normalized inputs used by retrieval available to the
        # answer model.  This is an operational trace, not evidence: the
        # answer prompt can explain the searched scope without exposing JSON
        # field names or claiming a facet was searched independently.
        understanding.retrieval_trace = {
            "strategy": "one_combined_query",
            "embedding_query": embedding_query,
            "keyword_query": keyword_query,
            "rerank_query": rerank_query,
            "facet_ids": [
                str(facet.get("id"))
                for facet in understanding.facets
                if isinstance(facet, dict) and facet.get("id")
            ],
            "candidate_limit": request.candidate_k or self.settings.candidate_k,
        }
        embedding_vector = await self.embedding.embed(
            self.settings.embedding_query_prefix + embedding_query
        )
        candidate_limit = request.candidate_k or self.settings.candidate_k
        applied_filters = filters
        relaxation_reason: str | None = None
        vector_task = asyncio.create_task(
            self.vector_repository.search(
                vector=embedding_vector,
                filters=filters,
                limit=candidate_limit,
                as_of_date=request.as_of_date,
            )
        )

        # Vector and lexical retrieval are independent. Running them together
        # removes one full Milvus round-trip from the critical path.
        keyword_candidates: list[VectorSearchResult] = []
        keyword_search = getattr(self.vector_repository, "keyword_search", None)
        keyword_task: asyncio.Task[list[VectorSearchResult]] | None = None
        if keyword_search is not None:
            keyword_limit = min(
                max(
                    self.settings.rerank_candidate_k * 4,
                    (request.top_k or self.settings.top_k) * 12,
                ),
                300,
            )

            async def run_keyword_search() -> list[VectorSearchResult]:
                try:
                    return await keyword_search(
                        query=keyword_query,
                        filters=filters,
                        limit=keyword_limit,
                        as_of_date=request.as_of_date,
                    )
                except Exception:
                    # Keyword retrieval is additive. A repository/version that
                    # cannot execute it must not block semantic retrieval.
                    logger.exception("keyword_retrieval_failed")
                    return []

            keyword_task = asyncio.create_task(run_keyword_search())

        try:
            candidates = await vector_task
            if keyword_task is not None:
                keyword_candidates = await keyword_task
        finally:
            # A client disconnect can happen while one retrieval branch is
            # still waiting. Do not leave the sibling task running against
            # Milvus/SQL after the request has been cancelled.
            pending_tasks = [
                task
                for task in (vector_task, keyword_task)
                if task is not None and not task.done()
            ]
            for task in pending_tasks:
                task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)

        # A temporal predicate can be relaxed when the corpus has no matching
        # date metadata. Semantic filters remain exactly those emitted by the
        # planner; retrieval must not infer or broaden their meaning.
        if not candidates:
            temporal_relaxed = [
                item for item in filters if item.field not in {"effective_from", "effective_to"}
            ]
            if temporal_relaxed != filters:
                candidates = await self.vector_repository.search(
                    vector=embedding_vector,
                    filters=temporal_relaxed,
                    limit=candidate_limit,
                    as_of_date=request.as_of_date,
                )
                if candidates:
                    applied_filters = temporal_relaxed
                    relaxation_reason = "temporal_filter_relaxed"
                    logger.warning(
                        "metadata_filter_relaxed stage=temporal reason=no_candidates "
                        "original_filters=%s relaxed_filters=%s candidates=%d",
                        [item.model_dump(mode="json") for item in filters],
                        [item.model_dump(mode="json") for item in temporal_relaxed],
                        len(candidates),
                    )

        # Some imported guides have an institution and active status but no
        # product_family metadata. A planner may confidently classify the
        # question as "transfer" even though the matching source is untagged.
        # Retry only after both retrieval branches found nothing, retaining
        # the named institution and every other scope constraint.
        if (
            not candidates
            and not keyword_candidates
            and any(item.field == "product_family" for item in filters)
        ):
            family_relaxed = [
                item for item in filters if item.field != "product_family"
            ]
            candidates = await self.vector_repository.search(
                vector=embedding_vector,
                filters=family_relaxed,
                limit=candidate_limit,
                as_of_date=request.as_of_date,
            )
            if keyword_search is not None:
                try:
                    keyword_candidates = await keyword_search(
                        query=keyword_query,
                        filters=family_relaxed,
                        limit=keyword_limit,
                        as_of_date=request.as_of_date,
                    )
                except Exception:
                    logger.exception("keyword_retrieval_failed stage=product_family_relaxed")
            if candidates or keyword_candidates:
                applied_filters = family_relaxed
                relaxation_reason = "product_family_filter_relaxed"
                logger.warning(
                    "metadata_filter_relaxed stage=product_family reason=no_candidates "
                    "original_filters=%s relaxed_filters=%s vector=%d keyword=%d",
                    [item.model_dump(mode="json") for item in filters],
                    [item.model_dump(mode="json") for item in family_relaxed],
                    len(candidates),
                    len(keyword_candidates),
                )

        # Preserve both the requested planner scope and the scope actually
        # used by retrieval. The answer model must never be told that a
        # temporal predicate was applied when the repository had to relax it.
        understanding.effective_filters = list(applied_filters)

        broad_plan = (
            understanding.requires_broad_evidence
            or understanding.answer_mode == "compare"
            or understanding.scope_mode == "per_target"
        )

        vector_candidate_count = len(candidates)
        candidates = self._merge_retrieval_candidates(
            candidates,
            keyword_candidates,
            limit=candidate_limit,
        )
        logger.info(
            "retrieval_candidates vector=%d keyword=%d merged=%d broad_plan=%s",
            vector_candidate_count,
            len(keyword_candidates),
            len(candidates),
            broad_plan,
        )

        retrieved_chunks = [
            RetrievedChunk(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                content=item.content,
                metadata=item.metadata,
                retrieval_score=item.score,
            )
            for item in candidates
        ]
        retrieved_chunks = self._deduplicate_chunks(retrieved_chunks)

        configured_rerank_limit = (
            self.settings.rerank_broad_candidate_k
            if broad_plan
            else self.settings.rerank_candidate_k
        )
        rerank_limit = min(configured_rerank_limit, len(retrieved_chunks))
        rerank_input = retrieved_chunks[:rerank_limit]
        try:
            admission_started = perf_counter()
            async with self._reranker_admission:
                queue_wait_ms = (perf_counter() - admission_started) * 1000
                rerank_started = perf_counter()
                async with asyncio.timeout(self.settings.reranker_timeout_seconds):
                    ranked_head = await self.reranker.rerank(
                        rerank_query,
                        rerank_input,
                    )
                logger.info(
                    "rerank_stage queue_wait_ms=%.1f model_ms=%.1f concurrency_limit=%d",
                    queue_wait_ms,
                    (perf_counter() - rerank_started) * 1000,
                    self.settings.reranker_max_concurrency,
                )
        except Exception:
            # Reranking is an accuracy enhancement, not a hard dependency for
            # answering. A stalled or overloaded reranker must not terminate
            # the whole RAG stream after retrieval has already succeeded.
            logger.exception(
                "rerank_failed fallback=hybrid_ranked_candidates candidates=%d",
                len(rerank_input),
            )
            # Keep a usable evidence signal when the optional reranker is
            # unavailable. Zero is a valid reranker score but it means
            # "unscored" here; treating it as no evidence would discard the
            # successful vector/lexical retrieval that already completed.
            for chunk in rerank_input:
                chunk.rerank_score = max(0.0, min(1.0, chunk.retrieval_score))
            ranked_head = rerank_input
            rerank_status = "degraded"
        else:
            rerank_status = "ok"
            if not self.settings.rerank_reorders_candidates:
                position = {chunk.chunk_id: index for index, chunk in enumerate(rerank_input)}
                ranked_head.sort(key=lambda chunk: position[chunk.chunk_id])
        ranked_ids = {chunk.chunk_id for chunk in ranked_head}
        ranked_chunks = ranked_head + [
            chunk for chunk in retrieved_chunks if chunk.chunk_id not in ranked_ids
        ]
        # Keep rerank bounded, but expand only around the
        # strongest anchors. Expanding all reranked candidates makes a narrow
        # query pull unrelated documents into the final context.
        context_anchor_k = request.top_k or self.settings.top_k
        if broad_plan:
            context_anchor_k = min(
                rerank_limit,
                max(context_anchor_k, len(understanding.facets) * 2, 12),
            )
        if rerank_status == "degraded":
            # Without semantic scores, adjacency expansion compounds the
            # uncertainty by importing neighboring chunks from the hybrid
            # head. Use the strongest retrieval-ordered anchors only.
            context_candidates = ranked_head[:context_anchor_k]
        else:
            context_candidates = await self._expand_context_chunks(
                ranked_head,
                anchor_limit=context_anchor_k,
            )
        context_candidates = self._filter_context_scope(
            context_candidates,
            applied_filters,
            as_of_date=request.as_of_date,
        )
        context_candidates = self._filter_dominant_context_documents(
            context_candidates,
            understanding,
        )
        context_budget = (
            self.settings.context_max_tokens
            if broad_plan
            else min(self.settings.context_max_tokens, self.settings.context_standard_max_tokens)
        )
        selected_chunks = self._build_context_chunks(
            context_candidates,
            budget=context_budget,
        )
        context_tokens = sum(self._context_chunk_tokens(chunk) for chunk in selected_chunks)
        logger.info(
            "context_ready chunks=%d estimated_tokens=%d documents=%d "
            "first_chunk=%s last_chunk=%s retrieval_elapsed_ms=%.1f",
            len(selected_chunks),
            context_tokens,
            len({chunk.document_id for chunk in selected_chunks}),
            selected_chunks[0].chunk_id if selected_chunks else "none",
            selected_chunks[-1].chunk_id if selected_chunks else "none",
            (perf_counter() - retrieval_started) * 1000,
        )
        understanding.retrieval_trace.update(
            {
                "candidate_count": len(candidates),
                "selected_count": len(selected_chunks),
                "retrieval_status": "ok" if candidates else "empty",
                "rerank_status": rerank_status,
                "applied_filter_count": len(applied_filters),
            }
        )
        return RetrievalResult(
            understanding=understanding,
            filters=applied_filters,
            embedding_vector=embedding_vector,
            candidates=candidates,
            ranked_chunks=ranked_chunks,
            selected_chunks=selected_chunks,
            context_token_estimate=context_tokens,
            retrieval_status="ok" if candidates else "empty",
            rerank_status=rerank_status,
            relaxation_reason=relaxation_reason,
        )

    @staticmethod
    def _combined_retrieval_text(question: str, normalized: str) -> str:
        """Keep original wording alongside a planner rewrite for retrieval."""

        original = " ".join(question.split()).strip()
        semantic = " ".join(normalized.split()).strip()
        if not original:
            return semantic
        if not semantic:
            return original
        if original.casefold() in semantic.casefold():
            return semantic
        return f"{semantic} {original}".strip()

    @staticmethod
    def _merge_retrieval_candidates(
        vector_candidates: list[VectorSearchResult],
        keyword_candidates: list[VectorSearchResult],
        *,
        limit: int,
    ) -> list[VectorSearchResult]:
        """Fuse vector and lexical ranks without changing downstream stages."""

        by_id: dict[str, VectorSearchResult] = {}
        fusion_scores: dict[str, float] = {}
        reciprocal_rank_k = 60.0
        for rank, candidate in enumerate(vector_candidates, start=1):
            by_id.setdefault(candidate.chunk_id, candidate)
            fusion_scores[candidate.chunk_id] = fusion_scores.get(candidate.chunk_id, 0.0) + (
                1.0 / (reciprocal_rank_k + rank)
            )
        for rank, candidate in enumerate(keyword_candidates, start=1):
            by_id.setdefault(candidate.chunk_id, candidate)
            fusion_scores[candidate.chunk_id] = fusion_scores.get(candidate.chunk_id, 0.0) + (
                1.0 / (reciprocal_rank_k + rank)
            )

        return [
            candidate
            for candidate in sorted(
                by_id.values(),
                key=lambda item: (-fusion_scores[item.chunk_id], item.chunk_id),
            )[:limit]
        ]

    async def _expand_context_chunks(
        self,
        ranked_head: list[RetrievedChunk],
        *,
        anchor_limit: int,
    ) -> list[RetrievedChunk]:
        """Add adjacent chunks around the strongest reranked anchors."""

        if not ranked_head or self.settings.context_expansion_k <= 0:
            return ranked_head
        anchors = ranked_head[: max(1, anchor_limit)]
        expanded = await self.vector_repository.expand_neighbors(
            [chunk.chunk_id for chunk in anchors],
            radius=self.settings.context_neighbor_radius,
            limit=self.settings.context_expansion_k,
        )
        if not expanded:
            return anchors

        seed_by_id = {chunk.chunk_id: chunk for chunk in anchors}
        result: list[RetrievedChunk] = []
        seen: set[str] = set()
        for item in expanded:
            if item.chunk_id in seen:
                continue
            seed = seed_by_id.get(item.chunk_id)
            metadata = dict(item.metadata)
            if seed is not None:
                score = seed.rerank_score
            else:
                score = 0.0
                try:
                    item_index = int(metadata.get("chunk_index"))
                except (TypeError, ValueError):
                    item_index = None
                nearest_seed = None
                if item_index is not None:
                    same_document = [
                        candidate
                        for candidate in anchors
                        if candidate.document_id == item.document_id
                    ]
                    nearest_seed = min(
                        same_document,
                        key=lambda candidate: abs(
                            int(candidate.metadata.get("chunk_index", 0)) - item_index
                        ),
                        default=None,
                    )
                if nearest_seed is not None:
                    score = nearest_seed.rerank_score * 0.85
                    metadata["context_expanded_from"] = nearest_seed.chunk_id
            result.append(
                RetrievedChunk(
                    chunk_id=item.chunk_id,
                    document_id=item.document_id,
                    content=item.content,
                    metadata=metadata,
                    retrieval_score=item.score,
                    rerank_score=score,
                )
            )
            seen.add(item.chunk_id)

        # The repository returns neighborhoods in seed-rank/file order. Keep
        # that order for token packing; _build_context_chunks later places
        # the strongest anchors before weaker continuity neighbors.
        for chunk in anchors:
            if chunk.chunk_id not in seen:
                result.append(chunk)
        return result

    @staticmethod
    def _deduplicate_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        result: list[RetrievedChunk] = []
        seen_ids: set[str] = set()
        seen_content: set[str] = set()
        for chunk in chunks:
            content = " ".join(chunk.content.split())
            if not content or chunk.chunk_id in seen_ids or content in seen_content:
                continue
            seen_ids.add(chunk.chunk_id)
            seen_content.add(content)
            result.append(chunk)
        return result

    @staticmethod
    def _filter_context_scope(
        chunks: list[RetrievedChunk],
        filters: list[MetadataFilter],
        as_of_date: date | None = None,
    ) -> list[RetrievedChunk]:
        """Drop expanded neighbors that explicitly contradict hard scope."""

        # Neighbors are fetched by adjacency, so every equality/membership
        # filter must be rechecked here. Otherwise a correctly scoped anchor
        # can pull an unrelated product or customer segment into the answer.
        hard_filters = [item for item in filters if item.operator in {"eq", "in"}]
        if (
            not hard_filters
            and as_of_date is None
            and not any(
                item.field in {"effective_from", "effective_to", "published_at"} for item in filters
            )
        ):
            return chunks

        result: list[RetrievedChunk] = []
        for chunk in chunks:
            metadata = chunk.metadata
            include = True
            for item in hard_filters:
                actual = metadata.get(item.field)
                if actual is None or actual == "":
                    # Missing metadata cannot prove that an expanded neighbor
                    # belongs to the requested hard scope.
                    include = False
                    break
                expected = item.value if item.operator == "in" else [item.value]
                expected_values = {str(value).lower() for value in expected}
                actual_values = actual if isinstance(actual, list) else [actual]
                if not any(str(value).lower() in expected_values for value in actual_values):
                    include = False
                    break
            if include and not RagService._matches_temporal_scope(
                metadata,
                filters,
                as_of_date,
            ):
                include = False
            if include:
                result.append(chunk)
        return result

    @staticmethod
    def _matches_temporal_scope(
        metadata: dict[str, object],
        filters: list[MetadataFilter],
        as_of_date: date | None,
    ) -> bool:
        """Recheck date predicates on expanded neighbors."""

        def parse(value: object) -> date | None:
            if isinstance(value, date):
                return value
            if isinstance(value, str):
                try:
                    return date.fromisoformat(value[:10])
                except ValueError:
                    return None
            return None

        effective_from = parse(metadata.get("effective_from"))
        effective_to = parse(metadata.get("effective_to"))
        if as_of_date is not None and (
            (effective_from is not None and effective_from > as_of_date)
            or (effective_to is not None and effective_to < as_of_date)
        ):
            return False

        for item in filters:
            if item.field not in {"effective_from", "effective_to", "published_at"}:
                continue
            expected = parse(item.value)
            actual = parse(metadata.get(item.field))
            if expected is None or actual is None:
                return False
            if item.operator == "gte" and actual < expected:
                return False
            if item.operator == "lte" and actual > expected:
                return False
            if item.operator == "eq" and actual != expected:
                return False
        return True

    def _filter_dominant_context_documents(
        self,
        chunks: list[RetrievedChunk],
        understanding: QueryUnderstanding,
    ) -> list[RetrievedChunk]:
        """Prevent weak cross-document noise for a single-target question."""

        if (
            understanding.scope_mode == "per_target"
            or understanding.answer_mode == "compare"
            or understanding.requires_broad_evidence
        ):
            return chunks
        by_document: dict[str, list[RetrievedChunk]] = {}
        for chunk in chunks:
            by_document.setdefault(chunk.document_id, []).append(chunk)
        if len(by_document) <= 1:
            return chunks

        document_strength = {
            document_id: max(
                (chunk.rerank_score for chunk in document_chunks),
                default=0.0,
            )
            for document_id, document_chunks in by_document.items()
        }
        dominant_id, dominant_score = max(
            document_strength.items(),
            key=lambda item: item[1],
        )
        if dominant_score <= 0:
            return chunks
        threshold = dominant_score * self.settings.context_dominance_ratio
        retained = [
            chunk
            for chunk in chunks
            if chunk.document_id == dominant_id
            or document_strength.get(chunk.document_id, 0.0) >= threshold
        ]
        if len(retained) != len(chunks):
            logger.info(
                "context_document_dominance dominant=%s retained_documents=%d "
                "dropped_documents=%d ratio=%.3f",
                dominant_id,
                len({chunk.document_id for chunk in retained}),
                len(by_document) - len({chunk.document_id for chunk in retained}),
                self.settings.context_dominance_ratio,
            )
        return retained

    @staticmethod
    def _sort_key(chunk: RetrievedChunk) -> tuple[str, str, int, int, str]:
        metadata = chunk.metadata
        try:
            page = int(metadata.get("page_number") or 10**9)
        except (TypeError, ValueError):
            page = 10**9
        try:
            index = int(metadata.get("chunk_index") or 10**9)
        except (TypeError, ValueError):
            index = 10**9
        return (
            str(metadata.get("source_uri") or chunk.document_id),
            chunk.document_id,
            page,
            index,
            chunk.chunk_id,
        )

    def _context_chunk_tokens(self, chunk: RetrievedChunk) -> int:
        metadata = chunk.metadata
        context_text = "|".join(
            [
                chunk.chunk_id,
                chunk.document_id,
                str(metadata.get("title") or ""),
                str(metadata.get("source_uri") or ""),
                str(metadata.get("page_number") or ""),
                str(metadata.get("chunk_index") or ""),
                str(metadata.get("section_path") or ""),
                chunk.content,
            ]
        )
        return self._estimate_tokens(context_text)

    def _build_context_chunks(
        self,
        ranked_chunks: list[RetrievedChunk],
        *,
        budget: int | None = None,
    ) -> list[RetrievedChunk]:
        """Fill the context budget and present strongest evidence first.

        Neighbor chunks remain available for continuity, but document order
        must not put a weaker adjacent operation in front of the anchor that
        actually matched the question. Ties retain deterministic source order.
        """

        selected: list[RetrievedChunk] = []
        used = 0
        context_budget = budget or self.settings.context_max_tokens
        for chunk in ranked_chunks:
            cost = self._context_chunk_tokens(chunk)
            if used + cost > context_budget:
                continue
            selected.append(chunk)
            used += cost
        return sorted(
            selected,
            key=lambda chunk: (
                -chunk.rerank_score,
                -chunk.retrieval_score,
                self._sort_key(chunk),
            ),
        )

    async def _stream_answer_admitted(
        self,
        *,
        question: str,
        understanding: QueryUnderstanding,
        chunks: list[RetrievedChunk],
        history_context: str,
    ) -> AsyncIterator[AnswerStreamEvent]:
        """Stream one answer under a fair model-admission semaphore.

        The semaphore limits simultaneous decodes only. It has no output-token
        or total-duration deadline; a queued request remains cancellable and a
        healthy generation may continue until EOS/context exhaustion.
        """

        queued_at = perf_counter()
        async with self._answer_admission:
            logger.info(
                "answer_admission queue_wait_ms=%.1f concurrency_limit=%d",
                (perf_counter() - queued_at) * 1000,
                self.settings.llm_answer_max_concurrency,
            )
            async for event in self._stream_answer(
                question=question,
                understanding=understanding,
                chunks=chunks,
                history_context=history_context,
            ):
                yield event

    async def _generate_answer_admitted(
        self,
        *,
        question: str,
        understanding: QueryUnderstanding,
        chunks: list[RetrievedChunk],
        history_context: str,
    ) -> FinalAnswer:
        """Run non-stream answer generation under the same fairness guard."""

        queued_at = perf_counter()
        async with self._answer_admission:
            logger.info(
                "answer_admission queue_wait_ms=%.1f concurrency_limit=%d",
                (perf_counter() - queued_at) * 1000,
                self.settings.llm_answer_max_concurrency,
            )
            return await self._generate_answer(
                question=question,
                understanding=understanding,
                chunks=chunks,
                history_context=history_context,
            )

    async def _stream_answer(
        self,
        *,
        question: str,
        understanding: QueryUnderstanding,
        chunks: list[RetrievedChunk],
        history_context: str,
    ) -> AsyncIterator[AnswerStreamEvent]:
        stream_method = getattr(self.llm, "stream_answer", None)
        if callable(stream_method):
            parameters = inspect.signature(stream_method).parameters
            if "history_context" in parameters:
                iterator = stream_method(
                    question,
                    understanding,
                    chunks,
                    history_context=history_context,
                )
            else:
                iterator = stream_method(question, understanding, chunks)
            async for event in iterator:
                if event.final is not None:
                    event.final = self._guide_incomplete_answer(event.final)
                    self._sanitize_catalog_answer(event.final)
                yield event
            return

        # Keep custom/test providers compatible even if they only implement
        # the original non-streaming LLM contract.
        final = await self._generate_answer(
            question=question,
            understanding=understanding,
            chunks=chunks,
            history_context=history_context,
        )
        visible_text = self._visible_final_text(final)
        if visible_text:
            yield AnswerStreamEvent(text_delta=visible_text)
        yield AnswerStreamEvent(final=final)

    async def _generate_answer(
        self,
        *,
        question: str,
        understanding: QueryUnderstanding,
        chunks: list[RetrievedChunk],
        history_context: str,
    ) -> FinalAnswer:
        method = self.llm.generate_answer
        parameters = inspect.signature(method).parameters
        if "history_context" in parameters:
            final = await method(
                question,
                understanding,
                chunks,
                history_context=history_context,
            )
        else:
            final = await method(question, understanding, chunks)
        final = self._guide_incomplete_answer(final)
        self._sanitize_catalog_answer(final)
        return final

    @staticmethod
    def _sanitize_catalog_answer(final: FinalAnswer) -> None:
        """Remove raw catalog/contract labels from visible model text."""

        if not final.answer:
            return
        final.answer = RagService._sanitize_catalog_text(final.answer)

    @staticmethod
    def _sanitize_catalog_text(text: str) -> str:
        cleaned = _CATALOG_METADATA_LEAK.sub(" ", str(text or ""))
        match = _ANSWER_CONTRACT_LEAK.search(cleaned)
        if match and cleaned[: match.start()].strip():
            cleaned = cleaned[: match.start()]
        cleaned = re.sub(r"(?im)^\s*(?:answer|anwser)\s*[:=]\s*", "", cleaned)
        cleaned = re.sub(r"\(\s*[,;]?\s*\)", "", cleaned)
        cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
        return re.sub(r"[ \t]{2,}", " ", cleaned).strip()

    @staticmethod
    def _guide_incomplete_answer(final: FinalAnswer) -> FinalAnswer:
        """Keep completion state structural; never classify prose by phrases."""

        # ``answerable`` is owned by the provider contract and the evidence
        # reconciliation step. Looking for Vietnamese negative phrases here
        # made equivalent answers behave differently and could downgrade a
        # grounded partial answer merely because it explained its limitation.
        if final.answerable:
            return final
        if (
            not final.answerable
            and final.answer
            and final.coverage_status == "partial"
            and bool(final.used_source_ids)
            and final.execution_status == "ok"
        ):
            # A provider may conservatively mark a useful, source-attributed
            # slice as not answerable while still returning no user slot or
            # follow-up. The evidence contract is the only safe basis for
            # promoting it; prose alone must never change this state.
            final.answerable = True
            return final
        # Preserve the provider's specific next step. A missing follow-up is
        # meaningful: the answer may already be sufficient, or the client can
        # choose a new question. Do not inject a canned invitation that can
        # make continuation turns repeat the same retrieval plan.
        return final

    def _evidence_contract(
        self,
        final: FinalAnswer,
        retrieval: RetrievalResult,
    ) -> tuple[str, list[str]]:
        """Derive a bounded evidence state and validate model source ids.

        The answer model may report the ids it actually used, but it cannot
        introduce ids that were not selected for this request. The fallback
        state is derived from retrieval availability so clients can distinguish
        a partial answer from a no-evidence answer without parsing prose.
        """

        selected_ids = {
            value
            for chunk in retrieval.selected_chunks
            for value in (chunk.chunk_id, chunk.document_id)
            if value
        }
        if final.coverage_status == "no_evidence":
            # A timeout/no-evidence fallback may still have selected ANN
            # candidates, but those candidates were not demonstrated to be
            # relevant. Do not turn them into citations merely because the
            # context builder selected them.
            return "no_evidence", []
        used_ids = [value for value in final.used_source_ids if value in selected_ids]
        status = final.coverage_status
        if status == "unknown":
            if final.execution_status != "ok":
                # Execution failure/truncation is orthogonal to evidence
                # coverage; do not relabel a catalog/model outage as a
                # semantic no-evidence answer.
                status = "unknown"
            elif retrieval.understanding.route != "rag":
                status = "complete" if final.answerable else "no_evidence"
            elif retrieval.selected_chunks and used_ids:
                status = "complete" if final.answerable else "partial"
            elif retrieval.selected_chunks:
                # Relevant context exists, but this provider did not return
                # attribution. Keep the answer usable while exposing an
                # unknown coverage state; never pretend every selected chunk
                # was used.
                status = "unknown"
            else:
                status = "no_evidence"
        if (
            retrieval.understanding.route == "rag"
            and status in {"complete", "partial"}
            and not used_ids
        ):
            status = "unknown" if retrieval.selected_chunks else "no_evidence"
        if (
            retrieval.understanding.route == "rag"
            and status in {"complete", "partial"}
            and not selected_ids
        ):
            status = "no_evidence"
        return status, used_ids

    @staticmethod
    def _next_action_state(
        understanding: QueryUnderstanding,
        final: FinalAnswer,
        request_id: str,
    ) -> dict[str, object]:
        """Persist a small versioned continuation state in message metadata.

        This is deliberately provider/schema agnostic: old rows remain valid,
        and the planner receives a stable id/target instead of answer prose.
        """

        target = next(
            (
                value.strip()
                for value in (
                    final.follow_up_question,
                    *final.evidence_gaps,
                    *final.user_slots,
                    *final.missing_information,
                    *understanding.deferred_questions,
                    understanding.focused_question,
                )
                if isinstance(value, str) and value.strip()
            ),
            "",
        )
        if final.execution_status != "ok":
            kind = "retry"
            target = ""
        elif understanding.route == "clarify" or final.user_slots:
            kind = "clarify"
        elif final.missing_information:
            # ``missing_information`` is the legacy user-slot signal. Prefer
            # it over a follow-up string so old providers remain compatible.
            kind = "clarify"
        elif final.evidence_gaps:
            kind = "investigate"
        elif understanding.deferred_questions:
            kind = "deferred"
        elif final.follow_up_question:
            kind = "investigate"
        else:
            kind = "none"
        if kind == "none":
            target = ""
        status = "pending" if kind != "none" else "completed"
        signature = json.dumps(
            {
                "kind": kind,
                "target": target,
                "missing": final.missing_information,
                "user_slots": final.user_slots,
                "evidence_gaps": final.evidence_gaps,
                "deferred": understanding.deferred_questions,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        action_id = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
        return {
            "version": 1,
            "id": action_id,
            "kind": kind,
            "status": status,
            "target": target,
            "scope": understanding.focused_question or understanding.resolved_question,
            "user_slots": final.user_slots,
            "evidence_gaps": final.evidence_gaps,
            "request_id": request_id,
        }

    @staticmethod
    def _visible_final_text(final: FinalAnswer) -> str:
        parts: list[str] = []
        if final.answer and final.answer.strip():
            parts.append(final.answer.strip())
        if (
            final.follow_up_question
            and (
                not final.answerable
                or final.coverage_status in {"partial", "conflicting"}
                or bool(final.missing_information)
            )
            and final.follow_up_question.strip() not in "\n".join(parts)
        ):
            parts.append(final.follow_up_question.strip())
        if final.clarification_options:
            existing = "\n".join(parts).lower()
            options = [
                f"- {option}"
                for option in final.clarification_options
                if option.lower() not in existing
            ]
            if options:
                parts.append("\n".join(options))
        return "\n\n".join(parts)

    async def _complete(
        self,
        *,
        request: RagQueryRequest,
        request_id: str,
        session_id: str,
        question_at: datetime,
        started: float,
        retrieval: RetrievalResult,
        final: FinalAnswer,
    ) -> RagQueryResponse:

        answer_at = datetime.now(timezone.utc)
        elapsed_ms = round((perf_counter() - started) * 1000, 1)

        logger.info(
            "rag_complete request_id=%s intent=%s embedding_dimension=%d "
            "candidate_count=%d selected_count=%d answerable=%s elapsed_ms=%.1f",
            request_id,
            retrieval.understanding.intent,
            len(retrieval.embedding_vector),
            len(retrieval.candidates),
            len(retrieval.selected_chunks),
            final.answerable,
            elapsed_ms,
        )

        # A grounded answer may still include a concise next-step hint. Only
        # clear missing-information details on the answerable branch.
        if not final.user_slots:
            final.user_slots = list(retrieval.understanding.user_slots)
        if not final.evidence_gaps:
            final.evidence_gaps = list(retrieval.understanding.evidence_gaps)
        if final.answerable:
            final.missing_information = []

        # Citations are a document-grounding contract. Never expose chunks
        # from a non-RAG route, even if a provider or a future code path leaves
        # stale retrieval data attached to the result.
        if self.settings.evidence_v2_enabled:
            coverage_status, used_source_ids = self._evidence_contract(final, retrieval)
        else:
            coverage_status, used_source_ids = "unknown", []
        final.coverage_status = coverage_status
        final.used_source_ids = used_source_ids
        if (
            retrieval.understanding.route == "rag"
            and coverage_status == "unknown"
            and retrieval.selected_chunks
            and not used_source_ids
            and "source_attribution" not in final.evidence_gaps
        ):
            final.evidence_gaps.append("source_attribution")
        if (
            retrieval.understanding.route == "rag"
            and coverage_status == "no_evidence"
            and final.answerable
        ):
            # A provider cannot mark a document-grounded answer complete when
            # this turn has no validated source attribution. Keep its prose
            # available for the user-facing limitation/follow-up, but expose
            # the structural state so clients and continuation logic do not
            # treat it as a verified answer.
            final.answerable = False
            if "source_attribution" not in final.evidence_gaps:
                final.evidence_gaps.append("source_attribution")
        cited_chunks = [
            chunk
            for chunk in retrieval.selected_chunks
            if chunk.chunk_id in used_source_ids or chunk.document_id in used_source_ids
        ]
        citations = (
            self._build_citations(cited_chunks)
            if retrieval.understanding.route == "rag"
            and retrieval.understanding.source_mode == "documents"
            and coverage_status in {"complete", "partial", "conflicting"}
            and bool(used_source_ids)
            else []
        )
        citation_payloads = [citation.model_dump(mode="json") for citation in citations]
        facet_ids = {
            str(facet.get("id"))
            for facet in retrieval.understanding.facets
            if isinstance(facet, dict) and facet.get("id")
        }
        final.covered_facet_ids = [
            facet_id for facet_id in final.covered_facet_ids if facet_id in facet_ids
        ]
        final.missing_facet_ids = [
            facet_id for facet_id in final.missing_facet_ids if facet_id in facet_ids
        ]
        next_action = (
            self._next_action_state(retrieval.understanding, final, request_id)
            if self.settings.planner_v2_enabled
            else None
        )
        if self.chat_repository is not None:
            assistant_text = self._visible_final_text(final)
            try:
                # Persistence has its own database/pool timeout and must not
                # inherit the answer generation clock. A long but healthy
                # answer must remain reloadable in chat history.
                await self._save_exchange_with_policy(
                    session_id=session_id,
                    request_id=request_id,
                    question=request.question,
                    answer=assistant_text,
                    answerable=final.answerable,
                    assistant_metadata={
                            "intent": retrieval.understanding.intent,
                            "route": retrieval.understanding.route,
                            "task_class": retrieval.understanding.task_class,
                            "source_mode": retrieval.understanding.source_mode,
                            "focused_question": retrieval.understanding.focused_question,
                            "deferred_questions": retrieval.understanding.deferred_questions,
                            "plan_version": retrieval.understanding.plan_version,
                            "action": retrieval.understanding.action,
                            "catalog_operation": retrieval.understanding.catalog_operation,
                            "catalog_entity_type": retrieval.understanding.catalog_entity_type,
                            "requires_broad_evidence": (
                                retrieval.understanding.requires_broad_evidence
                            ),
                            "facets": retrieval.understanding.facets,
                            "filter_provenance": retrieval.understanding.filter_provenance,
                            "temporal": retrieval.understanding.temporal,
                            "resolved_question": retrieval.understanding.resolved_question,
                            "keywords": retrieval.understanding.keywords,
                            "embedding_text": retrieval.understanding.embedding_text,
                            "rerank_text": retrieval.understanding.rerank_text,
                            "retrieval_trace": retrieval.understanding.retrieval_trace,
                            "filters": [item.model_dump(mode="json") for item in retrieval.filters],
                            "requested_filters": [
                                item.model_dump(mode="json")
                                for item in retrieval.understanding.filters
                            ],
                            "retrieval_status": retrieval.retrieval_status,
                            "rerank_status": retrieval.rerank_status,
                            "relaxation_reason": retrieval.relaxation_reason,
                            "missing_information": final.missing_information,
                            "user_slots": final.user_slots,
                            "evidence_gaps": final.evidence_gaps,
                            "follow_up_question": final.follow_up_question,
                            "clarification_options": final.clarification_options,
                            "coverage_status": final.coverage_status,
                            "used_source_ids": final.used_source_ids,
                            "covered_facet_ids": final.covered_facet_ids,
                            "missing_facet_ids": final.missing_facet_ids,
                            "next_action": next_action,
                            "contract_version": "rag-v2"
                            if self.settings.answer_v2_enabled
                            else "rag-v1",
                            "execution_status": final.execution_status,
                            "candidate_count": len(retrieval.candidates),
                            "selected_count": len(retrieval.selected_chunks),
                            # Keep readable source details in the message
                            # metadata so history can render the same evidence
                            # panel without changing the existing citation table.
                            "citations": citation_payloads,
                            "timing": {
                                "question_at": question_at.isoformat(),
                                "answer_at": answer_at.isoformat(),
                                "elapsed_ms": elapsed_ms,
                            },
                    },
                    citations=citation_payloads,
                    question_created_at=question_at,
                    answer_created_at=answer_at,
                )
            except Exception:
                # A history write must not turn a successfully generated answer
                # into a failed chat request. The exception is still visible in
                # backend logs for operations to investigate.
                logger.exception(
                    "chat_history_persist_failed request_id=%s session_id=%s",
                    request_id,
                    session_id,
                )

        return RagQueryResponse(
            contract_version=("rag-v2" if self.settings.answer_v2_enabled else "rag-v1"),
            execution_status=final.execution_status,
            request_id=request_id,
            session_id=session_id,
            question_at=question_at,
            answer_at=answer_at,
            elapsed_ms=elapsed_ms,
            answerable=final.answerable,
            answer=final.answer,
            follow_up_question=final.follow_up_question,
            missing_information=final.missing_information,
            clarification_options=final.clarification_options,
            user_slots=final.user_slots,
            evidence_gaps=final.evidence_gaps,
            coverage_status=final.coverage_status,
            used_source_ids=final.used_source_ids,
            covered_facet_ids=final.covered_facet_ids,
            missing_facet_ids=final.missing_facet_ids,
            next_action=next_action,
            citations=citations,
            intent=retrieval.understanding.intent,
            route=retrieval.understanding.route,
            source_mode=retrieval.understanding.source_mode,
            filters_applied=retrieval.filters,
            candidate_count=len(retrieval.candidates),
            selected_count=len(retrieval.selected_chunks),
            retrieval_status=(
                retrieval.retrieval_status
                if retrieval.retrieval_status in {"ok", "empty", "degraded", "error"}
                else "degraded"
            ),
            rerank_status=(
                retrieval.rerank_status
                if retrieval.rerank_status in {"ok", "skipped", "degraded", "timeout", "error"}
                else "error"
            ),
            relaxation_reason=retrieval.relaxation_reason,
        )

    def _build_citations(self, chunks: list[RetrievedChunk]) -> list[Citation]:
        chunks = sorted(
            chunks,
            key=lambda chunk: (chunk.rerank_score, chunk.retrieval_score),
            reverse=True,
        )[: self.settings.citation_k]
        return [
            Citation(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=self._citation_title(chunk.metadata),
                source_uri=self._citation_source_uri(chunk.metadata),
                filename=self._citation_filename(chunk.metadata),
                page_number=self._citation_page_number(chunk.metadata),
                section_path=self._citation_section_path(chunk.metadata),
                snippet=self._citation_snippet(chunk.content),
                score=chunk.rerank_score,
            )
            for chunk in chunks
        ]

    @staticmethod
    def _citation_title(metadata: dict[str, object]) -> str | None:
        value = metadata.get("title")
        return value.strip() if isinstance(value, str) and value.strip() else None

    @staticmethod
    def _citation_source_uri(metadata: dict[str, object]) -> str | None:
        value = metadata.get("source_uri")
        return value.strip() if isinstance(value, str) and value.strip() else None

    @staticmethod
    def _citation_filename(metadata: dict[str, object]) -> str | None:
        for field in ("original_filename", "file_name", "filename"):
            value = metadata.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()

        source_uri = RagService._citation_source_uri(metadata)
        if source_uri and "/" in source_uri:
            return source_uri.rsplit("/", 1)[-1] or None
        return source_uri

    @staticmethod
    def _citation_page_number(metadata: dict[str, object]) -> int | None:
        value = metadata.get("page_number")
        try:
            page = int(value) if value is not None else None
        except (TypeError, ValueError):
            return None
        return page if page and page >= 1 else None

    @staticmethod
    def _citation_section_path(metadata: dict[str, object]) -> list[str]:
        value = metadata.get("section_path")
        if not isinstance(value, list):
            return []
        return [item.strip() for item in value if isinstance(item, str) and item.strip()]

    @staticmethod
    def _citation_snippet(content: str, limit: int = 360) -> str | None:
        normalized = " ".join(content.split())
        if not normalized:
            return None
        if len(normalized) <= limit:
            return normalized

        clipped = normalized[:limit].rsplit(" ", 1)[0].rstrip(" ,;:")
        return f"{clipped}…"
