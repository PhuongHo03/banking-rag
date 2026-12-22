import asyncio
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.repos.chat_repository import _session_title
from app.repos.milvus_vector_repository import MilvusVectorRepository
from app.repos.vector_repository import (
    InMemoryVectorRepository,
    VectorRecord,
    VectorSearchResult,
)
from app.schemas.metadata import MetadataFilter
from app.schemas.rag import FinalAnswer, QueryUnderstanding, RagQueryRequest, RetrievedChunk
from app.service.local_providers import HashEmbeddingProvider, HeuristicLLMProvider, LexicalReranker
from app.service.providers import AnswerStreamEvent
from app.service.rag_service import RagService, RetrievalResult


class FinalAnswerProvider(HeuristicLLMProvider):
    async def understand_query(self, question: str):
        understanding = await super().understand_query(question)
        understanding.needs_clarification = True
        return understanding

    async def generate_answer(self, question, understanding, chunks):
        return FinalAnswer(answerable=True, answer="Câu trả lời có căn cứ.")


class ClarifyingPlannerProvider:
    async def understand_query(self, question: str) -> QueryUnderstanding:
        return QueryUnderstanding(
            original_question=question,
            resolved_question=question,
            intent="banking_knowledge_question",
            route="clarify",
            direct_answer="Bạn muốn tra cứu thông tin nào về thẻ nội địa?",
            embedding_text=question,
            rerank_text=question,
            needs_clarification=True,
            missing_information=["institution_id"],
            clarification_options=["Ngân hàng", "Mức phí"],
        )

    async def generate_answer(self, question, understanding, chunks):
        assert understanding.route == "rag"
        assert chunks
        return FinalAnswer(answerable=True, answer="Dựa trên thông tin trong tài liệu.")


class FailingReranker:
    async def rerank(self, question, chunks):
        raise TimeoutError("reranker unavailable")


class RetrievalPlanner(HeuristicLLMProvider):
    async def understand_query(self, question: str) -> QueryUnderstanding:
        return QueryUnderstanding(
            original_question=question,
            resolved_question=question,
            intent="document_question",
            route="rag",
            source_mode="documents",
            embedding_text=question,
            rerank_text=question,
        )


class StageBlockingLLM:
    """Provider that blocks at one lifecycle stage until the client cancels."""

    def __init__(self, stage: str, entered: asyncio.Event) -> None:
        self.stage = stage
        self.entered = entered
        self.block = asyncio.Event()

    async def understand_query(self, question: str) -> QueryUnderstanding:
        if self.stage == "planner":
            self.entered.set()
            await self.block.wait()
        return QueryUnderstanding(
            original_question=question,
            resolved_question=question,
            intent="document_question",
            route="rag",
            source_mode="documents",
            embedding_text=question,
            rerank_text=question,
        )

    async def generate_answer(
        self,
        question: str,
        understanding: QueryUnderstanding,
        chunks: list[RetrievedChunk],
    ) -> FinalAnswer:
        if self.stage == "answer":
            self.entered.set()
            await self.block.wait()
        return FinalAnswer(answerable=True, answer="unused")

    async def stream_answer(
        self,
        question: str,
        understanding: QueryUnderstanding,
        chunks: list[RetrievedChunk],
    ):
        if self.stage == "answer":
            self.entered.set()
            yield AnswerStreamEvent(text_delta="partial")
            await self.block.wait()
        yield AnswerStreamEvent(final=FinalAnswer(answerable=True, answer="done"))


class StageBlockingEmbedding:
    def __init__(self, entered: asyncio.Event) -> None:
        self.entered = entered
        self.block = asyncio.Event()

    async def embed(self, text: str) -> list[float]:
        self.entered.set()
        await self.block.wait()
        return [1.0] * 64


class StageBlockingReranker:
    def __init__(self, entered: asyncio.Event) -> None:
        self.entered = entered
        self.block = asyncio.Event()

    async def rerank(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        self.entered.set()
        await self.block.wait()
        return chunks


class StageVectorRepository:
    def __init__(self, entered: asyncio.Event) -> None:
        self.entered = entered
        self.block = asyncio.Event()
        self.chunk = VectorSearchResult(
            chunk_id="stage:0",
            document_id="stage",
            content="Thông tin giao dịch trong tài liệu.",
            metadata={"status": "active"},
            score=0.9,
        )

    async def search(self, **kwargs: object) -> list[VectorSearchResult]:
        self.entered.set()
        await self.block.wait()
        return [self.chunk]

    async def keyword_search(self, **kwargs: object) -> list[VectorSearchResult]:
        return [self.chunk]

    async def expand_neighbors(
        self,
        *args: object,
        **kwargs: object,
    ) -> list[VectorSearchResult]:
        return []


class CancelRecordingRepository:
    def __init__(self) -> None:
        self.statuses: list[str] = []
        self.partials: list[str] = []

    async def get_recent_messages(self, session_id: str) -> list[object]:
        return []

    async def record_user_turn(self, **kwargs: object) -> None:
        return None

    async def mark_request_status_detached(self, **kwargs: object) -> None:
        self.statuses.append(str(kwargs["status"]))

    async def save_partial_exchange_detached(self, **kwargs: object) -> None:
        self.partials.append(str(kwargs["answer"]))


def test_milvus_repository_is_configured_for_cuvs_gpu_cagra() -> None:
    repository = MilvusVectorRepository(
        uri="http://localhost:19530",
        token=None,
        collection="test_collection",
        vector_size=64,
        index_type="GPU_CAGRA",
        metric_type="IP",
    )

    index = repository._build_index_params()[0]
    assert index.index_type == "GPU_CAGRA"
    assert index.to_dict()["metric_type"] == "IP"
    assert repository._search_params(129)["params"]["itopk_size"] == 256


def test_milvus_metadata_reads_use_query_iterator_pages() -> None:
    class FakeIterator:
        def __init__(self) -> None:
            self.pages = [[{"metadata": {"institution_id": "a"}}], []]

        def next(self):
            return self.pages.pop(0)

        def close(self) -> None:
            return None

    class FakeClient:
        def query_iterator(self, **kwargs):
            assert kwargs["batch_size"] == 2048
            assert kwargs["limit"] == -1
            return FakeIterator()

    repository = MilvusVectorRepository(
        uri="http://localhost:19530",
        token=None,
        collection="test_collection",
        vector_size=64,
        index_type="GPU_CAGRA",
        metric_type="IP",
    )

    rows = repository._query_all_sync(FakeClient(), output_fields=["metadata"])

    assert rows == [{"metadata": {"institution_id": "a"}}]


def test_answer_state_is_not_classified_by_negative_phrases() -> None:
    final = RagService._guide_incomplete_answer(
        FinalAnswer(
            answerable=True,
            answer="Không tìm thấy thông tin cụ thể về sản phẩm.",
        )
    )

    assert final.answerable is True
    assert final.answer == "Không tìm thấy thông tin cụ thể về sản phẩm."
    assert final.follow_up_question is None


def test_partial_answer_wording_is_preserved_for_structural_reconciliation() -> None:
    final = RagService._guide_incomplete_answer(
        FinalAnswer(
            answerable=True,
            answer="Thông tin về quy trình này chưa được cung cấp đầy đủ.",
        )
    )

    assert final.answerable is True
    assert final.follow_up_question is None


def test_useful_partial_answer_without_gap_is_not_pending_clarification() -> None:
    final = RagService._guide_incomplete_answer(
        FinalAnswer(
            answerable=False,
            answer="Nguồn đã xác nhận bước đăng nhập và gửi yêu cầu.",
            coverage_status="partial",
            used_source_ids=["procedure:0"],
        )
    )

    assert final.answerable is True


def test_grounded_partial_answer_with_limit_is_not_downgraded_by_wording() -> None:
    final = RagService._guide_incomplete_answer(
        FinalAnswer(
            answerable=True,
            answer="Nguồn xác nhận mức phí A, nhưng chưa đủ để kết luận cho toàn bộ nhóm.",
            coverage_status="partial",
            used_source_ids=["fee:0"],
        )
    )

    assert final.answerable is True


def test_visible_text_keeps_targeted_follow_up_for_partial_answer() -> None:
    visible = RagService._visible_final_text(
        FinalAnswer(
            answerable=True,
            answer="Nguồn xác nhận bước đăng ký trực tuyến.",
            coverage_status="partial",
            missing_information=["Điều kiện hồ sơ"],
            follow_up_question="Bạn có muốn mình tìm kỹ điều kiện hồ sơ không?",
        )
    )

    assert "Nguồn xác nhận bước đăng ký trực tuyến." in visible
    assert "điều kiện hồ sơ" in visible


def test_timeout_fallback_has_no_domain_template_or_unbound_scope() -> None:
    understanding = QueryUnderstanding(
        original_question="Lãi suất hiện tại?",
        resolved_question="Lãi suất hiện tại?",
        intent="rate",
        route="rag",
        source_mode="documents",
        embedding_text="lãi suất hiện tại",
        rerank_text="lãi suất hiện tại",
    )
    retrieval = RetrievalResult(
        understanding=understanding,
        filters=[],
        embedding_vector=[],
        candidates=[],
        ranked_chunks=[],
        selected_chunks=[],
        context_token_estimate=0,
    )

    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )
    final = service._answer_timeout_fallback(retrieval, "")

    assert final.answer is None
    assert final.answerable is False
    assert final.execution_status == "timeout"
    assert final.coverage_status == "no_evidence"
    assert final.follow_up_question is None


def test_timeout_fallback_can_expose_only_a_strong_source_excerpt() -> None:
    understanding = QueryUnderstanding(
        original_question="Lãi suất hiện tại?",
        resolved_question="Lãi suất hiện tại?",
        intent="rate",
        route="rag",
        source_mode="documents",
        embedding_text="lãi suất hiện tại",
        rerank_text="lãi suất hiện tại",
    )
    chunk = RetrievedChunk(
        chunk_id="rate:0",
        document_id="rate-doc",
        content="Lãi suất tiền gửi kỳ hạn 12 tháng là 5,5%/năm.",
        metadata={},
        rerank_score=0.91,
    )
    retrieval = RetrievalResult(
        understanding=understanding,
        filters=[],
        embedding_vector=[],
        candidates=[],
        ranked_chunks=[chunk],
        selected_chunks=[chunk],
        context_token_estimate=10,
    )
    service = RagService(
        settings=Settings(embedding_dimension=64, rerank_min_score=0.25),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )

    final = service._answer_timeout_fallback(retrieval, "")

    assert final.answerable is False
    assert final.coverage_status == "partial"
    assert "5,5%" in (final.answer or "")
    assert final.used_source_ids == ["rate:0", "rate-doc"]


def test_context_dominance_drops_weak_cross_document_noise() -> None:
    service = RagService(
        settings=Settings(embedding_dimension=64, context_dominance_ratio=0.96),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )
    understanding = QueryUnderstanding(
        original_question="Quy trình của A",
        resolved_question="Quy trình của A",
        intent="procedure",
        route="rag",
        source_mode="documents",
        embedding_text="Quy trình của A",
        rerank_text="Quy trình của A",
        answer_mode="answer",
    )
    chunks = [
        SimpleNamespace(document_id="a", rerank_score=0.99),
        SimpleNamespace(document_id="a", rerank_score=0.98),
        SimpleNamespace(document_id="b", rerank_score=0.94),
    ]

    retained = service._filter_dominant_context_documents(chunks, understanding)

    assert {chunk.document_id for chunk in retained} == {"a"}


def test_context_scope_rechecks_as_of_date_on_neighbors() -> None:
    chunks = [
        SimpleNamespace(
            document_id="current",
            metadata={"effective_from": "2025-01-01", "effective_to": None},
        ),
        SimpleNamespace(
            document_id="future",
            metadata={"effective_from": "2027-01-01", "effective_to": None},
        ),
    ]

    retained = RagService._filter_context_scope(
        chunks,
        [],
        as_of_date=date(2026, 1, 1),
    )

    assert [chunk.document_id for chunk in retained] == ["current"]


def test_evidence_contract_rejects_unknown_source_ids_and_tracks_next_action() -> None:
    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )
    understanding = QueryUnderstanding(
        original_question="Phí chuyển khoản là bao nhiêu?",
        resolved_question="Phí chuyển khoản là bao nhiêu?",
        intent="fee",
        route="rag",
        source_mode="documents",
        embedding_text="Phí chuyển khoản là bao nhiêu?",
        rerank_text="Phí chuyển khoản là bao nhiêu?",
        missing_information=["loại giao dịch"],
    )
    chunk = RetrievedChunk(
        chunk_id="fee:0",
        document_id="fee-doc",
        content="Biểu phí chuyển khoản.",
        metadata={},
        rerank_score=0.9,
    )
    retrieval = RetrievalResult(
        understanding=understanding,
        filters=[],
        embedding_vector=[],
        candidates=[],
        ranked_chunks=[chunk],
        selected_chunks=[chunk],
        context_token_estimate=4,
    )
    final = FinalAnswer(
        answerable=False,
        answer="Có thông tin về biểu phí nhưng còn thiếu loại giao dịch.",
        missing_information=["loại giao dịch"],
        follow_up_question="Bạn muốn tra cứu loại giao dịch nào?",
        used_source_ids=["fee:0", "not-selected"],
    )

    status, used_ids = service._evidence_contract(final, retrieval)
    action = service._next_action_state(understanding, final, "req-1")

    assert status == "partial"
    assert used_ids == ["fee:0"]
    assert action["version"] == 1
    assert action["kind"] == "clarify"
    assert action["status"] == "pending"


@pytest.mark.asyncio
async def test_keyword_search_finds_exact_terms_without_vector_similarity() -> None:
    repository = InMemoryVectorRepository()
    await repository.upsert(
        [
            VectorRecord(
                chunk_id="report:0",
                document_id="report",
                content="SYSTEM MAP: Planner, embedding, Milvus, rerank, context, answer stream.",
                metadata={
                    "document_version": "1",
                    "title": "Banking RAG Architecture",
                    "status": "active",
                    "effective_from": "2026-01-01",
                },
                vector=[1.0, 0.0],
            ),
            VectorRecord(
                chunk_id="other:0",
                document_id="other",
                content="Thông tin tài khoản ngân hàng.",
                metadata={
                    "document_version": "1",
                    "title": "Tài khoản",
                    "status": "active",
                    "effective_from": "2026-01-01",
                },
                vector=[0.0, 1.0],
            ),
        ]
    )

    results = await repository.keyword_search(
        "Pipeline RAG trong báo cáo gồm những bước nào?",
        filters=[MetadataFilter(field="status", operator="eq", value="active")],
        limit=10,
    )

    assert results[0].document_id == "report"


@pytest.mark.asyncio
async def test_retrieval_recovers_untagged_product_family_within_institution() -> None:
    embedding = HashEmbeddingProvider(64)
    repository = InMemoryVectorRepository()
    content = "Sacombank chuyển tiền trong ngân hàng: chọn Giao dịch, Chuyển tiền, nhập người hưởng rồi xác nhận."
    await repository.upsert([
        VectorRecord(
            chunk_id="sacombank:transfer:0",
            document_id="sacombank:transfer",
            content=content,
            metadata={"status": "active", "institution_id": "sacombank", "title": "Hướng dẫn chuyển tiền"},
            vector=await embedding.embed(content),
        ),
        VectorRecord(
            chunk_id="other:transfer:0",
            document_id="other:transfer",
            content=content,
            metadata={"status": "active", "institution_id": "other_bank", "title": "Hướng dẫn chuyển tiền"},
            vector=await embedding.embed(content),
        ),
    ])
    service = RagService(
        settings=Settings(embedding_dimension=64, rerank_min_score=0.01),
        llm=RetrievalPlanner(),
        embedding=embedding,
        reranker=LexicalReranker(),
        vector_repository=repository,
    )
    question = "Sacombank chuyển tiền trong ngân hàng như thế nào?"
    understanding = QueryUnderstanding(
        original_question=question,
        resolved_question=question,
        intent="procedure",
        route="rag",
        source_mode="documents",
        embedding_text=question,
        rerank_text=question,
        filters=[
            MetadataFilter(field="institution_id", operator="eq", value="sacombank"),
            MetadataFilter(field="product_family", operator="eq", value="transfer"),
        ],
        filter_confidence={"institution_id": 1.0, "product_family": 1.0},
    )

    retrieval = await service._retrieve(
        RagQueryRequest(question=question), question=question, understanding=understanding
    )

    assert retrieval.relaxation_reason == "product_family_filter_relaxed"
    assert {item.document_id for item in retrieval.selected_chunks} == {"sacombank:transfer"}
    assert all(item.field != "product_family" for item in retrieval.filters)
    assert any(item.field == "institution_id" for item in retrieval.filters)


@pytest.mark.asyncio
async def test_reranker_failure_keeps_retrieved_evidence_degraded() -> None:
    embedding = HashEmbeddingProvider(64)
    repository = InMemoryVectorRepository()
    content = "Phí chuyển khoản nội bộ được quy định trong biểu phí hiện hành."
    await repository.upsert(
        [
            VectorRecord(
                chunk_id="fee:0",
                document_id="fee",
                content=content,
                metadata={"status": "active", "title": "Biểu phí"},
                vector=await embedding.embed(content),
            )
        ]
    )
    service = RagService(
        settings=Settings(embedding_dimension=64, rerank_min_score=0.01),
        llm=RetrievalPlanner(),
        embedding=embedding,
        reranker=FailingReranker(),
        vector_repository=repository,
    )

    understanding = await service._understand_query("phí chuyển khoản", "")
    retrieval = await service._retrieve(
        RagQueryRequest(question="phí chuyển khoản"),
        question="phí chuyển khoản",
        understanding=understanding,
    )

    assert retrieval.rerank_status == "degraded"
    assert retrieval.selected_chunks
    assert service._has_relevant_evidence(retrieval)


class ReversingReranker:
    async def rerank(self, question, chunks):
        for score, chunk in enumerate(chunks, start=1):
            chunk.rerank_score = score / len(chunks)
        return sorted(chunks, key=lambda chunk: -chunk.rerank_score)


@pytest.mark.asyncio
@pytest.mark.parametrize("reorders", [False, True])
async def test_reranker_scores_evidence_and_reorders_only_when_asked(reorders: bool) -> None:
    embedding = HashEmbeddingProvider(64)
    repository = InMemoryVectorRepository()
    for name, content in (
        ("a", "Phí chuyển khoản nội bộ là miễn phí."),
        ("b", "Phí thường niên của thẻ."),
        ("c", "Giờ làm việc của chi nhánh."),
    ):
        await repository.upsert(
            [
                VectorRecord(
                    chunk_id=f"{name}:0",
                    document_id=name,
                    content=content,
                    metadata={"status": "active"},
                    vector=await embedding.embed(content),
                )
            ]
        )
    service = RagService(
        settings=Settings(embedding_dimension=64, rerank_reorders_candidates=reorders),
        llm=RetrievalPlanner(),
        embedding=embedding,
        reranker=ReversingReranker(),
        vector_repository=repository,
    )

    retrieval = await service._retrieve(
        RagQueryRequest(question="phí chuyển khoản"),
        question="phí chuyển khoản",
        understanding=await service._understand_query("phí chuyển khoản", ""),
    )

    hybrid = [item.chunk_id for item in retrieval.candidates]
    assert len(hybrid) == 3
    ranked = [chunk.chunk_id for chunk in retrieval.ranked_chunks]
    assert ranked == (hybrid[::-1] if reorders else hybrid)
    assert max(chunk.rerank_score for chunk in retrieval.ranked_chunks) == 1.0
    assert retrieval.rerank_status == "ok"


@pytest.mark.asyncio
async def test_persistence_retries_on_a_fresh_operation_without_answer_deadline() -> None:
    service = RagService(
        settings=Settings(
            embedding_dimension=64,
            chat_persistence_timeout_seconds=0.1,
            chat_persistence_retries=1,
            chat_persistence_retry_backoff_seconds=0,
        ),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )
    calls: list[str] = []

    async def operation() -> None:
        calls.append("request_session")
        raise RuntimeError("request transaction is broken")

    async def detached_operation() -> None:
        calls.append("fresh_session")

    persisted = await service._run_persistence_call(
        operation=operation,
        detached_operation=detached_operation,
        request_id="req-retry",
        stage="exchange",
    )

    assert persisted is True
    assert calls == ["request_session", "fresh_session"]


@pytest.mark.asyncio
async def test_persistence_timeout_does_not_downgrade_generated_answer() -> None:
    service = RagService(
        settings=Settings(
            embedding_dimension=64,
            chat_persistence_timeout_seconds=0.1,
            chat_persistence_retries=0,
        ),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )
    calls: list[str] = []

    async def slow_operation(**kwargs: object) -> None:
        await asyncio.sleep(1)

    async def mark_failed(**kwargs: object) -> None:
        calls.append(str(kwargs["status"]))

    service.chat_repository = SimpleNamespace(
        save_exchange=slow_operation,
        mark_request_status_detached=mark_failed,
    )

    await service._save_exchange_with_policy(
        session_id="session-slow",
        request_id="req-slow",
        question="Phí chuyển khoản là bao nhiêu?",
        answer="Nguồn xác nhận mức phí.",
        answerable=True,
        assistant_metadata={},
        citations=[],
        question_created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        answer_created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    assert calls == ["persistence_failed"]


@pytest.mark.asyncio
async def test_retrieval_cancellation_cleans_up_parallel_search_tasks() -> None:
    cancelled: set[str] = set()

    class SlowVectorRepository:
        async def search(self, **kwargs: object) -> list[VectorSearchResult]:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.add("vector")
                raise
            return []

        async def keyword_search(self, **kwargs: object) -> list[VectorSearchResult]:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.add("keyword")
                raise
            return []

        async def expand_neighbors(
            self,
            *args: object,
            **kwargs: object,
        ) -> list[VectorSearchResult]:
            return []

    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=SlowVectorRepository(),
    )
    understanding = QueryUnderstanding(
        original_question="Phí chuyển khoản là bao nhiêu?",
        resolved_question="Phí chuyển khoản là bao nhiêu?",
        intent="fee",
        route="rag",
        source_mode="documents",
        embedding_text="Phí chuyển khoản",
        rerank_text="Phí chuyển khoản",
    )
    task = asyncio.create_task(
        service._retrieve(
            RagQueryRequest(question="Phí chuyển khoản là bao nhiêu?"),
            question="Phí chuyển khoản là bao nhiêu?",
            understanding=understanding,
        )
    )
    await asyncio.sleep(0.01)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled == {"vector", "keyword"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["planner", "embedding", "retrieve", "rerank", "answer"])
async def test_stream_cancellation_at_each_pipeline_stage_persists_terminal_state(
    stage: str,
) -> None:
    entered = asyncio.Event()
    repository = CancelRecordingRepository()
    blocking_llm = StageBlockingLLM(stage, entered)

    if stage == "embedding":
        embedding = StageBlockingEmbedding(entered)
    else:
        embedding = HashEmbeddingProvider(64)

    if stage in {"retrieve", "rerank", "answer"}:
        vector_repository = StageVectorRepository(entered)
        # The retrieve stage itself blocks vector search; later stages need the
        # search to finish so their own blocking provider becomes observable.
        if stage in {"rerank", "answer"}:
            vector_repository.block.set()
    else:
        vector_repository = InMemoryVectorRepository()

    if stage == "rerank":
        reranker = StageBlockingReranker(entered)
    else:
        reranker = LexicalReranker()

    service = RagService(
        settings=Settings(
            embedding_dimension=64,
            chat_persistence_timeout_seconds=1,
            chat_persistence_retries=0,
        ),
        llm=blocking_llm,
        embedding=embedding,
        reranker=reranker,
        vector_repository=vector_repository,
        chat_repository=repository,
    )

    async def consume() -> None:
        async for _event in service.stream_query(
            RagQueryRequest(
                question="Phí giao dịch là bao nhiêu?",
                session_id=f"cancel-stage-{stage}",
            )
        ):
            await asyncio.sleep(0)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(entered.wait(), timeout=1)
    # Let the answer delta reach stream_partial_text before disconnecting.
    await asyncio.sleep(0.01)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    if stage == "answer":
        assert repository.partials == ["partial"]
        assert repository.statuses == []
    else:
        assert repository.statuses == ["cancelled"]
        assert repository.partials == []


def test_hybrid_fusion_promotes_keyword_result_into_rerank_window() -> None:
    vector_candidates = [
        VectorSearchResult(
            chunk_id=f"vector:{index}",
            document_id="other",
            content="unrelated",
            metadata={},
            score=1.0 - index / 1000,
        )
        for index in range(100)
    ]
    keyword_candidate = VectorSearchResult(
        chunk_id="report:system-map",
        document_id="report",
        content="Pipeline RAG: Planner, embedding, Milvus, rerank, context, answer stream.",
        metadata={},
        score=0.9,
    )

    merged = RagService._merge_retrieval_candidates(
        vector_candidates,
        [keyword_candidate],
        limit=100,
    )

    assert merged[0].document_id == "report"


def test_planner_history_does_not_replay_stale_failed_answers() -> None:
    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )
    history = [
        SimpleNamespace(
            role="user",
            content="bạn từ file này nêu rõ cấu hình của DGX Spark được không?",
            metadata_json={},
        ),
        SimpleNamespace(
            role="assistant",
            content="Mình không thể xem file hay cấu hình kỹ thuật.",
            answerable=False,
            metadata_json={},
        ),
    ]

    planner_history = service._build_planner_history(history, None)
    answer_history = service._build_history_context(history)

    assert "bạn từ file này" in planner_history
    assert "không thể xem file" not in planner_history
    assert "không thể xem file" not in answer_history


def test_planner_history_preserves_topic_and_pending_next_step() -> None:
    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )
    planner_history = service._build_planner_history(
        [
            SimpleNamespace(
                role="user",
                content="quy trình mở thẻ acb",
                metadata_json={},
            ),
            SimpleNamespace(
                role="assistant",
                content="Câu trả lời chưa đủ.",
                answerable=False,
                metadata_json={
                    "focused_question": "Quy trình mở thẻ mới tại ACB",
                    "filters": [
                        {"field": "institution_id", "value": "acb"},
                        {"field": "domain", "value": "card"},
                    ],
                    "missing_information": ["loại thẻ"],
                    "follow_up_question": "Bạn có muốn mình tìm hiểu kỹ hơn không?",
                },
            ),
        ],
        None,
    )

    assert "PRIOR_TURN:" in planner_history
    assert "topic=Quy trình mở thẻ mới tại ACB" in planner_history
    assert "scope=institution_id=acb; domain=card" in planner_history
    assert "next_step=Bạn có muốn mình tìm hiểu kỹ hơn không?" in planner_history


def test_history_compacts_distant_turns_and_preserves_recent_turns() -> None:
    service = RagService(
        settings=Settings(
            embedding_dimension=64,
            history_max_tokens=4000,
            history_recent_ratio=0.65,
        ),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )
    history = []
    for index in range(12):
        history.extend(
            [
                SimpleNamespace(
                    role="user",
                    content=f"Câu hỏi cũ {index}: kiểm tra điều kiện sản phẩm số {index} "
                    + " với thông tin chi tiết " * 35,
                    metadata_json={},
                ),
                SimpleNamespace(
                    role="assistant",
                    content=f"Câu trả lời cũ {index}: căn cứ và điều kiện áp dụng "
                    + " theo tài liệu ngân hàng " * 35,
                    answerable=True,
                    metadata_json={
                        "resolved_question": f"Chủ đề cũ {index}",
                        "filters": [
                            {
                                "field": "institution_id",
                                "value": "techcombank",
                            }
                        ],
                    },
                ),
            ]
        )

    context = service._build_history_context(history)

    assert "TÓM TẮT HỘI THOẠI CŨ" in context
    assert "Câu hỏi cũ 11:" in context
    assert "Chủ đề cũ" in context
    assert service._estimate_tokens(context) <= 4000
    assert "thông tin chi tiết thông tin chi tiết thông tin chi tiết" not in context


def test_auto_session_title_is_bounded() -> None:
    title = _session_title("Một câu hỏi rất dài " * 20)

    assert len(title) <= 80
    assert title.endswith("…")


def test_system_catalog_without_answer_provider_exposes_structured_failure() -> None:
    understanding = QueryUnderstanding(
        original_question="Bạn đang hỗ trợ bao nhiêu tổ chức?",
        resolved_question="Số lượng tổ chức được hỗ trợ",
        intent="system_inventory",
        route="direct",
        source_mode="system_catalog",
        answer_mode="count",
        embedding_text="",
        rerank_text="",
        available_institutions=[
            {"id": "alpha", "name": "Alpha"},
            {"id": "beta", "name": "Beta"},
        ],
    )

    final = RagService._route_answer(understanding)

    assert final.answerable is False
    assert final.answer is None
    assert final.execution_status == "error"
    assert final.evidence_gaps == ["catalog_answer_generation"]


def test_system_catalog_does_not_label_unclassified_entries_as_banks() -> None:
    understanding = QueryUnderstanding(
        original_question="Có bao nhiêu ngân hàng được hỗ trợ?",
        resolved_question= "Danh sách ngân hàng được hỗ trợ",
        intent="system_inventory",
        route="direct",
        source_mode="system_catalog",
        answer_mode="count",
        catalog_operation="count_and_list",
        catalog_entity_type="bank",
        embedding_text="",
        rerank_text="",
        available_institutions=[
            {"id": "alpha", "name": "Alpha", "institution_type": "unknown"},
            {"id": "beta", "name": "Beta", "institution_type": "unknown"},
        ],
    )

    final = RagService._route_answer(understanding)

    assert final.answerable is False
    assert final.execution_status == "error"
    assert final.answer is None


def test_retrieval_keeps_original_surface_with_planner_rewrite() -> None:
    assert RagService._combined_retrieval_text(
        "mo the techcombank",
        "hướng dẫn mở tài khoản tại Techcombank",
    ) == "hướng dẫn mở tài khoản tại Techcombank mo the techcombank"


def test_direct_answer_keeps_deferred_work_in_structured_state() -> None:
    understanding = QueryUnderstanding(
        original_question="A, B và C",
        resolved_question="Thông tin về A và B",
        intent="multi_scope_request",
        route="direct",
        source_mode="conversation",
        direct_answer="Mình sẽ xử lý A và B trước.",
        embedding_text="",
        rerank_text="",
        deferred_questions=["Thông tin về C"],
    )

    final = RagService._route_answer(understanding)

    assert final.answer == "Mình sẽ xử lý A và B trước."
    assert understanding.deferred_questions == ["Thông tin về C"]


def test_work_scope_guard_does_not_cap_legacy_target_lists() -> None:
    understanding = QueryUnderstanding(
        plan_version=1,
        original_question="Điều kiện áp dụng cho bốn khu vực",
        resolved_question="Điều kiện áp dụng cho bốn khu vực",
        intent="multi_scope_request",
        route="rag",
        scope_mode="aggregate",
        answer_mode="answer",
        embedding_text="điều kiện áp dụng",
        rerank_text="Điều kiện áp dụng cho bốn khu vực",
        filters=[
            MetadataFilter(
                field="region",
                operator="eq",
                value=["north", "central", "south", "island"],
            )
        ],
    )

    RagService._enforce_work_scope(understanding)

    assert understanding.scope_mode == "aggregate"
    assert understanding.filters[0].operator == "eq"
    assert understanding.filters[0].value == ["north", "central", "south", "island"]
    assert understanding.deferred_questions == []


def test_work_scope_guard_keeps_aggregate_list_intact() -> None:
    understanding = QueryUnderstanding(
        original_question="Liệt kê các khu vực",
        resolved_question="Liệt kê các khu vực",
        intent="aggregate_list",
        route="rag",
        answer_mode="list",
        embedding_text="danh sách khu vực",
        rerank_text="Liệt kê các khu vực",
        filters=[
            MetadataFilter(
                field="region",
                operator="in",
                value=["north", "central", "south", "island"],
            )
        ],
    )

    RagService._enforce_work_scope(understanding)

    assert understanding.scope_mode == "aggregate"
    assert understanding.filters[0].value == [
        "north",
        "central",
        "south",
        "island",
    ]


def test_work_scope_guard_does_not_invent_or_cap_institutions() -> None:
    understanding = QueryUnderstanding(
        plan_version=1,
        original_question=(
            "Thông tin mở thẻ hoặc đăng ký của ACB BIDV CIMB Việt Nam HDBank KienlongBank MoMo MSB"
        ),
        resolved_question="ACB, BIDV, CIMB Việt Nam, HDBank, KienlongBank, MoMo, MSB",
        intent="banking_knowledge_question",
        route="rag",
        scope_mode="per_target",
        answer_mode="answer",
        embedding_text="ACB BIDV CIMB Việt Nam HDBank KienlongBank MoMo MSB",
        rerank_text="ACB BIDV CIMB Việt Nam HDBank KienlongBank MoMo MSB",
        focused_question="ACB, BIDV, Vietcombank",
    )

    RagService._enforce_work_scope(
        understanding,
        available_institutions=[
            {"id": "acb", "name": "ACB"},
            {"id": "bidv", "name": "BIDV"},
            {"id": "cimb_vn", "name": "CIMB Việt Nam"},
            {"id": "hdbank", "name": "HDBank"},
            {"id": "kienlongbank", "name": "KienlongBank"},
            {"id": "momo", "name": "MoMo"},
            {"id": "msb", "name": "MSB"},
            {"id": "vietcombank", "name": "Vietcombank"},
        ],
    )

    assert understanding.filters == []
    assert "Vietcombank" in (understanding.focused_question or "")
    assert understanding.deferred_questions == []


@pytest.mark.asyncio
async def test_planner_owns_document_route_without_keyword_override() -> None:
    class UnsupportedPlanner:
        async def understand_query(self, question: str) -> QueryUnderstanding:
            return QueryUnderstanding(
                original_question=question,
                resolved_question=question,
                intent="technical question",
                route="unsupported",
                direct_answer="Không hỗ trợ.",
                embedding_text=question,
                rerank_text=question,
            )

    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=UnsupportedPlanner(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )

    understanding = await service._understand_query(
        "Bạn có thể đọc thông tin trong file datasheet này không?",
        "USER: các câu hỏi cũ",
    )

    assert understanding.route == "unsupported"
    assert understanding.direct_answer == "Không hỗ trợ."


@pytest.mark.asyncio
async def test_direct_route_uses_planner_generated_answer_without_retrieval() -> None:
    class DirectPlanner:
        async def understand_query(self, question: str) -> QueryUnderstanding:
            return QueryUnderstanding(
                original_question=question,
                resolved_question=question,
                intent="greeting",
                route="direct",
                direct_answer="Generated by the planner.",
                embedding_text=question,
                rerank_text=question,
            )

    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=DirectPlanner(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )

    response = await service.query(
        RagQueryRequest(question="Hiện tại hệ thống có bao nhiêu models?")
    )

    assert response.answerable is True
    assert response.candidate_count == 0
    assert response.selected_count == 0
    assert response.answer == "Generated by the planner."


@pytest.mark.asyncio
async def test_clarify_route_is_not_promoted_by_broad_retrieval() -> None:
    embedding = HashEmbeddingProvider(64)
    vector_repository = InMemoryVectorRepository()
    content = "Thẻ nội địa Vietcombank có mức phí phát hành theo biểu phí của ngân hàng."
    await vector_repository.upsert(
        [
            VectorRecord(
                chunk_id="vcb-card:0",
                document_id="vcb-card",
                content=content,
                metadata={
                    "document_version": "1",
                    "title": "Thẻ nội địa Vietcombank",
                    "status": "active",
                    "effective_from": "2024-01-01",
                },
                vector=await embedding.embed(content),
            )
        ]
    )

    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=ClarifyingPlannerProvider(),
        embedding=embedding,
        reranker=LexicalReranker(),
        vector_repository=vector_repository,
    )

    response = await service.query(RagQueryRequest(question="thẻ nội địa"))

    assert response.answerable is False
    assert response.answer == "Bạn muốn tra cứu thông tin nào về thẻ nội địa?"
    assert response.candidate_count == 0
    assert response.selected_count == 0
    assert response.citations == []


@pytest.mark.asyncio
async def test_clarify_route_stays_clarify_when_retrieval_has_no_evidence() -> None:
    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=ClarifyingPlannerProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )

    response = await service.query(RagQueryRequest(question="thẻ nội địa"))

    assert response.answerable is False
    assert response.answer == "Bạn muốn tra cứu thông tin nào về thẻ nội địa?"
    assert response.candidate_count == 0
    assert response.selected_count == 0


@pytest.mark.asyncio
async def test_query_understanding_extracts_card_and_year_filter() -> None:
    provider = HeuristicLLMProvider()

    understanding = await provider.understand_query(
        "Từ năm 2024 thì ngân hàng này có bao nhiêu thẻ?"
    )

    assert understanding.answer_mode == "count"
    assert "card" in [
        item.value for item in understanding.filters if item.field == "product_family"
    ]
    assert any(
        item.field == "effective_from" and item.operator == "gte" and item.value == "2024-01-01"
        for item in understanding.filters
    )


@pytest.mark.asyncio
async def test_rag_filters_old_documents_and_returns_citation() -> None:
    embedding = HashEmbeddingProvider(64)
    vector_repository = InMemoryVectorRepository()
    document_metadata = {
        "document_version": "2024",
        "title": "Danh mục thẻ 2024",
        "source_uri": "https://example.test/cards-2024",
        "status": "active",
        "product_family": "card",
        "effective_from": "2024-01-01",
    }
    old_metadata = {**document_metadata, "effective_from": "2023-01-01"}
    current_content = "Năm 2024 ngân hàng cung cấp thẻ thanh toán và thẻ tín dụng."
    old_content = "Năm 2023 ngân hàng cung cấp sản phẩm cũ."
    await vector_repository.upsert(
        [
            VectorRecord(
                chunk_id="current:0",
                document_id="current",
                content=current_content,
                metadata=document_metadata,
                vector=await embedding.embed(current_content),
            ),
            VectorRecord(
                chunk_id="old:0",
                document_id="old",
                content=old_content,
                metadata=old_metadata,
                vector=await embedding.embed(old_content),
            ),
        ]
    )

    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=HeuristicLLMProvider(),
        embedding=embedding,
        reranker=LexicalReranker(),
        vector_repository=vector_repository,
    )
    response = await service.query(
        RagQueryRequest(
            question="Từ năm 2024 ngân hàng có những sản phẩm thẻ nào?",
            top_k=2,
        )
    )

    assert response.answerable is True
    assert response.candidate_count == 1
    assert response.citations[0].document_id == "current"


@pytest.mark.asyncio
async def test_rag_abstains_when_question_has_no_context_overlap() -> None:
    embedding = HashEmbeddingProvider(64)
    vector_repository = InMemoryVectorRepository()
    content = "Biểu phí chuyển khoản liên ngân hàng dành cho khách hàng cá nhân."
    await vector_repository.upsert(
        [
            VectorRecord(
                chunk_id="fee:0",
                document_id="fee",
                content=content,
                metadata={
                    "document_version": "1",
                    "title": "Biểu phí",
                    "status": "active",
                    "effective_from": "2024-01-01",
                },
                vector=await embedding.embed(content),
            )
        ]
    )

    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=HeuristicLLMProvider(),
        embedding=embedding,
        reranker=LexicalReranker(),
        vector_repository=vector_repository,
    )
    response = await service.query(RagQueryRequest(question="Cách định giá bất động sản thế nào?"))

    assert response.answerable is False
    assert response.follow_up_question is None
    assert response.coverage_status == "no_evidence"
    assert response.missing_information == ["retrieval_scope"]


@pytest.mark.asyncio
async def test_follow_up_uses_missing_context_dimension() -> None:
    embedding = HashEmbeddingProvider(64)
    vector_repository = InMemoryVectorRepository()
    content = "Phí chuyển khoản liên ngân hàng được áp dụng theo từng kênh."
    await vector_repository.upsert(
        [
            VectorRecord(
                chunk_id="fee:channel",
                document_id="fee",
                content=content,
                metadata={
                    "document_version": "1",
                    "title": "Biểu phí chuyển khoản",
                    "status": "active",
                    "effective_from": "2024-01-01",
                    "domain": ["transfer"],
                    "service_scope": ["fee"],
                    "channel": ["mobile_banking", "branch"],
                },
                vector=await embedding.embed(content),
            )
        ]
    )

    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=HeuristicLLMProvider(),
        embedding=embedding,
        reranker=LexicalReranker(),
        vector_repository=vector_repository,
    )
    response = await service.query(RagQueryRequest(question="Phí chuyển khoản là bao nhiêu?"))

    assert response.answerable is False
    assert response.missing_information == ["channel"]
    assert response.follow_up_question is None


@pytest.mark.asyncio
async def test_final_llm_answer_suppresses_fallback() -> None:
    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=FinalAnswerProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )

    response = await service.query(RagQueryRequest(question="Câu hỏi cần làm rõ"))

    assert response.answerable is False
    assert response.answer == "Câu trả lời có căn cứ."
    assert response.follow_up_question is None
    assert response.missing_information == []


@pytest.mark.asyncio
async def test_stream_query_emits_deltas_and_complete_response() -> None:
    service = RagService(
        settings=Settings(embedding_dimension=64),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(64),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )

    events = [
        event
        async for event in service.stream_query(
            RagQueryRequest(question="Cách định giá bất động sản thế nào?")
        )
    ]

    assert events[0]["type"] == "start"
    complete = next(event for event in events if event["type"] == "complete")
    assert complete["response"]["answerable"] is False


def test_rag_request_accepts_short_messages() -> None:
    assert RagQueryRequest(question="hi").question == "hi"
