from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Banking RAG Backend"
    app_env: str = "development"

    database_url: str = (
        "postgresql+asyncpg://banking_rag:banking_rag_dev@127.0.0.1:5432/banking_rag"
    )

    vector_backend: Literal["milvus", "memory"] = "milvus"
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str | None = None
    milvus_collection: str = "banking_chunks"
    milvus_index_type: Literal[
        "GPU_CAGRA",
        "GPU_IVF_FLAT",
        "GPU_BRUTE_FORCE",
        "AUTOINDEX",
        "HNSW",
        "FLAT",
    ] = "GPU_CAGRA"
    milvus_metric_type: Literal["IP", "L2", "COSINE"] = "IP"
    milvus_gpu_search_width: int = Field(default=8, ge=1, le=32)
    milvus_gpu_itopk_size: int = Field(default=128, ge=1, le=4096)
    # GPU-IVF nprobe is the main recall/latency knob. 32 is a bounded default
    # for the current ~5k-chunk collection; offline reindex/evaluation can
    # raise it explicitly when recall matters more than interactive latency.
    milvus_gpu_nprobe: int = Field(default=32, ge=1, le=1024)

    minio_endpoint: str = "127.0.0.1:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "banking-documents"
    minio_secure: bool = False
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    chunk_size_chars: int = Field(default=1200, ge=200, le=10000)
    chunk_overlap_chars: int = Field(default=150, ge=0, le=2000)

    llm_provider: Literal["local", "http"] = "local"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    llm_timeout_seconds: float = Field(default=120.0, ge=1.0, le=600.0)
    # The answer stream is governed by an idle watchdog in the provider. It
    # must not be a total-generation deadline: a healthy model may need longer
    # for a broad answer while continuing to emit tokens.
    llm_stream_idle_timeout_seconds: float = Field(default=120.0, ge=5.0, le=600.0)
    # Number of extra connection attempts for the final answer stream. A
    # transient refusal from the remote model must not immediately fail the
    # user's chat after retrieval has already completed.
    llm_stream_retries: int = Field(default=2, ge=0, le=5)
    # The model server is shared by all request stages. Limit simultaneous
    # answer generations so a burst does not make every decode crawl; this is
    # admission/fairness control, not an output length or total-time deadline.
    llm_answer_max_concurrency: int = Field(default=2, ge=1, le=32)
    # Planner calls are shorter than answers, but they still consume the same
    # GPU. Keep a small independent admission pool so a burst of new turns
    # cannot starve answer decoding or the optional reranker. This is queue
    # fairness only; it does not cap planner output or request duration.
    llm_planner_max_concurrency: int = Field(default=4, ge=1, le=32)
    # Qwen/vLLM-compatible switch. False makes the model answer directly
    # without spending tokens on hidden reasoning traces.
    llm_enable_thinking: bool = False
    # DFLASH cannot be combined with grammar-constrained JSON/tool decoding.
    # Disable the structured planner contract only when the model server is
    # running DFLASH; the planner prompt and normalizer still validate the
    # returned JSON contract.
    llm_structured_query_planner: bool = True

    embedding_provider: Literal["local", "http"] = "local"
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_model: str | None = None
    embedding_dimension: int = Field(default=384, ge=8)
    # Text placed before a question, never before a document. Qwen3-Embedding
    # was trained with such an instruction on the query side only.
    embedding_query_prefix: str = ""

    reranker_provider: Literal["local", "http"] = "local"
    reranker_base_url: str | None = None
    reranker_api_key: str | None = None
    reranker_model: str | None = None
    reranker_api_style: Literal["tei", "cohere", "jina"] = "tei"
    # Reranking is optional. Fail fast and let the hybrid retrieval order
    # continue so a busy reranker cannot consume the whole interactive budget.
    # Includes normal gateway queue wait under a burst. This is an optional
    # stage timeout, not a total request deadline; retrieval still falls back
    # to its hybrid order if the reranker truly stalls.
    reranker_timeout_seconds: float = Field(default=8.0, ge=1.0, le=120.0)
    # Admission control is per backend process; the model server can still
    # micro-batch requests behind this bound. This avoids multiplying request
    # concurrency until the reranker queue dominates the interactive budget.
    # The gateway batches request pairs. Two backend callers keep each batch
    # below its measured sweet spot under interactive bursts; this avoids the
    # 6s fallback storm seen when four 48-document requests arrive together.
    reranker_max_concurrency: int = Field(default=2, ge=1, le=32)
    # Retrieval is intentionally wider than the old top-20/top-10 pipeline.
    # The final context builder fills a token budget instead of dropping the
    # long tail simply because its score is lower.
    # Interactive retrieval should not ship a thousand candidates through the
    # hybrid/fusion path when only a small reranked head is used downstream.
    candidate_k: int = Field(default=300, ge=1, le=2000)
    rerank_candidate_k: int = Field(default=20, ge=1, le=500)
    # The reranker always scores evidence for the "is there an answer" gate.
    # Letting it also reorder the hybrid list lowered nDCG@10 from 0.791 to
    # 0.767 on 236 Vietnamese legal questions with Qwen3-Reranker-0.6B, so the
    # hybrid order is kept. Turn this on for a stronger reranker, after measuring.
    rerank_reorders_candidates: bool = False
    # Broad/comparison plans need a wider reranked head so one strong document
    # cannot hide evidence for another target. This is still bounded to keep
    # the interactive request within its latency budget.
    rerank_broad_candidate_k: int = Field(default=48, ge=1, le=500)
    top_k: int = Field(default=8, ge=1, le=50)
    rerank_min_score: float = Field(default=0.25, ge=0.0, le=1.0)
    # The answer model is the dominant latency stage. Keep enough evidence for
    # grounded answers while avoiding a 16k-24k-token prompt on every turn.
    context_max_tokens: int = Field(default=5_000, ge=4_000, le=32_000)
    # Standard single-scope questions use a smaller context window to reduce
    # answer prefill latency. Broad/comparison plans retain context_max_tokens
    # so their evidence coverage is not traded for a faster but narrower answer.
    context_standard_max_tokens: int = Field(default=4_000, ge=2_500, le=32_000)
    # Keep a bounded session window. RagService keeps the newest part verbatim
    # and compresses older turns into compact continuity notes.
    history_max_tokens: int = Field(default=6_000, ge=2_000, le=25_000)
    history_recent_ratio: float = Field(default=0.65, ge=0.4, le=0.85)
    planner_history_max_tokens: int = Field(default=4_000, ge=500, le=10_000)
    answer_history_max_tokens: int = Field(default=2_000, ge=500, le=8_000)
    # Persistence has an independent operational budget. It never limits
    # answer generation; it only prevents a stalled database write from
    # holding an already-produced response forever. A retry uses a fresh DB
    # session so a cancelled SQLAlchemy transaction is not reused.
    chat_persistence_timeout_seconds: float = Field(default=30.0, ge=0.1, le=600.0)
    chat_persistence_retries: int = Field(default=1, ge=0, le=3)
    chat_persistence_retry_backoff_seconds: float = Field(default=0.25, ge=0.0, le=10.0)
    context_expansion_k: int = Field(default=48, ge=0, le=500)
    context_neighbor_radius: int = Field(default=1, ge=0, le=5)
    # When a single-document question produces a clearly stronger source,
    # avoid mixing weaker documents into the answer context. Comparisons and
    # per-target plans bypass this dominance gate.
    context_dominance_ratio: float = Field(default=0.99, ge=0.5, le=1.0)
    # Catalog and lexical rows are immutable between ingestion events. A short
    # TTL prevents every planner call from scanning the full collection while
    # bounding staleness when another worker ingests documents.
    vector_metadata_cache_ttl_seconds: float = Field(default=30.0, ge=0.0, le=3600.0)
    # ``None`` omits max_tokens from the answer request. The model server then
    # stops at EOS or its verified context limit; a small application cap must
    # not cut a valid answer and JSON contract in the middle.
    answer_max_tokens: int | None = Field(default=None, ge=256, le=32_000)
    # Deprecated compatibility setting. The request lifecycle no longer uses
    # one total deadline to cancel a healthy answer stream or persistence.
    response_deadline_seconds: float | None = Field(default=None, ge=5.0, le=600.0)
    # Planner output is a compact structured contract, separate from answer
    # prose. It remains bounded so malformed model output cannot grow without
    # limit while allowing rich multi-target plans.
    planner_max_tokens: int = Field(default=1_024, ge=512, le=8_000)
    citation_k: int = Field(default=20, ge=1, le=100)
    # Rollback switches are deliberately independent so a planner, answer or
    # evidence contract can be canaried per deployment without changing the
    # model or ANN index. They default on for the upgraded pipeline.
    planner_v2_enabled: bool = True
    evidence_v2_enabled: bool = True
    answer_v2_enabled: bool = True
    reranker_queue_policy_v2_enabled: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
