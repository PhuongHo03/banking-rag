from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database.session import get_db_session
from app.repos.chat_repository import ChatRepository
from app.repos.document_repository import DocumentRepository
from app.repos.milvus_vector_repository import MilvusVectorRepository
from app.repos.minio_file_repository import MinioFileRepository
from app.repos.vector_repository import InMemoryVectorRepository, VectorRepository
from app.service.chat_history_service import ChatHistoryService
from app.service.document_library_service import DocumentLibraryService
from app.service.document_parser import DocumentParser
from app.service.document_upload_service import DocumentUploadService
from app.service.http_providers import (
    ChatCompletionsLLMProvider,
    EmbeddingHttpProvider,
    RerankHttpProvider,
)
from app.service.ingestion_service import IngestionService
from app.service.providers import EmbeddingProvider, LLMProvider, Reranker
from app.service.rag_service import RagService

logger = logging.getLogger("app.dependencies")


@dataclass(slots=True)
class AppContainer:
    settings: Settings
    llm: LLMProvider
    embedding: EmbeddingProvider
    reranker: Reranker
    vector_repository: VectorRepository


@lru_cache
def get_container() -> AppContainer:
    settings = get_settings()

    if settings.llm_provider != "http":
        raise RuntimeError(
            "LLM_PROVIDER=local is test-only and is disabled for the running app; "
            "configure the hosted LLM with LLM_PROVIDER=http"
        )
    if not settings.llm_base_url or not settings.llm_model:
        raise RuntimeError("LLM_PROVIDER=http requires LLM_BASE_URL and LLM_MODEL")
    llm: LLMProvider = ChatCompletionsLLMProvider(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=settings.llm_timeout_seconds,
        stream_idle_timeout=settings.llm_stream_idle_timeout_seconds,
        stream_retries=settings.llm_stream_retries,
        enable_thinking=settings.llm_enable_thinking,
        structured_query_planner=settings.llm_structured_query_planner,
        answer_max_tokens=settings.answer_max_tokens,
        planner_max_tokens=settings.planner_max_tokens,
    )

    if settings.embedding_provider != "http":
        raise RuntimeError(
            "EMBEDDING_PROVIDER=local is test-only and is disabled for the running app; "
            "configure the hosted embedding model with EMBEDDING_PROVIDER=http"
        )
    if not settings.embedding_base_url or not settings.embedding_model:
        raise RuntimeError(
            "EMBEDDING_PROVIDER=http requires EMBEDDING_BASE_URL and EMBEDDING_MODEL"
        )
    embedding: EmbeddingProvider = EmbeddingHttpProvider(
        base_url=settings.embedding_base_url,
        api_key=settings.embedding_api_key,
        model=settings.embedding_model,
    )

    if settings.vector_backend == "milvus":
        vector_repository: VectorRepository = MilvusVectorRepository(
            uri=settings.milvus_uri,
            token=settings.milvus_token,
            collection=settings.milvus_collection,
            vector_size=settings.embedding_dimension,
            index_type=settings.milvus_index_type,
            metric_type=settings.milvus_metric_type,
            gpu_search_width=settings.milvus_gpu_search_width,
            gpu_itopk_size=settings.milvus_gpu_itopk_size,
            gpu_nprobe=settings.milvus_gpu_nprobe,
            metadata_cache_ttl_seconds=settings.vector_metadata_cache_ttl_seconds,
        )
    else:
        vector_repository = InMemoryVectorRepository()

    if settings.reranker_provider != "http":
        raise RuntimeError(
            "RERANKER_PROVIDER=local is test-only and is disabled for the running app; "
            "configure the hosted reranker with RERANKER_PROVIDER=http"
        )
    if not settings.reranker_base_url:
        raise RuntimeError("RERANKER_PROVIDER=http requires RERANKER_BASE_URL")
    reranker: Reranker = RerankHttpProvider(
        base_url=settings.reranker_base_url,
        api_key=settings.reranker_api_key,
        model=settings.reranker_model,
        api_style=settings.reranker_api_style,
        timeout=settings.reranker_timeout_seconds,
    )

    logger.info(
        "providers_initialized vector_backend=%s "
        "llm=%s model=%s base_url=%s "
        "thinking=%s "
        "embedding=%s model=%s base_url=%s dimension=%d "
        "reranker=%s model=%s base_url=%s api_style=%s",
        settings.vector_backend,
        settings.llm_provider,
        settings.llm_model,
        settings.llm_base_url,
        settings.llm_enable_thinking,
        settings.embedding_provider,
        settings.embedding_model,
        settings.embedding_base_url,
        settings.embedding_dimension,
        settings.reranker_provider,
        settings.reranker_model,
        settings.reranker_base_url,
        settings.reranker_api_style,
    )

    return AppContainer(
        settings=settings,
        llm=llm,
        embedding=embedding,
        reranker=reranker,
        vector_repository=vector_repository,
    )


async def close_container() -> None:
    """Close process-scoped HTTP pools during application shutdown."""

    if get_container.cache_info().currsize == 0:
        return
    container = get_container()
    for provider in (container.llm, container.embedding, container.reranker):
        close = getattr(provider, "aclose", None)
        if close is not None:
            await close()
    get_container.cache_clear()


def get_rag_service(
    session: AsyncSession = Depends(get_db_session),
    container: AppContainer = Depends(get_container),
) -> RagService:
    return RagService(
        settings=container.settings,
        llm=container.llm,
        embedding=container.embedding,
        reranker=container.reranker,
        vector_repository=container.vector_repository,
        chat_repository=ChatRepository(session),
    )


def get_chat_history_service(
    session: AsyncSession = Depends(get_db_session),
) -> ChatHistoryService:
    return ChatHistoryService(ChatRepository(session))


def get_ingestion_service(
    session: AsyncSession = Depends(get_db_session),
    container: AppContainer = Depends(get_container),
) -> IngestionService:
    return IngestionService(
        document_repository=DocumentRepository(session),
        vector_repository=container.vector_repository,
        embedding=container.embedding,
    )


@lru_cache
def get_file_storage() -> MinioFileRepository:
    settings = get_settings()
    return MinioFileRepository(
        endpoint=settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        bucket=settings.minio_bucket,
        secure=settings.minio_secure,
    )


def get_document_upload_service(
    ingestion: IngestionService = Depends(get_ingestion_service),
    storage: MinioFileRepository = Depends(get_file_storage),
    container: AppContainer = Depends(get_container),
) -> DocumentUploadService:
    return DocumentUploadService(
        ingestion=ingestion,
        parser=DocumentParser(),
        storage=storage,
        llm=container.llm,
        max_upload_bytes=container.settings.max_upload_bytes,
        chunk_size_chars=container.settings.chunk_size_chars,
        chunk_overlap_chars=container.settings.chunk_overlap_chars,
    )


def get_document_library_service(
    session: AsyncSession = Depends(get_db_session),
    ingestion: IngestionService = Depends(get_ingestion_service),
    storage: MinioFileRepository = Depends(get_file_storage),
) -> DocumentLibraryService:
    return DocumentLibraryService(
        repository=DocumentRepository(session),
        ingestion=ingestion,
        vector_repository=ingestion.vector_repository,
        storage=storage,
    )
