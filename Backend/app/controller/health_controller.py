from typing import Any

from fastapi import APIRouter, Depends

from app.dependencies import AppContainer, get_container

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    settings = container.settings
    return {
        "status": "ok",
        "environment": settings.app_env,
        "vector_backend": settings.vector_backend,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "llm_base_url": settings.llm_base_url,
        "llm_enable_thinking": settings.llm_enable_thinking,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "embedding_base_url": settings.embedding_base_url,
        "embedding_dimension": settings.embedding_dimension,
        "minio_endpoint": settings.minio_endpoint,
        "minio_bucket": settings.minio_bucket,
        "reranker_provider": settings.reranker_provider,
        "reranker_model": settings.reranker_model,
        "reranker_base_url": settings.reranker_base_url,
        "reranker_api_style": settings.reranker_api_style,
    }
