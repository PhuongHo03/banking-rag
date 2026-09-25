import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.dependencies import get_rag_service
from app.schemas.rag import RagQueryRequest, RagQueryResponse
from app.service.rag_service import RagService

router = APIRouter(prefix="/v1/rag", tags=["rag"])


@router.post("/query", response_model=RagQueryResponse)
async def query_rag(
    request: RagQueryRequest,
    service: RagService = Depends(get_rag_service),
) -> RagQueryResponse:
    return await service.query(request)


@router.post("/query/stream")
async def stream_rag_query(
    request: RagQueryRequest,
    service: RagService = Depends(get_rag_service),
) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        async for event in service.stream_query(request):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )
