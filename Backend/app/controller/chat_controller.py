from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from app.dependencies import get_chat_history_service
from app.schemas.chat import (
    ChatSessionDetail,
    ChatSessionListResponse,
    ChatSessionRenameRequest,
    ChatSessionSummary,
)
from app.service.chat_history_service import ChatHistoryService

router = APIRouter(prefix="/v1/chat", tags=["chat history"])


@router.get("/sessions", response_model=ChatSessionListResponse)
async def list_chat_sessions(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: ChatHistoryService = Depends(get_chat_history_service),
) -> ChatSessionListResponse:
    return await service.list_sessions(limit=limit, offset=offset)


@router.get("/sessions/{session_id}", response_model=ChatSessionDetail)
async def get_chat_session(
    session_id: str,
    service: ChatHistoryService = Depends(get_chat_history_service),
) -> ChatSessionDetail:
    result = await service.get_session(session_id)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    return result


@router.patch("/sessions/{session_id}", response_model=ChatSessionSummary)
async def rename_chat_session(
    session_id: str,
    request: ChatSessionRenameRequest,
    service: ChatHistoryService = Depends(get_chat_history_service),
) -> ChatSessionSummary:
    result = await service.rename_session(session_id, request.title)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    return result


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat_session(
    session_id: str,
    service: ChatHistoryService = Depends(get_chat_history_service),
) -> Response:
    deleted = await service.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
