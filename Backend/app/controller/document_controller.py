from urllib.parse import quote

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from minio.error import S3Error

from app.dependencies import (
    get_document_library_service,
    get_document_upload_service,
    get_ingestion_service,
)
from app.schemas.document import (
    DocumentDetail,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentLibraryResponse,
    DocumentReindexResponse,
    DocumentUploadResponse,
)
from app.service.document_library_service import DocumentLibraryService
from app.service.document_parser import UnsupportedDocumentTypeError
from app.service.document_upload_service import DocumentUploadService
from app.service.ingestion_service import IngestionService

router = APIRouter(prefix="/v1/documents", tags=["documents"])


@router.get("", response_model=DocumentLibraryResponse)
async def list_documents(
    query: str | None = Query(default=None, max_length=200),
    status_filter: str | None = Query(default=None, alias="status", max_length=40),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: DocumentLibraryService = Depends(get_document_library_service),
) -> DocumentLibraryResponse:
    return await service.list_documents(
        query=query,
        status=status_filter,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/ingest",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_document(
    request: DocumentIngestRequest,
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentIngestResponse:
    return await service.ingest(request)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload, parse and ingest a document",
)
async def upload_document(
    file: UploadFile = File(..., description="PDF, DOCX, TXT, MD, CSV, JSON or HTML"),
    metadata_json: str | None = Form(
        default=None,
        description=(
            "Optional metadata override for debugging. Leave empty to let the backend "
            "extract metadata from the document with the configured LLM."
        ),
    ),
    service: DocumentUploadService = Depends(get_document_upload_service),
) -> DocumentUploadResponse:
    try:
        content = await file.read()
        return await service.upload_and_ingest(
            file_name=file.filename or "document",
            content_type=file.content_type,
            content=content,
            metadata_json=metadata_json,
        )
    except UnsupportedDocumentTypeError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        await file.close()


@router.get("/{document_key}", response_model=DocumentDetail)
async def get_document(
    document_key: str,
    chunk_limit: int = Query(default=50, ge=1, le=200),
    service: DocumentLibraryService = Depends(get_document_library_service),
) -> DocumentDetail:
    document = await service.get_document(document_key, chunk_limit=chunk_limit)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return document


@router.post("/{document_key}/reindex", response_model=DocumentReindexResponse)
async def reindex_document(
    document_key: str,
    service: DocumentLibraryService = Depends(get_document_library_service),
) -> DocumentReindexResponse:
    try:
        document = await service.reindex_document(document_key)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return document


@router.delete("/{document_key}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_key: str,
    service: DocumentLibraryService = Depends(get_document_library_service),
) -> Response:
    try:
        deleted = await service.delete_document(document_key)
    except S3Error as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Không thể xóa file khỏi bộ nhớ tài liệu.",
        ) from exc
    if deleted is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{document_key}/file")
async def download_document(
    document_key: str,
    service: DocumentLibraryService = Depends(get_document_library_service),
):
    result = await service.get_file(document_key)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File gốc không tồn tại cho tài liệu này.",
        )

    document, storage_key = result
    try:
        object_info = await service.storage.stat_object(storage_key)
    except S3Error as exc:
        if exc.code in {"NoSuchKey", "NoSuchObject", "NoSuchBucket", "NotFound"}:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="File gốc không tồn tại trong bộ nhớ tài liệu.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Không thể đọc file gốc.",
        ) from exc

    file_name = service._file_name(
        document.title,
        document.storage_key,
        document.metadata_json or {},
    )
    content_type = service._content_type(file_name, document.metadata_json or {})
    headers = {
        "Content-Disposition": (
            f'inline; filename="document"; filename*=UTF-8\'\'{quote(file_name)}'
        ),
        "Cache-Control": "private, no-store",
    }
    if getattr(object_info, "size", None) is not None:
        headers["Content-Length"] = str(object_info.size)
    return StreamingResponse(
        service.storage.stream_object(storage_key),
        media_type=content_type or "application/octet-stream",
        headers=headers,
    )
