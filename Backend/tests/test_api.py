"""API tests: real routers, services and repositories on an in-memory SQL database.

Only the model servers and object storage are replaced, so these tests cover the
path a browser request takes without needing a GPU or any running service.
"""

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from minio.error import S3Error
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.database.session import get_db_session
from app.dependencies import AppContainer, get_container, get_file_storage
from app.main import app
from app.orm import models  # noqa: F401 - registers the tables
from app.orm.base import Base
from app.repos.vector_repository import InMemoryVectorRepository
from app.service.local_providers import (
    HashEmbeddingProvider,
    HeuristicLLMProvider,
    LexicalReranker,
)

FEE_TEXT = (
    "Biểu phí thẻ tín dụng áp dụng từ 01/01/2026.\n\n"
    "Phí thường niên thẻ hạng chuẩn là 299.000 đồng mỗi năm.\n\n"
    "Phí rút tiền mặt tại ATM là 4% số tiền giao dịch, tối thiểu 50.000 đồng."
)


class MemoryStorage:
    bucket = "test-bucket"

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.fail_with: str | None = None

    def _check(self, name: str) -> None:
        code = self.fail_with or (None if name in self.objects else "NoSuchKey")
        if code:
            raise S3Error(
                SimpleNamespace(status=500), code, "boom", name, "r", "h", self.bucket, name
            )

    async def put_object(self, name: str, content: bytes, content_type: str) -> None:
        self.objects[name] = content

    async def delete_object(self, name: str) -> None:
        if self.fail_with:
            self._check(name)
        self.objects.pop(name, None)

    async def stat_object(self, name: str) -> SimpleNamespace:
        self._check(name)
        return SimpleNamespace(size=len(self.objects[name]))

    async def stream_object(self, name: str) -> AsyncIterator[bytes]:
        yield self.objects[name]


@pytest_asyncio.fixture
async def api() -> AsyncIterator[SimpleNamespace]:
    engine = create_async_engine(
        "sqlite+aiosqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    container = AppContainer(
        settings=Settings(_env_file=None, vector_backend="memory"),
        llm=HeuristicLLMProvider(),
        embedding=HashEmbeddingProvider(),
        reranker=LexicalReranker(),
        vector_repository=InMemoryVectorRepository(),
    )
    storage = MemoryStorage()

    async def session() -> AsyncIterator[AsyncSession]:
        async with factory() as value:
            yield value

    app.dependency_overrides = {
        get_db_session: session,
        get_container: lambda: container,
        get_file_storage: lambda: storage,
    }
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield SimpleNamespace(client=client, storage=storage, container=container)
    app.dependency_overrides = {}
    await engine.dispose()


def upload_metadata(**extra: object) -> str:
    return json.dumps(
        {
            "document_id": "FEE-01",
            "document_version": "v1",
            "title": "Biểu phí thẻ tín dụng",
            "document_type": "fee_schedule",
            "domain": ["card"],
            "product_family": "card",
            "service_scope": ["fee"],
            "status": "active",
            "effective_from": "2026-01-01",
            "source_uri": "x",
            "source_system": "x",
            **extra,
        },
        ensure_ascii=False,
    )


async def upload(api: SimpleNamespace, **extra: object) -> dict:
    response = await api.client.post(
        "/v1/documents/upload",
        files={"file": ("bieu-phi.txt", FEE_TEXT.encode(), "text/plain")},
        data={"metadata_json": upload_metadata(**extra)},
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.mark.asyncio
async def test_health_reports_the_configured_providers(api: SimpleNamespace) -> None:
    response = await api.client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_uploaded_document_can_be_listed_opened_and_downloaded(api: SimpleNamespace) -> None:
    created = await upload(api)
    assert created["indexed_chunks"] >= 1
    assert created["metadata_source"] == "provided"
    key = created["document_key"]

    listed = (await api.client.get("/v1/documents")).json()
    assert listed["total"] == 1
    assert listed["total_chunks"] == created["indexed_chunks"]
    assert listed["documents"][0]["title"] == "Biểu phí thẻ tín dụng"
    assert (await api.client.get("/v1/documents", params={"query": "tín dụng"})).json()[
        "total"
    ] == 1
    assert (await api.client.get("/v1/documents", params={"query": "vay mua nhà"})).json()[
        "total"
    ] == 0
    assert (await api.client.get("/v1/documents", params={"status": "archived"})).json()[
        "total"
    ] == 0

    detail = (await api.client.get(f"/v1/documents/{key}")).json()
    assert detail["has_file"] is True
    assert "299.000" in " ".join(chunk["content"] for chunk in detail["chunks"])

    file = await api.client.get(f"/v1/documents/{key}/file")
    assert file.status_code == 200
    assert file.content == FEE_TEXT.encode()
    assert file.headers["cache-control"] == "private, no-store"


@pytest.mark.asyncio
async def test_metadata_is_extracted_when_the_caller_sends_none(api: SimpleNamespace) -> None:
    response = await api.client.post(
        "/v1/documents/upload",
        files={
            "file": ("lai-suat.txt", "Lãi suất tiết kiệm 12 tháng là 4,7%.".encode(), "text/plain")
        },
    )
    assert response.status_code == 201, response.text
    assert response.json()["metadata_source"] == "auto"
    assert response.json()["document_id"].startswith("UPLOAD-")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "content", "data", "status"),
    [
        ("anh.exe", b"MZ", {}, 415),
        ("rong.txt", b"", {}, 422),
        ("a.txt", b"noi dung", {"metadata_json": "khong phai json"}, 422),
    ],
)
async def test_bad_uploads_are_rejected_and_leave_nothing_behind(
    api: SimpleNamespace, name: str, content: bytes, data: dict, status: int
) -> None:
    response = await api.client.post(
        "/v1/documents/upload",
        files={"file": (name, content, "application/octet-stream")},
        data=data,
    )
    assert response.status_code == status, response.text
    assert api.storage.objects == {}
    assert (await api.client.get("/v1/documents")).json()["total"] == 0


@pytest.mark.asyncio
async def test_file_is_removed_when_indexing_fails(
    api: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(_: str) -> list[float]:
        raise ValueError("embedding server is down")

    monkeypatch.setattr(api.container.embedding, "embed", broken)
    response = await api.client.post(
        "/v1/documents/upload",
        files={"file": ("bieu-phi.txt", FEE_TEXT.encode(), "text/plain")},
        data={"metadata_json": upload_metadata()},
    )
    assert response.status_code == 422
    assert api.storage.objects == {}


@pytest.mark.asyncio
async def test_reindex_and_delete_a_document(api: SimpleNamespace) -> None:
    key = (await upload(api))["document_key"]
    reindexed = await api.client.post(f"/v1/documents/{key}/reindex")
    assert reindexed.status_code == 200
    assert reindexed.json()["ingestion_status"] == "indexed"

    assert (await api.client.delete(f"/v1/documents/{key}")).status_code == 204
    assert api.storage.objects == {}
    assert api.container.vector_repository.size == 0
    for method, path in (
        ("GET", f"/v1/documents/{key}"),
        ("GET", f"/v1/documents/{key}/file"),
        ("POST", f"/v1/documents/{key}/reindex"),
        ("DELETE", f"/v1/documents/{key}"),
    ):
        assert (await api.client.request(method, path)).status_code == 404, path


@pytest.mark.asyncio
async def test_storage_failures_become_clear_http_errors(api: SimpleNamespace) -> None:
    key = (await upload(api))["document_key"]
    api.storage.fail_with = "InternalError"
    assert (await api.client.get(f"/v1/documents/{key}/file")).status_code == 502
    assert (await api.client.delete(f"/v1/documents/{key}")).status_code == 502
    api.storage.fail_with = "NoSuchKey"
    assert (await api.client.get(f"/v1/documents/{key}/file")).status_code == 404


@pytest.mark.asyncio
async def test_question_is_answered_from_the_document_and_kept_in_history(
    api: SimpleNamespace,
) -> None:
    await upload(api)
    asked = await api.client.post(
        "/v1/rag/query",
        json={
            "question": "Phí thường niên thẻ tín dụng hạng chuẩn tính thế nào?",
            "session_id": "s1",
        },
    )
    assert asked.status_code == 200, asked.text
    body = asked.json()
    assert body["session_id"] == "s1"
    assert body["answer"]

    sessions = (await api.client.get("/v1/chat/sessions")).json()
    assert sessions["total"] == 1
    detail = (await api.client.get("/v1/chat/sessions/s1")).json()
    assert [message["role"] for message in detail["messages"]] == ["user", "assistant"]

    renamed = await api.client.patch("/v1/chat/sessions/s1", json={"title": "Hỏi phí thẻ"})
    assert renamed.json()["title"] == "Hỏi phí thẻ"
    assert (await api.client.delete("/v1/chat/sessions/s1")).status_code == 204
    assert (await api.client.get("/v1/chat/sessions/s1")).status_code == 404
    assert (await api.client.delete("/v1/chat/sessions/s1")).status_code == 404
    assert (await api.client.patch("/v1/chat/sessions/s1", json={"title": "x"})).status_code == 404


@pytest.mark.asyncio
async def test_stream_sends_json_lines_and_ends_with_the_final_answer(api: SimpleNamespace) -> None:
    await upload(api)
    response = await api.client.post(
        "/v1/rag/query/stream", json={"question": "Phí rút tiền mặt tại ATM tính thế nào?"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines() if line]
    assert len(events) >= 2
    assert "4%" in json.dumps(events[-1], ensure_ascii=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [{}, {"question": "   "}, {"question": "a", "top_k": 0}])
async def test_invalid_questions_are_rejected(api: SimpleNamespace, payload: dict) -> None:
    assert (await api.client.post("/v1/rag/query", json=payload)).status_code == 422
