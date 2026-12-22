"""BM25 keyword index and its use inside the Milvus repository."""

import json
import random
import threading
import time
from datetime import date
from typing import Any

import pytest

from app.repos.keyword_index import KeywordIndex, tokenize
from app.repos.milvus_vector_repository import MilvusVectorRepository
from app.repos.vector_repository import VectorRecord
from app.schemas.metadata import MetadataFilter


def row(chunk_id: str, content: str, **metadata: Any) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "document_id": chunk_id.split("-")[0],
        "document_version": "v1",
        "content": content,
        "metadata": {"status": "active", **metadata},
        "vector": [1.0, 0.0],
    }


ROWS = [
    row("a-1", "Phí thường niên thẻ tín dụng là 299.000 đồng", institution_id="nh1"),
    row("a-2", "Phí chuyển tiền quốc tế qua SWIFT", institution_id="nh1"),
    row("b-1", "Phí phí phí phí các loại phí khác", institution_id="nh2"),
    row("b-2", "Lãi suất tiết kiệm", institution_id="nh2", title="Biểu phí SWIFT"),
]


def test_tokenize_keeps_vietnamese_letters_and_numbers() -> None:
    assert tokenize("Lãi suất 4,7%/năm") == ["lãi", "suất", "4", "7", "năm"]


def test_rare_words_outweigh_repeated_common_words() -> None:
    hits = KeywordIndex(ROWS).search("phí swift", 10)
    assert [item["chunk_id"] for _, item in hits][:2] == ["b-2", "a-2"] or [
        item["chunk_id"] for _, item in hits
    ][0] == "a-2"
    assert hits[-1][1]["chunk_id"] in {"b-1", "a-1"}


def test_scores_stay_between_zero_and_one_and_descend() -> None:
    index = KeywordIndex(ROWS)
    for query in (
        "phí",
        "swift swift swift",
        "phí thường niên thẻ tín dụng",
        "phí không-có-từ-này",
    ):
        scores = [score for score, _ in index.search(query, 10)]
        assert scores == sorted(scores, reverse=True)
        assert all(0.0 < score <= 1.0 for score in scores)


def test_filter_is_applied_before_the_limit() -> None:
    hits = KeywordIndex(ROWS).search(
        "phí", 1, lambda item: item["metadata"]["institution_id"] == "nh1"
    )
    assert [item["metadata"]["institution_id"] for _, item in hits] == ["nh1"]


@pytest.mark.parametrize(("query", "limit"), [("", 5), ("!!!", 5), ("vàng", 5), ("phí", 0)])
def test_nothing_to_match_returns_nothing(query: str, limit: int) -> None:
    assert KeywordIndex(ROWS).search(query, limit) == []


def test_empty_corpus_is_supported() -> None:
    assert KeywordIndex([]).search("phí", 5) == []


class FakeIterator:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.batches = [rows[:2], rows[2:], []]
        self.closed = False

    def next(self) -> list[dict[str, Any]]:
        return self.batches.pop(0)

    def close(self) -> None:
        self.closed = True


class FakeMilvus:
    """Answers the few MilvusClient calls the repository makes."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.stored = len(rows)
        self.reads = 0
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.exists = True

    def has_collection(self, collection_name: str) -> bool:
        return self.exists

    def load_collection(self, collection_name: str) -> None:
        self.calls.append(("load", {}))

    def create_collection(self, **kwargs: Any) -> None:
        self.calls.append(("create", kwargs))

    def query_iterator(self, **kwargs: Any) -> FakeIterator:
        self.reads += 1
        self.calls.append(("query", kwargs))
        return FakeIterator(list(self.rows))

    def query(self, **kwargs: Any) -> list[dict[str, Any]]:
        if kwargs.get("output_fields") == ["count(*)"]:
            return [{"count(*)": len(self.rows)}]
        self.calls.append(("query", kwargs))
        field, _, values = str(kwargs.get("filter", "")).partition(" in ")
        if values.startswith("["):
            wanted = json.loads(values)
            return [item for item in self.rows if item[field] in wanted]
        return list(self.rows)

    def get_collection_stats(self, collection_name: str) -> dict[str, int]:
        return {"row_count": self.stored}

    def search(self, **kwargs: Any) -> list[list[dict[str, Any]]]:
        self.calls.append(("search", kwargs))
        return [[{"id": item["chunk_id"], "distance": 0.9, "entity": item} for item in self.rows]]

    def upsert(self, collection_name: str, data: list[dict[str, Any]]) -> None:
        self.rows = [*self.rows, *data]
        self.stored += len(data)

    def delete(self, collection_name: str, filter: str) -> None:
        self.calls.append(("delete", {"filter": filter}))
        self.rows = [item for item in self.rows if f'"{item["document_id"]}"' not in filter]

    def flush(self, collection_name: str) -> None:
        self.calls.append(("flush", {}))


def repository(
    ttl: float = 30.0, index_type: str = "HNSW"
) -> tuple[MilvusVectorRepository, FakeMilvus]:
    repo = MilvusVectorRepository(
        "http://fake", None, "chunks", 2, index_type, "IP", metadata_cache_ttl_seconds=ttl
    )
    client = FakeMilvus(list(ROWS))
    repo.client = client  # type: ignore[assignment]
    return repo, client


def wait_for_refresh() -> None:
    for thread in threading.enumerate():
        if thread is not threading.current_thread() and thread.daemon:
            thread.join(timeout=1)


@pytest.mark.asyncio
async def test_unchanged_collection_is_not_read_again_after_the_ttl() -> None:
    repo, client = repository(ttl=0.01)
    for _ in range(4):
        await repo.keyword_search("phí", [], 5)
        await repo.list_institutions()
        time.sleep(0.02)
        wait_for_refresh()
    assert client.reads == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["replaced", "deleted"])
async def test_changes_by_another_worker_are_noticed(change: str) -> None:
    repo, client = repository(ttl=0.05)
    assert await repo.keyword_search("tiết kiệm", [], 5)
    if change == "replaced":  # same number of chunks, new content
        client.rows = [*ROWS[:3], row("b-2", "Lãi suất vay mua nhà", institution_id="nh3")]
        client.stored += 1
    else:
        client.rows = ROWS[:3]
    time.sleep(0.06)
    await repo.keyword_search("tiết kiệm", [], 5)
    wait_for_refresh()
    assert await repo.keyword_search("tiết kiệm", [], 5) == []
    assert {item["id"] for item in await repo.list_institutions()} == (
        {"nh1", "nh2", "nh3"} if change == "replaced" else {"nh1", "nh2"}
    )


@pytest.mark.asyncio
async def test_corpus_is_read_once_for_many_questions() -> None:
    repo, client = repository()
    for _ in range(5):
        hits = await repo.keyword_search("phí swift", [], 10)
        assert {hit.chunk_id for hit in hits[:2]} == {"a-2", "b-2"}
    assert client.reads == 1


@pytest.mark.asyncio
async def test_keyword_search_respects_scope_and_dates() -> None:
    repo, _ = repository()
    scope = [MetadataFilter(field="institution_id", operator="eq", value="nh2")]
    hits = await repo.keyword_search("phí", scope, 10, as_of_date=date(2026, 6, 1))
    assert {hit.chunk_id for hit in hits} == {"b-1", "b-2"}


@pytest.mark.asyncio
async def test_new_and_deleted_documents_are_visible_at_once() -> None:
    repo, client = repository()
    assert await repo.keyword_search("vàng miếng", [], 5) == []
    await repo.upsert(
        [VectorRecord("c-1", "c", "Giá vàng miếng hôm nay", {"status": "active"}, [3.0, 4.0])]
    )
    assert [hit.chunk_id for hit in await repo.keyword_search("vàng miếng", [], 5)] == ["c-1"]
    assert client.rows[-1]["vector"] == [0.6, 0.8]
    await repo.delete_document("c", "v1")
    assert await repo.keyword_search("vàng miếng", [], 5) == []


@pytest.mark.asyncio
async def test_expired_index_answers_immediately_and_refreshes_behind() -> None:
    repo, client = repository(ttl=1e-9)
    await repo.keyword_search("phí", [], 5)
    client.rows.append(row("d-1", "Phí quản lý tài khoản vàng"))
    await repo.keyword_search("vàng", [], 5)  # served from the old snapshot
    wait_for_refresh()
    assert [hit.chunk_id for hit in await repo.keyword_search("vàng", [], 5)] == ["d-1"]


@pytest.mark.asyncio
async def test_vector_search_with_and_without_business_filters() -> None:
    repo, client = repository()
    plain = await repo.search([2.0, 0.0], [], 3)
    assert plain[0].score == pytest.approx(0.9)
    assert [call for name, call in client.calls if name == "search"][-1]["data"] == [[1.0, 0.0]]
    scoped = await repo.search(
        [2.0, 0.0], [MetadataFilter(field="institution_id", operator="eq", value="nh1")], 2
    )
    assert len(scoped) == 2
    assert scoped[0].score == pytest.approx(1.0)
    assert client.calls[-1][0] == "query"
    assert 'metadata["institution_id"] == "nh1"' in client.calls[-1][1]["filter"]


@pytest.mark.asyncio
@pytest.mark.parametrize("index_type", ["HNSW", "GPU_CAGRA", "GPU_IVF_FLAT", "FLAT"])
async def test_collection_is_created_with_the_configured_index(index_type: str) -> None:
    repo, client = repository(index_type=index_type)
    client.exists = False
    await repo.search([1.0, 0.0], [], 3)
    created = dict(client.calls)["create"]
    assert created["collection_name"] == "chunks"
    assert next(iter(created["index_params"])).index_type == index_type


def test_gpu_index_refuses_cosine() -> None:
    with pytest.raises(ValueError, match="COSINE"):
        MilvusVectorRepository("http://fake", None, "chunks", 2, "GPU_CAGRA", "COSINE")


@pytest.mark.asyncio
async def test_institutions_come_from_chunk_metadata() -> None:
    repo, _ = repository()
    assert {item["id"] for item in await repo.list_institutions()} == {"nh1", "nh2"}


def test_neighbouring_syllables_beat_the_same_syllables_apart() -> None:
    index = KeywordIndex(
        [
            {
                "chunk_id": "apart",
                "content": "Suất ăn miễn phí khi lãi quý này tăng mạnh",
                "metadata": {},
            },
            {
                "chunk_id": "together",
                "content": "Biểu lãi suất tiền gửi áp dụng quý này",
                "metadata": {},
            },
        ]
    )

    assert [row["chunk_id"] for _, row in index.search("lãi suất", 2)] == ["together", "apart"]


def test_ranking_matches_a_full_sort() -> None:
    generator = random.Random(3)
    words = ["phí", "thẻ", "lãi", "suất", "vay", "gửi", "swift", "atm"]
    rows = [
        row(
            f"d{number % 7}-{number:03d}", " ".join(generator.choices(words, k=6)), group=number % 3
        )
        for number in range(300)
    ]
    index = KeywordIndex(rows)
    everything = index.search("phí thẻ lãi suất", len(rows))
    assert everything == sorted(everything, key=lambda hit: (-hit[0], hit[1]["chunk_id"]))
    assert index.search("phí thẻ lãi suất", 20) == everything[:20]

    def accept(item: dict[str, Any]) -> bool:
        return item["metadata"]["group"] == 1

    assert (
        index.search("phí thẻ lãi suất", 20, accept)
        == [hit for hit in everything if accept(hit[1])][:20]
    )


NEIGHBOUR_ROWS = [
    row(f"{document}-{number}", f"đoạn {number} của {document}", chunk_index=number)
    for document in ("a", "b")
    for number in range(6)
]


@pytest.mark.asyncio
async def test_neighbours_of_the_best_hit_come_first_without_a_database_call() -> None:
    repo, client = repository()
    client.rows = NEIGHBOUR_ROWS
    await repo.keyword_search("đoạn", [], 5)
    before = len(client.calls)
    hits = await repo.expand_neighbors(["b-3", "a-1"], radius=1, limit=5)
    assert [hit.chunk_id for hit in hits] == ["b-2", "b-3", "b-4", "a-0", "a-1"]
    assert len(client.calls) == before


@pytest.mark.asyncio
async def test_neighbours_of_a_chunk_newer_than_the_snapshot_are_read_from_the_database() -> None:
    repo, client = repository()
    client.rows = NEIGHBOUR_ROWS[:6]
    await repo.keyword_search("đoạn", [], 5)
    client.rows = NEIGHBOUR_ROWS
    hits = await repo.expand_neighbors(["b-3"], radius=1, limit=5)
    assert [hit.chunk_id for hit in hits] == ["b-2", "b-3", "b-4"]


@pytest.mark.asyncio
async def test_no_seed_or_no_radius_expands_to_nothing() -> None:
    repo, _ = repository()
    assert await repo.expand_neighbors([], radius=1, limit=5) == []
    assert await repo.expand_neighbors(["a-1"], radius=0, limit=5) == []
