from __future__ import annotations

import asyncio
import json
import logging
import threading
from dataclasses import dataclass
from datetime import date, datetime
from time import monotonic
from typing import Any

from pymilvus import DataType, MilvusClient

from app.repos.keyword_index import KeywordIndex
from app.repos.vector_repository import VectorRecord, VectorSearchResult
from app.schemas.metadata import MetadataFilter

logger = logging.getLogger("app.vector_repository")

ARRAY_METADATA_FIELDS = {
    "domain",
    "customer_segment",
    "channel",
    "transaction_type",
    "service_scope",
    "currency",
    "region",
    "regulatory_scope",
}


# Reload the corpus after this many unchanged checks even when the counters agree.
_MAX_CHECKS = 20


@dataclass(frozen=True)
class _Corpus:
    """One consistent read of the collection, shared by every question."""

    index: KeywordIndex
    institutions: list[dict[str, str]]
    fingerprint: tuple[int, int] | None
    loaded_at: float
    chunks: dict[str, dict[str, Any]]
    documents: dict[str, list[dict[str, Any]]]


class MilvusVectorRepository:
    """Milvus vector repository with GPU_CAGRA/cuVS support.

    MilvusClient is synchronous, so calls are moved to worker threads to keep
    FastAPI's async event loop responsive.
    """

    def __init__(
        self,
        uri: str,
        token: str | None,
        collection: str,
        vector_size: int,
        index_type: str,
        metric_type: str,
        gpu_search_width: int = 8,
        gpu_itopk_size: int = 128,
        gpu_nprobe: int = 32,
        metadata_cache_ttl_seconds: float = 30.0,
    ) -> None:
        if index_type.startswith("GPU_") and metric_type == "COSINE":
            raise ValueError(
                "Milvus GPU indexes do not support COSINE; use normalized vectors with IP."
            )

        self.uri = uri
        self.token = token
        self.client: MilvusClient | None = None
        self.collection = collection
        self.vector_size = vector_size
        self.index_type = index_type
        self.metric_type = metric_type
        self.gpu_search_width = gpu_search_width
        self.gpu_itopk_size = gpu_itopk_size
        self.gpu_nprobe = gpu_nprobe
        self.metadata_cache_ttl_seconds = max(0.0, metadata_cache_ttl_seconds)
        self._ready = False
        self._ready_lock = threading.Lock()
        self._corpus: _Corpus | None = None
        self._corpus_checked_at = 0.0
        self._corpus_version = 0
        self._corpus_lock = threading.Lock()
        self._corpus_load_lock = threading.Lock()

    def _get_client(self) -> MilvusClient:
        if self.client is None:
            client_kwargs: dict[str, Any] = {"uri": self.uri}
            if self.token:
                client_kwargs["token"] = self.token
            self.client = MilvusClient(**client_kwargs)
        return self.client

    async def _ensure_ready(self) -> None:
        if self._ready:
            return
        await asyncio.to_thread(self._ensure_ready_sync)

    def _ensure_ready_sync(self) -> None:
        if self._ready:
            return
        with self._ready_lock:
            if self._ready:
                return
            client = self._get_client()
            if not client.has_collection(collection_name=self.collection):
                schema = self._build_schema()
                index_params = self._build_index_params()
                client.create_collection(
                    collection_name=self.collection,
                    schema=schema,
                    index_params=index_params,
                )
            else:
                client.load_collection(collection_name=self.collection)
            self._ready = True

    def _build_schema(self):
        schema = MilvusClient.create_schema(
            auto_id=False,
            enable_dynamic_field=False,
        )
        schema.add_field(
            field_name="chunk_id",
            datatype=DataType.VARCHAR,
            max_length=512,
            is_primary=True,
        )
        schema.add_field(
            field_name="document_id",
            datatype=DataType.VARCHAR,
            max_length=256,
        )
        schema.add_field(
            field_name="document_version",
            datatype=DataType.VARCHAR,
            max_length=128,
        )
        schema.add_field(
            field_name="content",
            datatype=DataType.VARCHAR,
            max_length=65535,
        )
        schema.add_field(field_name="metadata", datatype=DataType.JSON)
        schema.add_field(field_name="effective_from_ordinal", datatype=DataType.INT64)
        schema.add_field(field_name="effective_to_ordinal", datatype=DataType.INT64)
        schema.add_field(
            field_name="vector",
            datatype=DataType.FLOAT_VECTOR,
            dim=self.vector_size,
        )
        return schema

    def _build_index_params(self):
        index_params = MilvusClient.prepare_index_params()
        params: dict[str, Any] = {}
        if self.index_type == "GPU_CAGRA":
            params = {
                "intermediate_graph_degree": 64,
                "graph_degree": 32,
                "build_algo": "IVF_PQ",
                "cache_dataset_on_device": "true",
                "adapt_for_cpu": "false",
            }
        elif self.index_type == "GPU_IVF_FLAT":
            params = {"nlist": 1024}
        elif self.index_type == "HNSW":
            params = {"M": 16, "efConstruction": 200}

        index_params.add_index(
            field_name="vector",
            index_type=self.index_type,
            index_name="vector_index",
            metric_type=self.metric_type,
            params=params,
        )
        return index_params

    @staticmethod
    def _json_safe(value: dict[str, Any]) -> dict[str, Any]:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))

    @staticmethod
    def _ordinal(value: Any) -> int:
        if value is None:
            return 0
        if isinstance(value, datetime):
            return value.date().toordinal()
        if isinstance(value, date):
            return value.toordinal()
        try:
            return date.fromisoformat(str(value)[:10]).toordinal()
        except ValueError:
            return 0

    @staticmethod
    def _literal(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False)

    def _query_all_sync(
        self,
        client: MilvusClient,
        *,
        output_fields: list[str],
        filter_expression: str = "",
        batch_size: int = 2048,
    ) -> list[dict[str, Any]]:
        """Read a collection through Milvus' paged iterator.

        The old ``query(limit=16384)`` silently truncated catalogs and lexical
        retrieval once the corpus crossed that boundary. Keep a compatibility
        fallback for older Milvus servers, but prefer query_iterator so callers
        see the complete corpus.
        """

        iterator_factory = getattr(client, "query_iterator", None)
        if not callable(iterator_factory):
            return client.query(
                collection_name=self.collection,
                filter=filter_expression,
                output_fields=output_fields,
                limit=16384,
            )
        iterator = iterator_factory(
            collection_name=self.collection,
            batch_size=batch_size,
            limit=-1,
            filter=filter_expression,
            output_fields=output_fields,
        )
        rows: list[dict[str, Any]] = []
        try:
            while True:
                next_batch = getattr(iterator, "next", None)
                batch = next_batch() if callable(next_batch) else next(iterator, [])
                if not batch:
                    break
                rows.extend(batch)
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()
        return rows

    def _filter_condition(self, item: MetadataFilter) -> str:
        if item.field == "effective_from":
            field = "effective_from_ordinal"
            value = self._ordinal(item.value)
        elif item.field == "effective_to":
            field = "effective_to_ordinal"
            value = self._ordinal(item.value)
        else:
            field = f'metadata["{item.field}"]'
            value = item.value

        if item.field in ARRAY_METADATA_FIELDS:
            if item.operator in {"eq", "contains"}:
                return f"json_contains({field}, {self._literal(value)})"
            if item.operator == "in":
                values = value if isinstance(value, list) else [value]
                return f"json_contains_any({field}, {self._literal(values)})"

        if item.operator == "eq":
            return f"{field} == {self._literal(value)}"
        if item.operator == "in":
            values = value if isinstance(value, list) else [value]
            return f"{field} in {self._literal(values)}"
        if item.operator == "gte":
            return f"{field} >= {self._literal(value)}"
        if item.operator == "lte":
            return f"{field} <= {self._literal(value)}"
        if item.operator == "contains":
            return f"{field} == {self._literal(value)}"
        raise ValueError(f"Unsupported metadata filter operator: {item.operator}")

    def _build_filter(self, filters: list[MetadataFilter], as_of_date: date | None) -> str:
        conditions = [self._filter_condition(item) for item in filters]
        if as_of_date is not None:
            ordinal = as_of_date.toordinal()
            conditions.extend(
                [
                    f"effective_from_ordinal <= {ordinal}",
                    f"(effective_to_ordinal == 0 or effective_to_ordinal >= {ordinal})",
                ]
            )
        return " and ".join(f"({condition})" for condition in conditions)

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        norm = sum(value * value for value in vector) ** 0.5
        return [value / norm for value in vector] if norm else vector

    def _search_params(self, limit: int) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if self.index_type == "GPU_CAGRA":
            itopk_size = 1
            while itopk_size < max(self.gpu_itopk_size, limit):
                itopk_size *= 2
            params = {
                "itopk_size": itopk_size,
                "search_width": self.gpu_search_width,
                "min_iterations": 0,
                "max_iterations": 0,
                "team_size": 0,
            }
        elif self.index_type == "GPU_IVF_FLAT":
            params = {"nprobe": min(self.gpu_nprobe, max(1, limit))}
        return {"metric_type": self.metric_type, "params": params}

    def _upsert_sync(self, records: list[VectorRecord]) -> None:
        rows = []
        for record in records:
            metadata = self._json_safe(record.metadata)
            rows.append(
                {
                    "chunk_id": record.chunk_id,
                    "document_id": record.document_id,
                    "document_version": str(metadata.get("document_version", "")),
                    "content": record.content,
                    "metadata": metadata,
                    "effective_from_ordinal": self._ordinal(metadata.get("effective_from")),
                    "effective_to_ordinal": self._ordinal(metadata.get("effective_to")),
                    "vector": self._normalize(record.vector),
                }
            )
        if rows:
            client = self._get_client()
            client.upsert(collection_name=self.collection, data=rows)
            client.flush(collection_name=self.collection)
            self._invalidate_corpus()

    async def upsert(self, records: list[VectorRecord]) -> None:
        await self._ensure_ready()
        await asyncio.to_thread(self._upsert_sync, records)

    def _delete_document_sync(self, document_id: str, document_version: str) -> None:
        expression = (
            f"document_id == {self._literal(document_id)} and "
            f"document_version == {self._literal(document_version)}"
        )
        client = self._get_client()
        client.delete(collection_name=self.collection, filter=expression)
        client.flush(collection_name=self.collection)
        self._invalidate_corpus()

    async def delete_document(self, document_id: str, document_version: str) -> None:
        await self._ensure_ready()
        await asyncio.to_thread(self._delete_document_sync, document_id, document_version)

    def _search_sync(
        self,
        vector: list[float],
        filters: list[MetadataFilter],
        limit: int,
        as_of_date: date | None,
    ) -> list[VectorSearchResult]:
        client = self._get_client()

        # Milvus GPU_IVF_FLAT in the deployed Milvus version does not apply
        # JSON-path predicates reliably during ANN search: the call succeeds,
        # but hits can still come from unrelated metadata scopes. For a
        # business-filtered query, use Milvus' scalar query to get the exact
        # eligible rows and calculate IP against their already-normalized
        # vectors locally. The corpus is only ~5k chunks, so this keeps the
        # filter correct while remaining cheap; unfiltered searches retain the
        # fast GPU ANN path.
        meaningful_filters = [
            item
            for item in filters
            if item.field != "status" or item.operator != "eq" or item.value != "active"
        ]
        if meaningful_filters or as_of_date is not None:
            return self._exact_filtered_search_sync(
                client=client,
                vector=vector,
                filters=filters,
                limit=limit,
                as_of_date=as_of_date,
            )

        hits = client.search(
            collection_name=self.collection,
            data=[self._normalize(vector)],
            anns_field="vector",
            filter=self._build_filter(filters, as_of_date),
            limit=limit,
            output_fields=["chunk_id"],
            search_params=self._search_params(limit),
        )
        found = [
            (
                str(hit.get("id") or hit.get("entity", {}).get("chunk_id")),
                float(hit.get("distance", hit.get("score", 0.0))),
            )
            for hit in (hits[0] if hits else [])
        ]
        rows = self._rows_by_id(client, [chunk_id for chunk_id, _ in found])
        return [
            VectorSearchResult(
                chunk_id=chunk_id,
                document_id=str(rows[chunk_id].get("document_id", "")),
                content=str(rows[chunk_id].get("content", "")),
                metadata=rows[chunk_id].get("metadata") or {},
                score=score,
            )
            for chunk_id, score in found
            if chunk_id in rows
        ]

    def _rows_by_id(self, client: MilvusClient, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Chunks by id, from the keyword snapshot where it has them.

        Reading 300 texts out of the search answer took longer than the search
        itself. Chunks written since the last refresh are read from Milvus.
        """

        chunks = self._current_corpus().chunks
        rows = {chunk_id: chunks[chunk_id] for chunk_id in chunk_ids if chunk_id in chunks}
        missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in rows]
        if missing:
            for row in client.query(
                collection_name=self.collection,
                filter=f"chunk_id in {json.dumps(missing, ensure_ascii=False)}",
                output_fields=["chunk_id", "document_id", "metadata", "content"],
                limit=len(missing),
            ):
                rows[str(row.get("chunk_id", ""))] = row
        return rows

    def _exact_filtered_search_sync(
        self,
        *,
        client: MilvusClient,
        vector: list[float],
        filters: list[MetadataFilter],
        limit: int,
        as_of_date: date | None,
    ) -> list[VectorSearchResult]:
        rows = self._query_all_sync(
            client,
            filter_expression=self._build_filter(filters, as_of_date),
            output_fields=[
                "chunk_id",
                "document_id",
                "document_version",
                "content",
                "metadata",
                "vector",
            ],
        )
        query_vector = self._normalize(vector)
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            row_vector = row.get("vector") or []
            if len(row_vector) != len(query_vector):
                continue
            score = sum(left * right for left, right in zip(query_vector, row_vector))
            scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)

        results: list[VectorSearchResult] = []
        for score, row in scored[:limit]:
            results.append(
                VectorSearchResult(
                    chunk_id=str(row.get("chunk_id", "")),
                    document_id=str(row.get("document_id", "")),
                    content=str(row.get("content", "")),
                    metadata=row.get("metadata") or {},
                    score=float(score),
                )
            )
        return results

    async def search(
        self,
        vector: list[float],
        filters: list[MetadataFilter],
        limit: int,
        as_of_date: date | None = None,
    ) -> list[VectorSearchResult]:
        await self._ensure_ready()
        return await asyncio.to_thread(
            self._search_sync,
            vector,
            filters,
            limit,
            as_of_date,
        )

    def _invalidate_corpus(self) -> None:
        with self._corpus_lock:
            self._corpus = None
            self._corpus_version += 1

    def _corpus_fingerprint(self) -> tuple[int, int] | None:
        """Two cheap counters that move whenever another process writes.

        The entity count drops on a delete; the stored row count grows on an
        upsert, even one that replaces chunks one for one.
        """

        client = self._get_client()
        try:
            counted = client.query(
                collection_name=self.collection, filter="", output_fields=["count(*)"]
            )
            stats = client.get_collection_stats(collection_name=self.collection)
            return int(counted[0]["count(*)"]), int(stats["row_count"])
        except Exception:
            logger.debug("corpus_fingerprint_unavailable", exc_info=True)
            return None

    def _load_corpus(self) -> _Corpus:
        """Read and index the collection once; concurrent callers share one load."""

        with self._corpus_load_lock:
            with self._corpus_lock:
                corpus = self._corpus
                fresh = self._corpus_is_fresh()
                version = self._corpus_version
            if corpus is not None and fresh:
                return corpus
            fingerprint = self._corpus_fingerprint()
            if (
                corpus is not None
                and fingerprint is not None
                and corpus.fingerprint == fingerprint
                and monotonic() - corpus.loaded_at < self.metadata_cache_ttl_seconds * _MAX_CHECKS
            ):
                with self._corpus_lock:
                    if version == self._corpus_version:
                        self._corpus_checked_at = monotonic()
                return corpus
            logger.debug("corpus_load collection=%s", self.collection)
            rows = self._query_all_sync(
                self._get_client(),
                filter_expression="",
                output_fields=[
                    "chunk_id",
                    "document_id",
                    "document_version",
                    "content",
                    "metadata",
                ],
            )
            documents: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                documents.setdefault(str(row.get("document_id", "")), []).append(row)
            corpus = _Corpus(
                index=KeywordIndex(rows),
                institutions=self._institutions_in(rows),
                fingerprint=fingerprint,
                loaded_at=monotonic(),
                chunks={str(row.get("chunk_id", "")): row for row in rows},
                documents=documents,
            )
            with self._corpus_lock:
                # An ingestion that finished during the load makes this
                # snapshot stale, so keep it for this caller only.
                if version == self._corpus_version:
                    self._corpus = corpus
                    self._corpus_checked_at = monotonic()
            return corpus

    def _corpus_is_fresh(self) -> bool:
        return self._corpus is not None and (
            self.metadata_cache_ttl_seconds == 0.0
            or monotonic() - self._corpus_checked_at < self.metadata_cache_ttl_seconds
        )

    def _refresh_corpus(self) -> None:
        try:
            self._load_corpus()
        except Exception:
            logger.exception("corpus_refresh_failed collection=%s", self.collection)

    def _current_corpus(self) -> _Corpus:
        with self._corpus_lock:
            corpus = self._corpus
            fresh = self._corpus_is_fresh()
        if corpus is None:
            return self._load_corpus()
        if not fresh and not self._corpus_load_lock.locked():
            # Rows written by another worker show up after the refresh. The
            # current question is answered from the last snapshot instead of
            # waiting for the whole corpus to be read again.
            threading.Thread(target=self._refresh_corpus, daemon=True).start()
        return corpus

    def _keyword_search_sync(
        self,
        query: str,
        filters: list[MetadataFilter],
        limit: int,
        as_of_date: date | None,
    ) -> list[VectorSearchResult]:
        index = self._current_corpus().index
        accept = None
        if filters or as_of_date is not None:

            def accept(row: dict[str, Any]) -> bool:
                return self._row_matches_filters(row, filters, as_of_date)

        return [
            VectorSearchResult(
                chunk_id=str(row.get("chunk_id", "")),
                document_id=str(row.get("document_id", "")),
                content=str(row.get("content", "")),
                metadata=row.get("metadata") or {},
                score=float(score),
            )
            for score, row in index.search(query, limit, accept)
        ]

    def _row_matches_filters(
        self,
        row: dict[str, Any],
        filters: list[MetadataFilter],
        as_of_date: date | None,
    ) -> bool:
        metadata = row.get("metadata") or {}
        if as_of_date is not None:
            ordinal = as_of_date.toordinal()
            effective_from = self._ordinal(metadata.get("effective_from"))
            effective_to = self._ordinal(metadata.get("effective_to"))
            if effective_from > ordinal or (effective_to and effective_to < ordinal):
                return False

        for item in filters:
            actual = metadata.get(item.field)
            expected = item.value if isinstance(item.value, list) else [item.value]
            actual_values = actual if isinstance(actual, list) else [actual]
            actual_norm = {str(value).casefold() for value in actual_values}
            expected_norm = {str(value).casefold() for value in expected}
            if item.operator in {"eq", "in", "contains"}:
                if not actual_norm & expected_norm:
                    return False
            if item.operator in {"gte", "lte"}:
                try:
                    actual_number = float(actual)
                    expected_number = float(item.value)
                except (TypeError, ValueError):
                    return False
                if item.operator == "gte" and actual_number < expected_number:
                    return False
                if item.operator == "lte" and actual_number > expected_number:
                    return False
        return True

    async def keyword_search(
        self,
        query: str,
        filters: list[MetadataFilter],
        limit: int,
        as_of_date: date | None = None,
    ) -> list[VectorSearchResult]:
        await self._ensure_ready()
        return await asyncio.to_thread(
            self._keyword_search_sync,
            query,
            filters,
            limit,
            as_of_date,
        )

    def _expand_neighbors_sync(
        self,
        seed_chunk_ids: list[str],
        radius: int,
        limit: int,
    ) -> list[VectorSearchResult]:
        if not seed_chunk_ids or radius <= 0 or limit <= 0:
            return []
        client = self._get_client()
        corpus = self._current_corpus()
        found = self._rows_by_id(client, seed_chunk_ids)
        # Neighbours of the best hit must come first, because the list is cut
        # at the limit.
        seed_rows = [found[chunk_id] for chunk_id in seed_chunk_ids if chunk_id in found]
        in_memory = all(chunk_id in corpus.chunks for chunk_id in seed_chunk_ids)
        seed_positions: dict[tuple[str, int], int] = {}
        document_ids: set[str] = set()
        for rank, row in enumerate(seed_rows):
            metadata = row.get("metadata") or {}
            try:
                chunk_index = int(metadata.get("chunk_index"))
            except (TypeError, ValueError):
                continue
            document_id = str(row.get("document_id", ""))
            if not document_id:
                continue
            seed_positions[(document_id, chunk_index)] = rank
            document_ids.add(document_id)

        if not document_ids:
            return []
        if in_memory:
            rows = [row for document_id in document_ids for row in corpus.documents[document_id]]
        else:
            # A seed newer than the snapshot: its neighbours may be new too.
            document_literal = json.dumps(sorted(document_ids), ensure_ascii=False)
            rows = client.query(
                collection_name=self.collection,
                filter=f"document_id in {document_literal}",
                output_fields=["chunk_id", "document_id", "metadata", "content"],
                limit=min(16384, max(limit * 4, 1000)),
            )
        ranked: list[tuple[int, int, str, dict[str, Any]]] = []
        for row in rows:
            metadata = row.get("metadata") or {}
            try:
                chunk_index = int(metadata.get("chunk_index"))
            except (TypeError, ValueError):
                continue
            document_id = str(row.get("document_id", ""))
            matching_ranks = [
                rank
                for (seed_document, seed_index), rank in seed_positions.items()
                if seed_document == document_id and abs(chunk_index - seed_index) <= radius
            ]
            if not matching_ranks:
                continue
            ranked.append(
                (
                    min(matching_ranks),
                    chunk_index,
                    str(row.get("chunk_id", "")),
                    row,
                )
            )
        ranked.sort(key=lambda item: (item[0], item[1], item[2]))
        return [
            VectorSearchResult(
                chunk_id=chunk_id,
                document_id=str(row.get("document_id", "")),
                content=str(row.get("content", "")),
                metadata=row.get("metadata") or {},
                score=0.0,
            )
            for _, _, chunk_id, row in ranked[:limit]
        ]

    async def expand_neighbors(
        self,
        seed_chunk_ids: list[str],
        radius: int,
        limit: int,
    ) -> list[VectorSearchResult]:
        await self._ensure_ready()
        return await asyncio.to_thread(
            self._expand_neighbors_sync,
            seed_chunk_ids,
            radius,
            limit,
        )

    @staticmethod
    def _institutions_in(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
        values: dict[str, dict[str, str]] = {}
        for row in rows:
            metadata = row.get("metadata") or {}
            institution_id = str(metadata.get("institution_id") or "").strip()
            if not institution_id or institution_id == "unknown":
                continue
            entry = values.setdefault(
                institution_id,
                {
                    "name": str(metadata.get("institution_name") or institution_id),
                    "institution_type": "unknown",
                },
            )
            kind = str(metadata.get("institution_type") or "unknown").strip()
            if kind != "unknown":
                entry["institution_type"] = kind
        return [
            {"id": institution_id, **values[institution_id]}
            for institution_id in sorted(values)
        ]

    async def list_institutions(self) -> list[dict[str, str]]:
        await self._ensure_ready()
        corpus = await asyncio.to_thread(self._current_corpus)
        return [dict(item) for item in corpus.institutions]
