"""Create a clean demo collection from the canonical v6 chunks.

The existing ``banking_chunks_full_rag`` collection has the right logical
content but contains historical physical versions from earlier upserts.  This
script creates a fresh app-compatible collection once, using the verified
1,024-dimensional runtime vectors from that collection and the complete v6
metadata from the copied artifact.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from import_v6_all_metadata import (
    normalize_vector,
    ordinal,
    source_metadata,
    validate_source_artifact,
    verify_embedding_compatibility,
)
from pymilvus import MilvusClient

from app.repos.milvus_vector_repository import MilvusVectorRepository


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    default_artifact = Path(__file__).resolve().parents[1] / "data" / "banking_full_v6"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=default_artifact)
    parser.add_argument("--source-collection", default="banking_chunks_full_rag")
    parser.add_argument("--target-collection", default="banking_chunks_full_rag_v6_all")
    parser.add_argument("--milvus-uri", default=os.environ.get("MILVUS_URI", ""))
    parser.add_argument(
        "--embedding-url",
        default=(os.environ.get("EMBEDDING_BASE_URL", "").rstrip("/") + "/embeddings"),
    )
    parser.add_argument(
        "--embedding-model",
        default=os.environ.get("EMBEDDING_MODEL", "qwen3-embedding-0.6b"),
    )
    parser.add_argument(
        "--embedding-dimension",
        type=int,
        default=int(os.environ.get("EMBEDDING_DIMENSION", "1024")),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sample-size", type=int, default=8)
    parser.add_argument("--skip-endpoint-check", action="store_true")
    parser.add_argument("--write", action="store_true")
    return parser.parse_args()


def query_rows(client: MilvusClient, collection: str) -> list[dict[str, Any]]:
    """Read all logical source rows needed for migration."""

    return client.query(
        collection_name=collection,
        filter="",
        output_fields=[
            "chunk_id",
            "document_id",
            "document_version",
            "content",
            "metadata",
            "vector",
        ],
        limit=16384,
    )


def main() -> int:
    """Create, populate, and verify the clean collection."""

    args = parse_args()
    if not args.write:
        raise SystemExit("Pass --write to create and populate the target collection")
    if not args.milvus_uri:
        raise ValueError("Milvus URI is required")

    chunks, source_vector_count = validate_source_artifact(args.artifact, args.embedding_dimension)
    source_by_id = {str(chunk["chunk_id"]): chunk for chunk in chunks}
    client = MilvusClient(uri=args.milvus_uri)
    try:
        if not client.has_collection(collection_name=args.source_collection):
            raise ValueError(f"Missing source collection: {args.source_collection}")
        source_rows = query_rows(client, args.source_collection)
        source_rows_by_id = {str(row["chunk_id"]): row for row in source_rows}
        if set(source_rows_by_id) != set(source_by_id):
            raise ValueError(
                "Source collection coverage differs from artifact: "
                f"missing={len(set(source_by_id) - set(source_rows_by_id))}, "
                f"extra={len(set(source_rows_by_id) - set(source_by_id))}"
            )

        if client.has_collection(collection_name=args.target_collection):
            existing = query_rows(client, args.target_collection)
            if existing:
                raise ValueError(f"Target collection is not empty: {args.target_collection}")
        else:
            repository = MilvusVectorRepository(
                uri=args.milvus_uri,
                token=None,
                collection=args.target_collection,
                vector_size=args.embedding_dimension,
                index_type="GPU_CAGRA",
                metric_type="IP",
            )
            repository._ensure_ready_sync()
            if repository.client is not None:
                repository.client.close()

        description = client.describe_collection(collection_name=args.target_collection)
        vector_field = next(
            field for field in description["fields"] if field.get("name") == "vector"
        )
        target_dimension = int(vector_field.get("params", {}).get("dim", 0))
        if target_dimension != args.embedding_dimension:
            raise ValueError(
                f"Target dimension {target_dimension} != runtime {args.embedding_dimension}"
            )

        rows: list[dict[str, Any]] = []
        for chunk in chunks:
            chunk_id = str(chunk["chunk_id"])
            source_row = source_rows_by_id[chunk_id]
            text = str(chunk.get("text") or "")
            if source_row.get("content") != text:
                raise ValueError(f"Source text differs from artifact: {chunk_id}")
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": str(chunk["doc_id"]),
                    "document_version": str(chunk["doc_version_id"]),
                    "content": text,
                    "metadata": source_metadata(
                        chunk, args.embedding_model, args.embedding_dimension
                    ),
                    "effective_from_ordinal": ordinal(chunk.get("effective_from")),
                    "effective_to_ordinal": ordinal(chunk.get("effective_to")),
                    "vector": normalize_vector(source_row.get("vector"), args.embedding_dimension),
                }
            )

        compatibility = None
        if not args.skip_endpoint_check:
            compatibility = verify_embedding_compatibility(
                rows, args.embedding_url, args.embedding_model, args.sample_size
            )

        for start in range(0, len(rows), args.batch_size):
            client.insert(
                collection_name=args.target_collection,
                data=rows[start : start + args.batch_size],
            )
            print(
                f"inserted={min(start + args.batch_size, len(rows))}/{len(rows)}",
                flush=True,
            )
        client.flush(collection_name=args.target_collection)
        client.load_collection(collection_name=args.target_collection)

        required_metadata = {
            "file_hash",
            "quality_flags",
            "review_status",
            "embedding_ready",
            "source_spans",
            "embedding_text_hash",
            "embedding_model",
            "embedding_dimension",
            "document_type",
            "domain",
            "customer_segment",
            "channel",
            "effective_from",
            "effective_to",
        }
        after: list[dict[str, Any]] = []
        after_by_id: dict[str, dict[str, Any]] = {}
        missing_metadata = len(rows)
        for attempt in range(30):
            after = query_rows(client, args.target_collection)
            after_by_id = {str(row["chunk_id"]): row for row in after}
            missing_metadata = sum(
                1
                for row in after_by_id.values()
                if not required_metadata.issubset((row.get("metadata") or {}).keys())
            )
            if set(after_by_id) == set(source_by_id) and not missing_metadata:
                break
            if attempt < 29:
                time.sleep(2)
        if set(after_by_id) != set(source_by_id):
            raise ValueError(
                "Target IDs do not exactly match v6_all: "
                f"missing={len(set(source_by_id) - set(after_by_id))}, "
                f"extra={len(set(after_by_id) - set(source_by_id))}"
            )
        if missing_metadata:
            raise ValueError(f"Target metadata incomplete for {missing_metadata} rows")

        indexes = [
            client.describe_index(collection_name=args.target_collection, index_name=name)
            for name in client.list_indexes(collection_name=args.target_collection)
        ]
        report = {
            "status": "created_and_verified",
            "artifact": str(args.artifact),
            "source_collection": args.source_collection,
            "target_collection": args.target_collection,
            "source_chunks": len(chunks),
            "source_vectors_all": source_vector_count,
            "target_rows_after_query": len(after),
            "target_stats": client.get_collection_stats(collection_name=args.target_collection),
            "target_vector_dimension": target_dimension,
            "runtime_embedding_model": args.embedding_model,
            "runtime_embedding_dimension": args.embedding_dimension,
            "runtime_embedding_compatibility": compatibility,
            "indexes": indexes,
        }
        report_path = args.artifact / "milvus_clean_collection_report.json"
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, default=str))
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
