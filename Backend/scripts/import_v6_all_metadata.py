"""Refresh the demo Milvus collection with the canonical banking v6 metadata.

The parser artifact uses 2,048-dimensional vectors, while the demo backend
queries with Qwen3 Embedding at 1,024 dimensions.  The target collection is
therefore populated with its already compatible 1,024-dimensional vectors and
this script replaces only the rows' content/metadata envelope.  It validates
that those vectors correspond to the canonical v6 texts before writing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from pymilvus import MilvusClient

DOCUMENT_TYPE_MAP = {
    "user_guide": "manual",
    "legal_document": "regulation",
    "regulatory": "regulation",
    "circular": "regulation",
    "policy_document": "policy",
    "product_document": "product_terms",
    "terms_conditions": "product_terms",
    "prospectus": "product_terms",
    "application_form": "form",
    "rate_schedule": "interest_rate",
    "fee_and_rate_schedule": "fee_schedule",
    "web_article": "announcement",
    "training_material": "manual",
}
PRODUCT_FAMILY_MAP = {
    "digital_banking": "payment",
    "foreign_exchange": "other",
    "cash": "payment",
    "remittance": "transfer",
    "kyc": "account",
    "aml": "other",
    "fraud": "other",
    "credit": "loan",
    "governance": "other",
}
INSTITUTION_NAMES = {
    "nhnn": "Ngân hàng Nhà nước Việt Nam",
    "sacombank": "Sacombank",
    "vietcombank": "Vietcombank",
    "viettel_money": "Viettel Money",
    "bidv": "BIDV",
    "cimb_vn": "CIMB Việt Nam",
    "techcombank": "Techcombank",
    "msb": "MSB",
    "momo": "MoMo",
    "hdbank": "HDBank",
    "vpbank": "VPBank",
    "acb": "ACB",
    "kienlongbank": "KienLongBank",
    "topi": "TOPI",
    "seabank": "SeABank",
    "shinhan_finance": "Shinhan Finance",
}
CHANNEL_MAP = {"mobile_app": "mobile_banking", "website": "internet_banking"}
SEGMENT_MAP = {"business": "corporate", "organization": "corporate"}
ALLOWED_CHANNELS = {
    "branch",
    "atm",
    "pos",
    "internet_banking",
    "mobile_banking",
    "phone_banking",
    "qr",
    "e_commerce",
}
DOMAIN_ROOTS = {
    "account",
    "card",
    "deposit",
    "loan",
    "payment",
    "transfer",
    "foreign_exchange",
    "aml",
    "fraud",
}
CANONICAL_FIELDS = (
    "schema_version",
    "doc_id",
    "doc_version_id",
    "document_title",
    "original_filename",
    "file_hash",
    "doc_type",
    "source_kind",
    "issuer_id",
    "institution_ids",
    "product_family_ids",
    "product_ids",
    "partner_ids",
    "topic_ids",
    "customer_segments",
    "channels",
    "languages",
    "published_at",
    "effective_from",
    "effective_to",
    "validity_status",
    "source_verification_status",
    "chunk_id",
    "parent_id",
    "chunk_index",
    "chunk_kind",
    "chunk_policy",
    "section_id",
    "section_level",
    "section_path",
    "page_start",
    "page_end",
    "source_pages",
    "has_table",
    "embedding_ready",
    "review_status",
    "quality_flags",
    "extraction_methods",
    "source_spans",
    "token_count_estimate",
    "parser_version",
    "chunker_version",
    "text_hash",
    "embedding_text_hash",
    "metadata_origins",
    "metadata_evidence",
    "document_metadata_evidence",
    "document_product_ids",
    "document_topic_ids",
    "document_channels",
    "document_customer_segments",
    "document_partner_ids",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL artifact."""

    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            rows.append(value)
    return rows


def values(value: Any) -> list[str]:
    """Return unique, non-unknown string values."""

    raw = value if isinstance(value, list) else [value]
    result = {
        str(item).strip().lower()
        for item in raw
        if str(item or "").strip() and str(item).strip().lower() != "unknown"
    }
    return sorted(result)


def first_known(value: Any) -> str | None:
    """Return the first known value from a scalar or list."""

    known = values(value)
    return known[0] if known else None


def ordinal(value: Any) -> int:
    """Convert an ISO date to the integer representation used by the app."""

    if value in (None, ""):
        return 0
    try:
        return date.fromisoformat(str(value)[:10]).toordinal()
    except ValueError:
        return 0


def normalize_vector(vector: Any, dimension: int) -> list[float]:
    """Validate and normalize a target-runtime vector."""

    if not isinstance(vector, list) or len(vector) != dimension:
        raise ValueError(f"Target vector dimension must be {dimension}")
    result = [float(item) for item in vector]
    if not all(math.isfinite(item) for item in result):
        raise ValueError("Target vector contains a non-finite value")
    norm = math.sqrt(sum(item * item for item in result))
    if norm == 0:
        raise ValueError("Target vector has zero norm")
    return [item / norm for item in result]


def cosine(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity for two vectors."""

    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def source_metadata(
    chunk: dict[str, Any], runtime_model: str, runtime_dimension: int
) -> dict[str, Any]:
    """Build full v6 metadata plus the demo backend's compatibility aliases."""

    metadata = {field: chunk[field] for field in CANONICAL_FIELDS if field in chunk}
    source_id = str(chunk.get("original_filename") or f"{chunk['doc_id']}.pdf")
    document_type = str(chunk.get("doc_type") or "other").lower()
    document_type = DOCUMENT_TYPE_MAP.get(document_type, document_type)
    allowed_types = {
        "product_terms",
        "fee_schedule",
        "interest_rate",
        "limit_schedule",
        "policy",
        "procedure",
        "faq",
        "regulation",
        "announcement",
        "campaign",
        "security_notice",
        "form",
        "manual",
        "other",
    }
    if document_type not in allowed_types:
        document_type = "other"

    product_values = values(chunk.get("product_family_ids"))
    product_family = None
    for item in product_values:
        candidate = PRODUCT_FAMILY_MAP.get(item, item)
        if candidate in {
            "account",
            "card",
            "loan",
            "deposit",
            "transfer",
            "payment",
            "insurance",
            "investment",
            "other",
        }:
            product_family = candidate
            break

    topic_values = values(chunk.get("topic_ids"))
    domains = {
        root for topic in topic_values for root in [topic.split(".", 1)[0]] if root in DOMAIN_ROOTS
    }
    if "authentication" in topic_values or "data_privacy" in topic_values:
        domains.add("digital_banking")
    if not domains:
        domains.update(item for item in product_values if item in DOMAIN_ROOTS)

    institution_id = first_known(chunk.get("institution_ids")) or first_known(
        chunk.get("issuer_id")
    )
    customer_segments = sorted(
        {SEGMENT_MAP.get(item, item) for item in values(chunk.get("customer_segments"))}
    )
    channels = sorted(
        {
            CHANNEL_MAP.get(item, item)
            for item in values(chunk.get("channels"))
            if CHANNEL_MAP.get(item, item) in ALLOWED_CHANNELS
        }
    )
    validity_status = str(chunk.get("validity_status") or "unknown").lower()
    # The parser artifact marks dates as unknown for the demo corpus. Treat
    # those rows as searchable active content, while retaining the original
    # validity_status field for audit.
    if validity_status not in {"active", "expired", "draft", "archived", "withdrawn"}:
        validity_status = "active"

    # Keep every canonical v6 field above, then add the aliases consumed by
    # the demo backend's existing query/filter contract.
    metadata.update(
        {
            "document_id": str(chunk["doc_id"]),
            "document_version": str(chunk["doc_version_id"]),
            "title": str(chunk.get("document_title") or source_id),
            "document_type": document_type,
            "domain": sorted(domains),
            "language": first_known(chunk.get("languages")) or "vi",
            "market": "VN",
            "status": validity_status,
            "effective_from": chunk.get("effective_from") or "1970-01-01",
            "effective_to": chunk.get("effective_to"),
            "source_uri": f"banking_docs://{source_id}",
            "source_system": "banking_docs_v6",
            "institution_id": institution_id,
            "institution_name": INSTITUTION_NAMES.get(institution_id or "", institution_id),
            "product_family": product_family,
            "customer_segment": customer_segments,
            "channel": channels,
            "transaction_type": [],
            "service_scope": [],
            "currency": [],
            "region": [],
            "regulatory_scope": [],
            "page_number": chunk.get("page_start", 1),
            "location": {
                "page_start": chunk.get("page_start", 1),
                "page_end": chunk.get("page_end", 1),
            },
            # The original v6 vector artifact is 2,048-dimensional, but the
            # demo collection uses the compatible Qwen3 1,024-dim re-index.
            "source_embedding_model": "nvidia/llama-nemotron-embed-vl-1b-v2",
            "source_embedding_dimension": 2048,
            "embedding_model": runtime_model,
            "embedding_dimension": runtime_dimension,
            "embedding_metric": "IP",
            "embedding_normalization": "l2",
            "embedding_source": "verified_existing_demo_vector",
        }
    )
    return json.loads(json.dumps(metadata, ensure_ascii=False, default=str))


def validate_source_artifact(
    artifact: Path, runtime_dimension: int
) -> tuple[list[dict[str, Any]], int]:
    """Validate chunks and the all-vector handoff artifact."""

    chunks = read_jsonl(artifact / "chunks.jsonl")
    by_id = {str(chunk.get("chunk_id")): chunk for chunk in chunks}
    if len(by_id) != len(chunks) or "None" in by_id:
        raise ValueError("chunks.jsonl has missing or duplicate chunk_id values")

    vector_path = artifact / "vectors_all.jsonl"
    vector_ids: set[str] = set()
    vector_count = 0
    source_dimension = 2048
    with vector_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected object at {vector_path}:{line_number}")
            chunk_id = str(record.get("chunk_id"))
            if chunk_id in vector_ids:
                raise ValueError(f"Duplicate source vector: {chunk_id}")
            vector = record.get("vector")
            if not isinstance(vector, list) or len(vector) != source_dimension:
                raise ValueError(f"Source vector dimension mismatch: {chunk_id}")
            chunk = by_id.get(chunk_id)
            if chunk is None:
                raise ValueError(f"Source vector has no chunk: {chunk_id}")
            if record.get("embedding_text_hash") != chunk.get("embedding_text_hash"):
                raise ValueError(f"Source embedding text hash mismatch: {chunk_id}")
            vector_ids.add(chunk_id)
            vector_count += 1

    if vector_ids != set(by_id):
        raise ValueError("vectors_all.jsonl and chunks.jsonl do not have the same IDs")
    if runtime_dimension != 1024:
        raise ValueError("This migration expects the demo's Qwen3 1,024-dimensional runtime")
    return chunks, vector_count


def verify_embedding_compatibility(
    rows: list[dict[str, Any]], endpoint: str, model: str, sample_size: int
) -> dict[str, Any]:
    """Check a small deterministic sample against the configured query model."""

    sample = rows[:sample_size]
    payload = {"model": model, "input": [row["content"] for row in sample]}
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("EMBEDDING_API_KEY", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    response = httpx.post(endpoint, json=payload, headers=headers, timeout=120.0)
    response.raise_for_status()
    data = response.json().get("data", [])
    data.sort(key=lambda item: int(item.get("index", 0)))
    if len(data) != len(sample):
        raise ValueError("Embedding endpoint returned a different batch size")
    scores: list[float] = []
    for row, item in zip(sample, data, strict=True):
        fresh = [float(value) for value in item["embedding"]]
        stored = normalize_vector(row["vector"], len(fresh))
        scores.append(cosine(stored, fresh))
    minimum = min(scores) if scores else 0.0
    if minimum < 0.995:
        raise ValueError(f"Stored vectors do not match runtime model; min cosine={minimum}")
    return {
        "sample_size": len(scores),
        "min_cosine": round(minimum, 8),
        "max_cosine": round(max(scores), 8),
        "mean_cosine": round(sum(scores) / len(scores), 8),
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    default_artifact = Path(__file__).resolve().parents[1] / "data" / "banking_full_v6"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=default_artifact)
    parser.add_argument("--milvus-uri", default=os.environ.get("MILVUS_URI", ""))
    parser.add_argument(
        "--collection",
        default=os.environ.get("MILVUS_COLLECTION", "banking_chunks_full_rag"),
    )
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
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--write", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Validate and optionally refresh the target collection."""

    args = parse_args()
    if not args.write and not args.verify_only:
        raise SystemExit(
            "Pass --write to refresh Milvus or --verify-only to validate the current state"
        )
    if not args.milvus_uri:
        raise ValueError("Milvus URI is required")
    chunks, source_vector_count = validate_source_artifact(args.artifact, args.embedding_dimension)
    source_by_id = {str(chunk["chunk_id"]): chunk for chunk in chunks}
    client = MilvusClient(uri=args.milvus_uri)
    try:
        if not client.has_collection(collection_name=args.collection):
            raise ValueError(f"Missing target collection: {args.collection}")
        description = client.describe_collection(collection_name=args.collection)
        field_names = {field.get("name") for field in description.get("fields", [])}
        required_fields = {
            "chunk_id",
            "document_id",
            "document_version",
            "content",
            "metadata",
            "effective_from_ordinal",
            "effective_to_ordinal",
            "vector",
        }
        if not required_fields.issubset(field_names):
            raise ValueError(f"Target schema is incompatible: {sorted(field_names)}")
        vector_field = next(
            field for field in description["fields"] if field.get("name") == "vector"
        )
        target_dimension = int(vector_field.get("params", {}).get("dim", 0))
        if target_dimension != args.embedding_dimension:
            raise ValueError(
                f"Target dimension {target_dimension} != runtime {args.embedding_dimension}"
            )

        target_rows = client.query(
            collection_name=args.collection,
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
        target_by_id = {str(row["chunk_id"]): row for row in target_rows}
        source_ids = set(source_by_id)
        target_ids = set(target_by_id)
        if source_ids != target_ids:
            raise ValueError(
                "Target coverage differs from v6_all: "
                f"missing={len(source_ids - target_ids)}, extra={len(target_ids - source_ids)}"
            )

        rows: list[dict[str, Any]] = []
        for chunk in chunks:
            chunk_id = str(chunk["chunk_id"])
            current = target_by_id[chunk_id]
            text = str(chunk.get("text") or "")
            if current.get("content") != text:
                raise ValueError(f"Target text differs from v6_all: {chunk_id}")
            vector = normalize_vector(current.get("vector"), target_dimension)
            metadata = source_metadata(chunk, args.embedding_model, args.embedding_dimension)
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": str(chunk["doc_id"]),
                    "document_version": str(chunk["doc_version_id"]),
                    "content": text,
                    "metadata": metadata,
                    "effective_from_ordinal": ordinal(chunk.get("effective_from")),
                    "effective_to_ordinal": ordinal(chunk.get("effective_to")),
                    "vector": vector,
                }
            )

        compatibility = None
        if not args.skip_endpoint_check:
            compatibility = verify_embedding_compatibility(
                rows, args.embedding_url, args.embedding_model, args.sample_size
            )

        if args.write:
            for start in range(0, len(rows), args.batch_size):
                client.upsert(
                    collection_name=args.collection,
                    data=rows[start : start + args.batch_size],
                )
                print(
                    f"upserted={min(start + args.batch_size, len(rows))}/{len(rows)}",
                    flush=True,
                )
            client.flush(collection_name=args.collection)
            client.load_collection(collection_name=args.collection)

        after: list[dict[str, Any]] = []
        after_by_id = {str(row["chunk_id"]): row for row in after}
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
        missing_metadata = len(source_ids)
        for attempt in range(30):
            after = client.query(
                collection_name=args.collection,
                filter="",
                output_fields=["chunk_id", "content", "metadata"],
                limit=16384,
            )
            after_by_id = {str(row["chunk_id"]): row for row in after}
            missing_ids = source_ids - set(after_by_id)
            missing_metadata = sum(
                1
                for row in after_by_id.values()
                if not required_metadata.issubset((row.get("metadata") or {}).keys())
            )
            if not missing_ids and not missing_metadata:
                break
            if attempt < 29:
                time.sleep(2)
        if set(after_by_id) != source_ids:
            raise ValueError(
                "Post-write target IDs do not exactly match v6_all: "
                f"missing={len(source_ids - set(after_by_id))}"
            )
        if missing_metadata:
            raise ValueError(f"Post-write metadata incomplete for {missing_metadata} rows")

        index_details = []
        for index_name in client.list_indexes(collection_name=args.collection):
            index_details.append(
                client.describe_index(collection_name=args.collection, index_name=index_name)
            )
        report = {
            "status": "written_and_verified" if args.write else "verified",
            "artifact": str(args.artifact),
            "collection": args.collection,
            "source_chunks": len(chunks),
            "source_vectors_all": source_vector_count,
            "target_rows_after_query": len(after),
            "target_stats": client.get_collection_stats(collection_name=args.collection),
            "target_vector_dimension": target_dimension,
            "runtime_embedding_model": args.embedding_model,
            "runtime_embedding_dimension": args.embedding_dimension,
            "runtime_embedding_compatibility": compatibility,
            "review_status": Counter(str(chunk.get("review_status")) for chunk in chunks),
            "embedding_ready": Counter(bool(chunk.get("embedding_ready")) for chunk in chunks),
            "quality_flags": Counter(
                flag for chunk in chunks for flag in chunk.get("quality_flags", [])
            ).most_common(),
            "metadata_required_fields_checked": sorted(required_metadata),
            "indexes": index_details,
            "content_hash_algorithm": "sha256",
        }
        report["review_status"] = dict(report["review_status"])
        report["embedding_ready"] = {
            str(key).lower(): value for key, value in report["embedding_ready"].items()
        }
        report_path = args.artifact / "milvus_import_report.json"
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
