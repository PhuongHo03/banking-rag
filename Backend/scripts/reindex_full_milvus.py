"""Re-index the parser-owned banking.v2 collection for the RAG backend.

The parser collection uses 2048-dimensional vectors and a different schema.
The runtime embedding endpoint currently serves Qwen3-Embedding-0.6B at 1024
dimensions, so changing the collection name alone would make vector search
invalid. This script preserves the parser metadata, normalizes the fields used
by the backend, and creates a compatible 1024-dimensional collection.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

import httpx
from pymilvus import MilvusClient

from app.repos.milvus_vector_repository import MilvusVectorRepository
from app.repos.vector_repository import VectorRecord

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
    "kienlongbank": "KienlongBank",
    "topi": "TOPI",
    "seabank": "SeABank",
    "shinhan_finance": "Shinhan Finance",
}

CHANNEL_MAP = {"mobile_app": "mobile_banking", "website": "internet_banking"}
SEGMENT_MAP = {"business": "corporate", "organization": "corporate"}


def _first_known(values: Any) -> str | None:
    if not isinstance(values, list):
        values = [values]
    for value in values:
        normalized = str(value or "").strip().lower()
        if normalized and normalized != "unknown":
            return normalized
    return None


def normalize_row(row: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    raw = row.get("content_metadata") or {}
    source = row.get("source") or {}
    document_id = str(raw.get("doc_id") or source.get("doc_id") or "unknown")
    document_version = str(
        raw.get("doc_version_id") or source.get("doc_version_id") or document_id
    )
    chunk_id = str(raw.get("chunk_id") or f"{document_version}:chunk:{raw.get('chunk_index', 0)}")
    document_type = str(raw.get("doc_type") or "other").lower()
    document_type = DOCUMENT_TYPE_MAP.get(document_type, document_type)
    if document_type not in {
        "product_terms", "fee_schedule", "interest_rate", "limit_schedule",
        "policy", "procedure", "faq", "regulation", "announcement", "campaign",
        "security_notice", "form", "manual", "other",
    }:
        document_type = "other"

    product_values = [
        str(item).lower()
        for item in (raw.get("product_family_ids") or [])
        if str(item).lower() != "unknown"
    ]
    product_family = None
    for value in product_values:
        candidate = PRODUCT_FAMILY_MAP.get(value, value)
        if candidate in {
            "account", "card", "loan", "deposit", "transfer", "payment",
            "insurance", "investment", "other",
        }:
            product_family = candidate
            break

    institution_id = _first_known(raw.get("institution_ids")) or _first_known(raw.get("issuer_id"))
    source_id = str(source.get("source_id") or raw.get("original_filename") or document_id)
    page_number = raw.get("page_number") or raw.get("page_start")
    try:
        page_number = int(page_number) if page_number is not None else None
    except (TypeError, ValueError):
        page_number = None
    try:
        chunk_index = int(raw.get("chunk_index", 0))
    except (TypeError, ValueError):
        chunk_index = 0

    topic_values = [str(item).lower() for item in (raw.get("topic_ids") or [])]
    domain_values: list[str] = []
    for topic in topic_values:
        root = topic.split(".", 1)[0]
        if root in {
            "account", "card", "deposit", "loan", "payment", "transfer",
            "foreign_exchange", "aml", "fraud",
        }:
            domain_values.append(root)
        elif root in {"authentication", "data_privacy"}:
            domain_values.append("digital_banking")
    if not domain_values:
        domain_values = [
            value for value in product_values
            if value in {"account", "card", "deposit", "loan", "payment", "foreign_exchange"}
        ]
    institution_name = INSTITUTION_NAMES.get(institution_id or "", institution_id)
    metadata: dict[str, Any] = {
        "document_id": document_id,
        "document_version": document_version,
        "title": str(raw.get("document_title") or source_id),
        "document_type": document_type,
        "domain": sorted(set(domain_values)),
        "language": _first_known(raw.get("languages")) or "vi",
        "market": "VN",
        "status": "active",
        "effective_from": "1970-01-01",
        "effective_to": None,
        "source_uri": f"banking_docs://{source_id}",
        "source_system": "parser_banking_v2",
        "institution_id": institution_id,
        "institution_name": institution_name,
        "product_family": product_family,
        "customer_segment": sorted(set(
            SEGMENT_MAP.get(str(item).lower(), str(item).lower())
            for item in (raw.get("customer_segments") or [])
            if str(item).lower() != "unknown"
        )),
        "channel": sorted(set(
            CHANNEL_MAP.get(str(item).lower(), str(item).lower())
            for item in (raw.get("channels") or [])
            if str(item).lower() in {
                "branch", "atm", "pos", "internet_banking", "mobile_banking",
                "phone_banking", "qr", "e_commerce", "mobile_app", "website",
            }
        )),
        "transaction_type": [],
        "service_scope": [],
        "currency": [],
        "region": [],
        "regulatory_scope": [],
        "page_number": page_number,
        "page_start": raw.get("page_start"),
        "page_end": raw.get("page_end"),
        "source_pages": raw.get("source_pages") or [],
        "section_path": raw.get("section_path") or [],
        "chunk_index": chunk_index,
        "chunk_kind": raw.get("chunk_kind"),
        "schema_version": raw.get("schema_version"),
        "source_verification_status": raw.get("source_verification_status"),
    }
    return chunk_id, document_id, str(row.get("text") or ""), metadata


async def embed_batch(
    client: httpx.AsyncClient,
    endpoint: str,
    model: str,
    texts: list[str],
) -> list[list[float]]:
    response = await client.post(
        endpoint,
        json={"model": model, "input": texts},
        headers={"Content-Type": "application/json"},
        timeout=120.0,
    )
    response.raise_for_status()
    data = response.json().get("data", [])
    data.sort(key=lambda item: int(item.get("index", 0)))
    vectors = [item["embedding"] for item in data]
    if len(vectors) != len(texts) or any(len(vector) != 1024 for vector in vectors):
        raise RuntimeError(f"Embedding dimension/batch mismatch: {len(vectors)} vectors")
    return vectors


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="banking_chunks_v6_all")
    parser.add_argument("--target", default="banking_chunks_full_rag")
    parser.add_argument("--milvus-uri", default="http://milvus:19530")
    parser.add_argument("--embedding-url", default="http://192.168.2.74:8017/v1/embeddings")
    parser.add_argument("--embedding-model", default="qwen3-embedding-0.6b")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    source = MilvusClient(uri=args.milvus_uri)
    rows = source.query(
        collection_name=args.source,
        filter="",
        output_fields=["source", "content_metadata", "text"],
        limit=16384,
    )
    parsed = [normalize_row(row) for row in rows if str(row.get("text") or "").strip()]
    print(f"source={args.source} rows={len(rows)} usable={len(parsed)}")

    target = MilvusVectorRepository(
        uri=args.milvus_uri,
        token=None,
        collection=args.target,
        vector_size=1024,
        index_type="GPU_CAGRA",
        metric_type="IP",
    )
    await target._ensure_ready()
    async with httpx.AsyncClient() as http:
        pending: list[VectorRecord] = []
        write_batch_size = args.batch_size * 8
        for start in range(0, len(parsed), args.batch_size):
            batch = parsed[start : start + args.batch_size]
            vectors = await embed_batch(
                http,
                args.embedding_url,
                args.embedding_model,
                [item[2] for item in batch],
            )
            pending.extend(
                VectorRecord(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    content=text,
                    metadata=metadata,
                    vector=vector,
                )
                for (chunk_id, document_id, text, metadata), vector in zip(batch, vectors)
            )
            if len(pending) >= write_batch_size:
                await target.upsert(pending)
                pending = []
            print(f"indexed={min(start + len(batch), len(parsed))}/{len(parsed)}", flush=True)

        if pending:
            await target.upsert(pending)

    print(json.dumps({"source": args.source, "target": args.target, "indexed": len(parsed)}))


if __name__ == "__main__":
    asyncio.run(main())
