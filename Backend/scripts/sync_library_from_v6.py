"""Synchronize the canonical banking v6 corpus into the document library.

The v6 pipeline already wrote compatible vectors to Milvus.  This utility
backfills the PostgreSQL document registry and copies the original PDFs to
MinIO without re-embedding or replacing any Milvus rows.

Run it from the Backend directory with ``--write`` after the default
validation has completed successfully.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import mimetypes
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pymilvus import MilvusClient
from sqlalchemy import select

from app.config import get_settings
from app.database.session import SessionFactory, dispose_engine
from app.orm.models import ChunkORM, DocumentORM
from app.repos.document_repository import DocumentRepository
from app.repos.minio_file_repository import MinioFileRepository
from app.schemas.metadata import BankingDocumentMetadata
from scripts.import_v6_all_metadata import read_jsonl, source_metadata


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""

    backend_dir = Path(__file__).resolve().parents[1]
    project_dir = backend_dir.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=backend_dir / "data" / "banking_full_v6",
        help="Canonical v6 JSONL artifact directory.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=project_dir / "banking_docs",
        help="Directory containing the original files referenced by archive_member.",
    )
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL"))
    parser.add_argument("--milvus-uri", default=os.environ.get("MILVUS_URI"))
    parser.add_argument("--milvus-token", default=os.environ.get("MILVUS_TOKEN", ""))
    parser.add_argument(
        "--collection",
        default=os.environ.get("MILVUS_COLLECTION", "banking_chunks_rag_final"),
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
    parser.add_argument(
        "--write",
        action="store_true",
        help=(
            "Copy files and write the PostgreSQL registry. Without this flag only "
            "validation runs."
        ),
    )
    return parser.parse_args()


def safe_part(value: str, fallback: str) -> str:
    """Make a stable, filesystem-safe object-key component."""

    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return (cleaned or fallback)[:160]


def sha256_file(path: Path) -> str:
    """Return a file's SHA-256 digest."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_source_file(source_dir: Path, archive_member: str) -> Path:
    """Resolve an artifact member while preventing path traversal."""

    root = source_dir.resolve()
    candidate = (source_dir / archive_member).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Artifact member escapes source directory: {archive_member}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(f"Missing source file: {candidate}")
    return candidate


def load_corpus(
    artifact: Path,
    source_dir: Path,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], list[dict[str, Any]]], dict[str, Path]]:
    """Load and validate the document/chunk/file relationships."""

    documents = read_jsonl(artifact / "documents.jsonl")
    chunks = read_jsonl(artifact / "chunks.jsonl")
    chunks_by_document: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    chunk_ids: set[str] = set()
    for chunk in chunks:
        doc_id = str(chunk.get("doc_id"))
        version = str(chunk.get("doc_version_id"))
        chunk_id = str(chunk.get("chunk_id"))
        if not doc_id or not version or not chunk_id or chunk_id in chunk_ids:
            raise ValueError(f"Invalid or duplicate chunk identity: {chunk_id}")
        chunk_ids.add(chunk_id)
        if not str(chunk.get("text") or "").strip():
            raise ValueError(f"Empty chunk text: {chunk_id}")
        chunks_by_document[(doc_id, version)].append(chunk)

    paths_by_member: dict[str, Path] = {}
    for path in source_dir.rglob("*"):
        if path.is_file():
            paths_by_member[path.relative_to(source_dir).as_posix()] = path

    manifest_members: set[str] = set()
    document_keys: set[tuple[str, str]] = set()
    for document in documents:
        doc_id = str(document.get("doc_id"))
        version = str(document.get("doc_version_id"))
        key = (doc_id, version)
        if key in document_keys:
            raise ValueError(f"Duplicate document identity: {key}")
        document_keys.add(key)
        archive_member = str(document.get("archive_member") or "")
        if not archive_member:
            raise ValueError(f"Document has no archive_member: {key}")
        manifest_members.add(archive_member)
        path = resolve_source_file(source_dir, archive_member)
        paths_by_member[archive_member] = path
        expected_size = int(document.get("file_size_bytes") or 0)
        actual_size = path.stat().st_size
        if expected_size and expected_size != actual_size:
            raise ValueError(
                f"Size mismatch for {archive_member}: expected={expected_size}, "
                f"actual={actual_size}"
            )
        expected_hash = str(document.get("file_hash") or "").removeprefix("sha256:")
        actual_hash = sha256_file(path)
        if expected_hash and expected_hash != actual_hash:
            raise ValueError(f"SHA-256 mismatch for {archive_member}")
        document_chunks = chunks_by_document.get(key, [])
        expected_chunks = int(document.get("chunk_count") or 0)
        if expected_chunks != len(document_chunks):
            raise ValueError(
                f"Chunk count mismatch for {key}: expected={expected_chunks}, "
                f"actual={len(document_chunks)}"
            )

    missing_members = manifest_members - set(paths_by_member)
    extra_members = set(paths_by_member) - manifest_members
    if missing_members or extra_members:
        raise ValueError(
            "Source directory does not exactly match the v6 manifest: "
            f"missing={len(missing_members)}, extra={len(extra_members)}"
        )
    if len(documents) != 200 or len(chunks) != 5362:
        raise ValueError(
            f"Unexpected v6 corpus size: documents={len(documents)}, chunks={len(chunks)}"
        )
    return documents, chunks_by_document, paths_by_member


def validate_milvus(
    *,
    uri: str,
    token: str,
    collection: str,
    documents: list[dict[str, Any]],
    chunks_by_document: dict[tuple[str, str], list[dict[str, Any]]],
) -> None:
    """Ensure every canonical chunk is already live in the active collection."""

    if not uri:
        raise ValueError("MILVUS_URI is required")
    client_kwargs: dict[str, Any] = {"uri": uri}
    if token:
        client_kwargs["token"] = token
    client = MilvusClient(**client_kwargs)
    try:
        if not client.has_collection(collection_name=collection):
            raise ValueError(f"Milvus collection does not exist: {collection}")
        expected: dict[str, tuple[str, str]] = {}
        for document in documents:
            key = (str(document["doc_id"]), str(document["doc_version_id"]))
            for chunk in chunks_by_document[key]:
                expected[str(chunk["chunk_id"])] = key
        rows = client.query(
            collection_name=collection,
            filter="",
            output_fields=["chunk_id", "document_id", "document_version"],
            limit=16384,
            consistency_level="Strong",
        )
        actual = {
            str(row["chunk_id"]): (str(row["document_id"]), str(row["document_version"]))
            for row in rows
        }
        missing = set(expected) - set(actual)
        mismatched = [
            chunk_id
            for chunk_id, identity in expected.items()
            if chunk_id in actual and actual[chunk_id] != identity
        ]
        if missing or mismatched:
            raise ValueError(
                f"Milvus coverage mismatch: missing={len(missing)}, mismatched={len(mismatched)}"
            )
        print(
            f"Milvus validated: collection={collection}, live_rows={len(rows)}, "
            f"v6_rows={len(expected)}, extra_rows={len(set(actual) - set(expected))}"
        )
    finally:
        client.close()


def build_metadata(
    *,
    document: dict[str, Any],
    chunks: list[dict[str, Any]],
    file_path: Path,
    bucket: str,
    storage_key: str,
    embedding_model: str,
    embedding_dimension: int,
    batch_id: str,
) -> tuple[dict[str, Any], str]:
    """Build the library metadata from the canonical v6 chunk metadata."""

    first_chunk = chunks[0]
    file_name = Path(
        str(document.get("original_filename") or file_path.name)
    ).name
    content_type = mimetypes.guess_type(file_name)[0] or "application/pdf"
    metadata = source_metadata(first_chunk, embedding_model, embedding_dimension)
    metadata.update(
        {
            "document_id": str(document["doc_id"]),
            "document_version": str(document["doc_version_id"]),
            "title": str(document.get("document_title") or file_name),
            "file_name": file_name,
            "original_filename": file_name,
            "archive_member": str(document["archive_member"]),
            "content_type": content_type,
            "detected_content_type": content_type,
            "file_size": file_path.stat().st_size,
            "parsed_pages": int(document.get("page_count") or 0),
            "chunk_count": len(chunks),
            "storage_key": storage_key,
            "source_uri": f"banking_docs://{document['archive_member']}",
            "source_system": "banking_docs_v6",
            "content_hash": str(document.get("file_hash") or ""),
            "parser_name": "banking-pdf-parser",
            "parser_version": str(document.get("parser_version") or "v6"),
            "chunking_strategy": "structure_aware",
            "chunking_version": str(first_chunk.get("chunker_version") or "v6"),
            "embedding_model": embedding_model,
            "embedding_dimension": embedding_dimension,
            "ingestion_batch_id": batch_id,
            "ingestion_status": "indexed",
            "indexed_at": datetime.now(timezone.utc).isoformat(),
            "ingested_at": datetime.now(timezone.utc).isoformat(),
            "metadata_source": "banking_full_v6_manifest",
            "bucket": bucket,
            "parse_warnings": [],
        }
    )
    validated = BankingDocumentMetadata.model_validate(metadata)
    return validated.model_dump(mode="json"), file_name


def build_db_chunks(
    chunks: list[dict[str, Any]],
    embedding_model: str,
    embedding_dimension: int,
) -> list[dict[str, Any]]:
    """Convert canonical chunks to the PostgreSQL audit shape."""

    result: list[dict[str, Any]] = []
    for chunk in chunks:
        content = str(chunk["text"])
        chunk_metadata = source_metadata(chunk, embedding_model, embedding_dimension)
        result.append(
            {
                "chunk_id": str(chunk["chunk_id"]),
                "content": content,
                "chunk_index": int(chunk.get("chunk_index") or 0),
                "page_number": int(chunk.get("page_start") or 1),
                "section_path": chunk.get("section_path") or [],
                "char_start": chunk.get("char_start"),
                "char_end": chunk.get("char_end"),
                "content_hash": str(
                    chunk.get("text_hash")
                    or hashlib.sha256(content.encode("utf-8")).hexdigest()
                ),
                "metadata": chunk_metadata,
            }
        )
    return result


async def validate_database_conflicts(
    *,
    documents: list[dict[str, Any]],
    chunks_by_document: dict[tuple[str, str], list[dict[str, Any]]],
) -> None:
    """Check that the backfill will not collide with unrelated registry rows."""

    expected_keys = {
        f"{document['doc_id']}:{document['doc_version_id']}" for document in documents
    }
    expected_chunk_ids = {
        str(chunk["chunk_id"])
        for chunks in chunks_by_document.values()
        for chunk in chunks
    }
    async with SessionFactory() as session:
        existing_keys = set(
            (await session.scalars(select(DocumentORM.document_key))).all()
        )
        existing_chunk_ids = set(
            (
                await session.scalars(
                    select(ChunkORM.chunk_id).where(ChunkORM.chunk_id.in_(expected_chunk_ids))
                )
            ).all()
        )
    unexpected_chunk_collisions = existing_chunk_ids - expected_chunk_ids
    if unexpected_chunk_collisions:
        raise ValueError(
            f"Unexpected existing chunk collisions: {len(unexpected_chunk_collisions)}"
        )
    print(
        f"PostgreSQL validated: existing_documents={len(existing_keys)}, "
        f"documents_to_add={len(expected_keys - existing_keys)}, "
        f"documents_to_refresh={len(expected_keys & existing_keys)}"
    )


async def write_sync(
    *,
    args: argparse.Namespace,
    settings: Any,
    documents: list[dict[str, Any]],
    chunks_by_document: dict[tuple[str, str], list[dict[str, Any]]],
    paths_by_member: dict[str, Path],
) -> None:
    """Copy files and upsert the PostgreSQL document/chunk registry."""

    storage = MinioFileRepository(
        endpoint=settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        bucket=settings.minio_bucket,
        secure=settings.minio_secure,
    )
    batch_id = f"sync-banking-full-v6-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    async with SessionFactory() as session:
        repository = DocumentRepository(session)
        for position, document in enumerate(documents, start=1):
            identity = (str(document["doc_id"]), str(document["doc_version_id"]))
            chunks = chunks_by_document[identity]
            source_path = paths_by_member[str(document["archive_member"])]
            safe_doc = safe_part(identity[0], "document")
            safe_version = safe_part(identity[1], "version")
            safe_name = safe_part(Path(str(document["archive_member"])).name, "document.pdf")
            digest = str(document.get("file_hash") or "").removeprefix("sha256:")[:16]
            storage_key = (
                f"documents/{safe_doc}/{safe_version}/"
                f"{digest or 'source'}-{safe_name}"
            )
            metadata, _ = build_metadata(
                document=document,
                chunks=chunks,
                file_path=source_path,
                bucket=settings.minio_bucket,
                storage_key=storage_key,
                embedding_model=args.embedding_model,
                embedding_dimension=args.embedding_dimension,
                batch_id=batch_id,
            )
            await storage.put_object(
                storage_key,
                source_path.read_bytes(),
                str(metadata["content_type"]),
            )
            await repository.upsert_document(
                document_key=f"{identity[0]}:{identity[1]}",
                document_id=identity[0],
                document_version=identity[1],
                title=str(metadata["title"]),
                metadata=metadata,
                chunks=build_db_chunks(
                    chunks,
                    args.embedding_model,
                    args.embedding_dimension,
                ),
            )
            if position == 1 or position % 10 == 0 or position == len(documents):
                print(f"Synchronized {position}/{len(documents)} documents", flush=True)
    print(f"Sync completed: batch_id={batch_id}")


async def async_main(args: argparse.Namespace) -> None:
    """Validate and optionally execute the synchronization."""

    settings = get_settings()
    if args.database_url:
        settings.database_url = args.database_url
    if args.milvus_uri:
        milvus_uri = args.milvus_uri
    else:
        milvus_uri = settings.milvus_uri
    documents, chunks_by_document, paths_by_member = load_corpus(
        args.artifact.resolve(),
        args.source_dir.resolve(),
    )
    validate_milvus(
        uri=milvus_uri,
        token=args.milvus_token,
        collection=args.collection,
        documents=documents,
        chunks_by_document=chunks_by_document,
    )
    await validate_database_conflicts(
        documents=documents,
        chunks_by_document=chunks_by_document,
    )
    print(
        f"Source validated: documents={len(documents)}, chunks="
        f"{sum(len(items) for items in chunks_by_document.values())}, "
        f"files={len(paths_by_member)}"
    )
    if args.write:
        await write_sync(
            args=args,
            settings=settings,
            documents=documents,
            chunks_by_document=chunks_by_document,
            paths_by_member=paths_by_member,
        )
    else:
        print("Validation only. Pass --write to apply the synchronization.")
    await dispose_engine()


def main() -> int:
    """Run the utility."""

    args = parse_args()
    asyncio.run(async_main(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
