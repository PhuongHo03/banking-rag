"""Audit the runtime institution catalog without changing indexed data."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.dependencies import get_container

OUTPUT = Path("reports/institution_catalog_audit_20260919.json")


async def collect() -> dict[str, object]:
    repository = get_container().vector_repository
    institutions = await repository.list_institutions()
    unknown = [
        item["id"]
        for item in institutions
        if str(item.get("institution_type") or "unknown") == "unknown"
    ]
    return {
        "source": "runtime_vector_catalog",
        "mutated": False,
        "institution_count": len(institutions),
        "classified_count": len(institutions) - len(unknown),
        "unclassified_count": len(unknown),
        "institutions": institutions,
        "follow_up": (
            "Backfill institution_type from verified metadata before answering bank-only "
            "inventory questions."
            if unknown
            else None
        ),
    }


async def main() -> None:
    report = await collect()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "institution_count", "classified_count", "unclassified_count", "mutated"
    )}, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
