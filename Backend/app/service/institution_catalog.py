"""Application-owned institution catalog.

The catalog is deliberately independent from vector metadata.  Milvus remains
the source for document retrieval, but it is not authoritative for questions
about which organisations are in this demo's supported inventory.  This keeps
catalog answers stable when an old or manually inserted vector carries a stale
institution id.
"""

from __future__ import annotations

from typing import Final


# Keep this list small, explicit and reviewable.  The first sixteen entries
# mirror the checked-in banking taxonomy.  TPBank is included because the
# corpus contains its account terms (TPBank / Ngân hàng TMCP Tiên Phong), even
# though the legacy metadata extractor left that document as ``unknown``.
# NVIDIA is intentionally absent: it is an embedding/model vendor, not a
# banking organisation supported by this application.
_CANONICAL_INSTITUTIONS: Final[tuple[dict[str, str], ...]] = (
    {"id": "acb", "name": "ACB", "institution_type": "bank"},
    {"id": "bidv", "name": "BIDV", "institution_type": "bank"},
    {"id": "cimb_vn", "name": "CIMB Việt Nam", "institution_type": "bank"},
    {"id": "hdbank", "name": "HDBank", "institution_type": "bank"},
    {"id": "kienlongbank", "name": "KienlongBank", "institution_type": "bank"},
    {"id": "momo", "name": "MoMo", "institution_type": "payment_provider"},
    {"id": "msb", "name": "MSB", "institution_type": "bank"},
    {
        "id": "nhnn",
        "name": "Ngân hàng Nhà nước Việt Nam",
        "institution_type": "regulator",
    },
    {"id": "sacombank", "name": "Sacombank", "institution_type": "bank"},
    {"id": "seabank", "name": "SeABank", "institution_type": "bank"},
    {
        "id": "shinhan_finance",
        "name": "Shinhan Finance",
        "institution_type": "financial_institution",
    },
    {"id": "techcombank", "name": "Techcombank", "institution_type": "bank"},
    {"id": "topi", "name": "TOPI", "institution_type": "financial_institution"},
    {"id": "tpbank", "name": "TPBank", "institution_type": "bank"},
    {"id": "vietcombank", "name": "Vietcombank", "institution_type": "bank"},
    {
        "id": "viettel_money",
        "name": "Viettel Money",
        "institution_type": "payment_provider",
    },
    {"id": "vpbank", "name": "VPBank", "institution_type": "bank"},
)


def canonical_institutions() -> list[dict[str, str]]:
    """Return a defensive copy for planner and answer layers."""

    return [dict(item) for item in _CANONICAL_INSTITUTIONS]
