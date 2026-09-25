from typing import Any

from app.schemas.metadata import (
    CHANNELS,
    CUSTOMER_SEGMENTS,
    DOCUMENT_STATUSES,
    DOCUMENT_TYPES,
    DOMAINS,
    FILTER_FIELDS,
    PRODUCT_FAMILIES,
    REGULATORY_SCOPES,
    SERVICE_SCOPES,
    TRANSACTION_TYPES,
    MetadataFilter,
)
from app.schemas.rag import QueryUnderstanding

FILTER_CONFIDENCE_THRESHOLD = 0.80

ENUM_FILTER_VALUES: dict[str, set[str]] = {
    "document_type": DOCUMENT_TYPES,
    "domain": DOMAINS,
    "status": DOCUMENT_STATUSES,
    "product_family": PRODUCT_FAMILIES,
    "customer_segment": CUSTOMER_SEGMENTS,
    "channel": CHANNELS,
    "transaction_type": TRANSACTION_TYPES,
    "service_scope": SERVICE_SCOPES,
    "regulatory_scope": REGULATORY_SCOPES,
}

FILTER_VALUE_ALIASES = {
    "customer_segment": {
        "cá nhân": "individual",
        "khách hàng cá nhân": "individual",
        "doanh nghiệp vừa và nhỏ": "sme",
        "khách hàng sme": "sme",
        "doanh nghiệp": "corporate",
        "organization": "corporate",
        "business": "corporate",
        "khách hàng doanh nghiệp": "corporate",
        "tổ chức": "corporate",
        "khách hàng tổ chức": "corporate",
        "định chế tài chính": "institutional",
    },
}


def _canonical_value(field: str, value: Any) -> Any:
    if isinstance(value, list):
        return [_canonical_value(field, item) for item in value]
    if not isinstance(value, str):
        return value
    normalized = value.strip().lower()
    if field == "institution_id":
        return normalized.replace(" ", "_")
    return FILTER_VALUE_ALIASES.get(field, {}).get(normalized, normalized)


def _has_only_allowed_values(field: str, operator: str, value: Any) -> bool:
    allowed = ENUM_FILTER_VALUES.get(field)
    if allowed is None:
        return True
    values = value if operator == "in" and isinstance(value, list) else [value]
    return all(isinstance(item, str) and item in allowed for item in values)


def build_retrieval_filters(understanding: QueryUnderstanding) -> list[MetadataFilter]:
    """Validate LLM-produced filters before they reach the vector repository."""

    filters: list[MetadataFilter] = []
    seen: set[tuple[str, str, str]] = set()

    for item in understanding.filters:
        if item.field not in FILTER_FIELDS:
            continue
        confidence = understanding.filter_confidence.get(item.field, 0.0)
        if confidence < FILTER_CONFIDENCE_THRESHOLD:
            continue
        value = _canonical_value(item.field, item.value)
        if not _has_only_allowed_values(item.field, item.operator, value):
            # A named product such as VCB-iB@nking must remain semantic query
            # text, not become an impossible product_family filter.
            continue
        normalized_item = item.model_copy(update={"value": value})
        key = (normalized_item.field, normalized_item.operator, str(value))
        if key in seen:
            continue
        seen.add(key)
        filters.append(normalized_item)

    if not any(item.field == "status" for item in filters):
        filters.append(MetadataFilter(field="status", operator="eq", value="active"))

    return filters
