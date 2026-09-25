from datetime import date, datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DOCUMENT_TYPES = {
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

PRODUCT_FAMILIES = {
    "account",
    "card",
    "loan",
    "deposit",
    "transfer",
    "payment",
    "insurance",
    "investment",
    "other",
}

DOCUMENT_STATUSES = {"draft", "active", "expired", "archived", "withdrawn"}
DOMAINS = {
    "account",
    "card",
    "deposit",
    "loan",
    "transfer",
    "payment",
    "digital_banking",
    "cash",
    "foreign_exchange",
    "remittance",
    "kyc",
    "aml",
    "fraud",
    "customer_support",
    "other",
}
CUSTOMER_SEGMENTS = {"individual", "sme", "corporate", "institutional", "vip", "all"}
CHANNELS = {
    "branch",
    "atm",
    "pos",
    "internet_banking",
    "mobile_banking",
    "phone_banking",
    "qr",
    "e_commerce",
    "all",
}
TRANSACTION_TYPES = {
    "cash_withdrawal",
    "cash_deposit",
    "internal_transfer",
    "interbank_transfer",
    "international_transfer",
    "card_payment",
    "bill_payment",
    "top_up",
    "all",
}
SERVICE_SCOPES = {
    "fee",
    "limit",
    "rate",
    "eligibility",
    "procedure",
    "required_documents",
    "security",
    "complaint",
    "support",
    "all",
}
REGULATORY_SCOPES = {"internal_policy", "sbv", "tax", "aml", "kyc", "pci_dss", "other"}
ACCESS_LEVELS = {"public", "authenticated", "internal", "restricted"}
INSTITUTION_TYPES = {
    "bank",
    "financial_institution",
    "payment_provider",
    "regulator",
    "corporate",
    "unknown",
}

FILTER_FIELDS = {
    "document_type",
    "domain",
    "language",
    "market",
    "status",
    "product_code",
    "product_family",
    "customer_segment",
    "channel",
    "transaction_type",
    "service_scope",
    "currency",
    "region",
    "regulatory_scope",
    "effective_from",
    "effective_to",
    "published_at",
    "institution_id",
}


class MetadataFilter(BaseModel):
    field: str
    operator: Literal["eq", "in", "gte", "lte", "contains"] = "eq"
    value: Any


class BankingDocumentMetadata(BaseModel):
    """Document-level metadata stored on every indexed chunk."""

    model_config = ConfigDict(extra="allow")

    document_id: str = Field(min_length=1)
    document_version: str = Field(min_length=1)
    title: str = Field(min_length=1)
    document_type: str = "other"
    domain: list[str] = Field(default_factory=list)
    language: str = "vi"
    market: str = "VN"
    status: str = "active"
    effective_from: date
    effective_to: date | None = None
    source_uri: str = Field(min_length=1)
    source_system: str = Field(min_length=1)

    # The import source (source_system) is not the same as the institution
    # whose policy/product is described by the document.
    institution_id: str | None = None
    institution_name: str | None = None
    # Explicit classification prevents a system inventory from presenting
    # every issuer, wallet, regulator, or unrelated upload as a bank.
    institution_type: str = "unknown"

    product_code: str | None = None
    product_family: str | None = None
    customer_segment: list[str] = Field(default_factory=list)
    channel: list[str] = Field(default_factory=list)
    transaction_type: list[str] = Field(default_factory=list)
    service_scope: list[str] = Field(default_factory=list)
    currency: list[str] = Field(default_factory=list)
    region: list[str] = Field(default_factory=list)
    regulatory_scope: list[str] = Field(default_factory=list)

    published_at: datetime | None = None
    last_updated_at: datetime | None = None
    access_level: str = "public"
    allowed_roles: list[str] = Field(default_factory=list)
    authoring_department: str | None = None
    parent_document_id: str | None = None
    chunk_count: int | None = Field(default=None, ge=1)
    approved_by: str | None = None
    ingestion_batch_id: str | None = None
    parser_name: str | None = None
    parser_version: str | None = None
    chunking_strategy: str | None = None
    chunking_version: str | None = None
    embedding_model: str | None = None
    embedding_version: str | None = None
    indexed_at: datetime | None = None

    ingested_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )

    @field_validator("document_type")
    @classmethod
    def validate_document_type(cls, value: str) -> str:
        if value not in DOCUMENT_TYPES:
            raise ValueError(f"Unsupported document_type: {value}")
        return value

    @field_validator("institution_type")
    @classmethod
    def validate_institution_type(cls, value: str) -> str:
        if value not in INSTITUTION_TYPES:
            raise ValueError(f"Unsupported institution_type: {value}")
        return value

    @field_validator("product_family")
    @classmethod
    def validate_product_family(cls, value: str | None) -> str | None:
        if value is not None and value not in PRODUCT_FAMILIES:
            raise ValueError(f"Unsupported product_family: {value}")
        return value

    @field_validator("status")
    @classmethod
    def validate_status(cls, value: str) -> str:
        if value not in DOCUMENT_STATUSES:
            raise ValueError(f"Unsupported status: {value}")
        return value

    @field_validator("domain")
    @classmethod
    def validate_domain(cls, value: list[str]) -> list[str]:
        return cls._validate_enum_list(value, "domain", DOMAINS)

    @field_validator("customer_segment")
    @classmethod
    def validate_customer_segment(cls, value: list[str]) -> list[str]:
        return cls._validate_enum_list(value, "customer_segment", CUSTOMER_SEGMENTS)

    @field_validator("channel")
    @classmethod
    def validate_channel(cls, value: list[str]) -> list[str]:
        return cls._validate_enum_list(value, "channel", CHANNELS)

    @field_validator("transaction_type")
    @classmethod
    def validate_transaction_type(cls, value: list[str]) -> list[str]:
        return cls._validate_enum_list(value, "transaction_type", TRANSACTION_TYPES)

    @field_validator("service_scope")
    @classmethod
    def validate_service_scope(cls, value: list[str]) -> list[str]:
        return cls._validate_enum_list(value, "service_scope", SERVICE_SCOPES)

    @field_validator("regulatory_scope")
    @classmethod
    def validate_regulatory_scope(cls, value: list[str]) -> list[str]:
        return cls._validate_enum_list(value, "regulatory_scope", REGULATORY_SCOPES)

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value: list[str]) -> list[str]:
        normalized = [item.upper() for item in value]
        invalid = [item for item in normalized if len(item) != 3 or not item.isalpha()]
        if invalid:
            raise ValueError(f"Currency must use ISO-like 3-letter codes: {invalid}")
        return cls._deduplicate(normalized)

    @field_validator("access_level")
    @classmethod
    def validate_access_level(cls, value: str) -> str:
        if value not in ACCESS_LEVELS:
            raise ValueError(f"Unsupported access_level: {value}")
        return value

    @staticmethod
    def _deduplicate(value: list[str]) -> list[str]:
        return list(dict.fromkeys(value))

    @classmethod
    def _validate_enum_list(
        cls,
        value: list[str],
        field_name: str,
        allowed: set[str],
    ) -> list[str]:
        invalid = sorted(set(value) - allowed)
        if invalid:
            raise ValueError(f"Unsupported {field_name} values: {invalid}")
        return cls._deduplicate(value)


class ChunkInput(BaseModel):
    chunk_id: str | None = None
    content: str = Field(min_length=1)
    chunk_index: int = Field(default=0, ge=0)
    page_number: int | None = Field(default=None, ge=1)
    section_path: list[str] = Field(default_factory=list)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    content_hash: str | None = None
