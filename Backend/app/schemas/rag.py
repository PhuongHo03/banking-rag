from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.metadata import MetadataFilter


class RagQueryRequest(BaseModel):
    # Short messages such as "hi", "ok", or "?" still need to reach the
    # planner so it can answer greetings or ask for clarification naturally.
    question: str = Field(min_length=1, max_length=4000)
    # Optional prior question used only to resolve a follow-up after the
    # previous answer asked the user for more context. It must not replace the
    # visible question persisted in chat history.
    previous_question: str | None = Field(default=None, max_length=4000)
    session_id: str | None = Field(default=None, min_length=1, max_length=100)
    top_k: int | None = Field(default=None, ge=1, le=50)
    candidate_k: int | None = Field(default=None, ge=1, le=2000)
    as_of_date: date | None = None

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("question must not be empty")
        return value

    @field_validator("previous_question")
    @classmethod
    def normalize_previous_question(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = " ".join(value.split())
        return value or None


class QueryUnderstanding(BaseModel):
    plan_version: int = Field(default=2, ge=1, le=10)
    original_question: str
    resolved_question: str
    intent: str
    route: Literal["rag", "direct", "clarify", "unsupported"]
    # A coarse semantic class keeps route/source consistency explicit without
    # making the backend infer intent from answer wording or bank-specific
    # keywords.  ``unknown`` preserves compatibility with older planner
    # responses and test doubles.
    task_class: Literal[
        "social",
        "document_factual",
        "out_of_scope",
        "clarification",
        "system_catalog",
        "unknown",
    ] = "unknown"
    # Where the truth for this request should come from. Conversation-only
    # turns may use a generated direct answer; factual document questions must
    # go through retrieval; system inventory questions use backend catalog
    # data instead of letting the LLM guess.
    source_mode: Literal["conversation", "documents", "system_catalog"] = "documents"
    direct_answer: str | None = None
    keywords: list[str] = Field(default_factory=list)
    embedding_text: str
    rerank_text: str
    filters: list[MetadataFilter] = Field(default_factory=list)
    # Filters after repository-side validation/relaxation. Keep planner intent
    # in ``filters`` so diagnostics can compare requested vs applied scope.
    effective_filters: list[MetadataFilter] = Field(default_factory=list)
    filter_confidence: dict[str, float] = Field(default_factory=dict)
    answer_mode: Literal["answer", "count", "list", "compare", "unknown"] = "answer"
    catalog_operation: Literal["none", "count", "list", "count_and_list"] = "none"
    catalog_entity_type: Literal[
        "any",
        "bank",
        "financial_institution",
        "payment_provider",
        "regulator",
        "corporate",
        "unknown",
    ] = "any"
    # Some questions need evidence from several documents/targets even when
    # they are written as one sentence. This is a planner decision, not a
    # keyword or document-count heuristic.
    requires_broad_evidence: bool = False
    needs_clarification: bool = False
    # Keep user-provided slots separate from gaps caused by the current
    # retrieval/evidence set. An empty list means the planner found no
    # blocking slot; it is not evidence that the corpus is complete.
    user_slots: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    clarification_options: list[str] = Field(default_factory=list)
    # The planner decides whether the request contains independent work units.
    # The backend answers focused_question now and leaves the rest for a later
    # turn; list/count requests that are one aggregate unit stay intact.
    scope_mode: Literal["aggregate", "per_target"] = "aggregate"
    focused_question: str | None = None
    deferred_questions: list[str] = Field(default_factory=list)
    action: Literal["new_topic", "continue", "replace_scope", "accept_next_action"] = "new_topic"
    facets: list[dict[str, str]] = Field(default_factory=list)
    filter_provenance: dict[str, str] = Field(default_factory=dict)
    temporal: dict[str, Any] | None = None
    # Read-only trace populated after retrieval.  It is deliberately kept
    # outside the public response contract, but the answer model needs the
    # same normalized scope/query that vector, lexical and rerank stages used
    # in order to explain a no-evidence result without inventing a search.
    retrieval_trace: dict[str, Any] = Field(
        default_factory=dict,
        exclude=True,
    )
    available_institutions: list[dict[str, str]] = Field(
        default_factory=list,
        exclude=True,
        repr=False,
    )

    @field_validator("filter_confidence")
    @classmethod
    def validate_confidence(cls, value: dict[str, float]) -> dict[str, float]:
        for field, confidence in value.items():
            if not 0.0 <= confidence <= 1.0:
                raise ValueError(f"Confidence for {field} must be between 0 and 1")
        return value


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any]
    retrieval_score: float = 0.0
    rerank_score: float = 0.0


class Citation(BaseModel):
    chunk_id: str
    document_id: str
    title: str | None = None
    source_uri: str | None = None
    filename: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    section_path: list[str] = Field(default_factory=list)
    snippet: str | None = None
    score: float


class FinalAnswer(BaseModel):
    answerable: bool
    execution_status: Literal["ok", "timeout", "error", "truncated", "cancelled"] = "ok"
    answer: str | None = None
    missing_information: list[str] = Field(default_factory=list)
    follow_up_question: str | None = None
    clarification_options: list[str] = Field(default_factory=list)
    user_slots: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    # Evidence contract fields are optional for existing providers. The
    # orchestration layer validates them against the chunks selected for this
    # turn before exposing/persisting them.
    coverage_status: Literal[
        "complete", "partial", "no_evidence", "conflicting", "unknown"
    ] = "unknown"
    used_source_ids: list[str] = Field(default_factory=list)
    covered_facet_ids: list[str] = Field(default_factory=list)
    missing_facet_ids: list[str] = Field(default_factory=list)


class RagQueryResponse(BaseModel):
    contract_version: str = "rag-v2"
    execution_status: Literal["ok", "timeout", "error", "truncated", "cancelled"] = "ok"
    request_id: str
    session_id: str
    question_at: datetime
    answer_at: datetime
    elapsed_ms: float = Field(ge=0)
    answerable: bool
    answer: str | None = None
    follow_up_question: str | None = None
    missing_information: list[str] = Field(default_factory=list)
    clarification_options: list[str] = Field(default_factory=list)
    user_slots: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    coverage_status: Literal[
        "complete", "partial", "no_evidence", "conflicting", "unknown"
    ] = "unknown"
    used_source_ids: list[str] = Field(default_factory=list)
    covered_facet_ids: list[str] = Field(default_factory=list)
    missing_facet_ids: list[str] = Field(default_factory=list)
    next_action: dict[str, Any] | None = None
    citations: list[Citation] = Field(default_factory=list)
    intent: str | None = None
    route: Literal["rag", "direct", "clarify", "unsupported"] | None = None
    source_mode: Literal["conversation", "documents", "system_catalog"] | None = None
    filters_applied: list[MetadataFilter] = Field(default_factory=list)
    candidate_count: int = 0
    selected_count: int = 0
    retrieval_status: Literal["ok", "empty", "degraded", "error"] = "ok"
    rerank_status: Literal["ok", "skipped", "degraded", "timeout", "error"] = "ok"
    relaxation_reason: str | None = None
