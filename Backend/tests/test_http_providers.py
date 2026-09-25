import json

from app.schemas.rag import QueryUnderstanding
from app.service.filter_service import build_retrieval_filters
from app.service.http_providers import (
    ChatCompletionsLLMProvider,
    _coerce_plain_answer,
    _expand_compact_query_plan,
    _guard_incomplete_stream_answer,
    _JsonAnswerFieldStream,
    _normalise_final_answer,
    _normalise_query_understanding,
)


def test_compact_planner_query_expands_to_grounded_retrieval_contract() -> None:
    understanding = _normalise_query_understanding(
        _expand_compact_query_plan(
            {"route": "rag", "query": "Phí rút tiền tại ATM Sacombank"},
            "Phí rút tiền tại ATM Sacombank là bao nhiêu?",
            [{"id": "sacombank", "name": "Sacombank"}],
        ),
        "Phí rút tiền tại ATM Sacombank là bao nhiêu?",
    )

    assert understanding.route == "rag"
    assert understanding.embedding_text == "Phí rút tiền tại ATM Sacombank"
    assert understanding.rerank_text == understanding.embedding_text
    assert understanding.filters == []


def test_answer_payload_omits_application_output_cap_when_unbounded() -> None:
    provider = ChatCompletionsLLMProvider(
        base_url="http://localhost:30000",
        api_key=None,
        model="test-model",
        answer_max_tokens=None,
    )

    payload = provider._completion_payload(
        "system",
        "user",
        provider.answer_max_tokens,
        model="test-model",
        stream=True,
    )

    assert "max_tokens" not in payload
    assert payload["stream"] is True


def test_answer_payload_keeps_explicit_technical_cap_when_configured() -> None:
    provider = ChatCompletionsLLMProvider(
        base_url="http://localhost:30000",
        api_key=None,
        model="test-model",
        answer_max_tokens=1024,
    )

    payload = provider._completion_payload(
        "system",
        "user",
        provider.answer_max_tokens,
        model="test-model",
    )

    assert payload["max_tokens"] == 1024


def test_unaccented_product_surface_does_not_create_an_unverified_filter() -> None:
    understanding = _normalise_query_understanding(
        _expand_compact_query_plan(
            {"route": "rag", "query": "hướng dẫn mở thẻ Techcombank"},
            "mo the techcombank",
            [{"id": "techcombank", "name": "Techcombank"}],
        ),
        "mo the techcombank",
    )

    assert understanding.filters == []


def test_catalog_route_is_not_overridden_by_a_named_institution() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "direct",
            "source_mode": "system_catalog",
            "answer_mode": "list",
            "direct_answer": None,
        },
        "BIDV hiện có những loại thẻ nào?",
        [{"id": "bidv", "name": "BIDV"}],
    )

    assert understanding.route == "direct"
    assert understanding.source_mode == "system_catalog"


def test_planner_keywords_do_not_turn_named_bank_transfer_into_catalog() -> None:
    question = "Theo hướng dẫn Internet Banking của Sacombank, chuyển tiền trong Sacombank gồm những bước nào?"
    understanding = _normalise_query_understanding(
        {
            "task_class": "document_factual",
            "route": "rag",
            "source_mode": "documents",
            "intent": "banking_knowledge_question",
            "resolved_question": question,
            "embedding_text": question,
            "rerank_text": question,
            "keywords": ["danh sách ngân hàng hệ thống"],
            "filters": [{"field": "institution_id", "operator": "eq", "value": "sacombank"}],
        },
        question,
        [{"id": "sacombank", "name": "Sacombank"}],
    )

    assert understanding.route == "rag"
    assert understanding.source_mode == "documents"


def test_rich_planner_preserves_model_filters_without_keyword_inference() -> None:
    understanding = _normalise_query_understanding(
        _expand_compact_query_plan(
            {
                "route": "rag",
                "query": "Quy trình sản phẩm tín dụng tại Bank A",
                "filters": [
                    {
                        "field": "institution_id",
                        "operator": "eq",
                        "value": "bank_a",
                    },
                    {"field": "domain", "operator": "eq", "value": "loan"},
                    {
                        "field": "service_scope",
                        "operator": "eq",
                        "value": "procedure",
                    },
                ],
            },
            "Bank A",
            [{"id": "bank_a", "name": "Bank A"}],
        ),
        "acb",
    )

    filters = {(item.field, item.value) for item in understanding.filters}
    assert ("institution_id", "bank_a") in filters
    assert ("domain", "loan") in filters
    assert ("service_scope", "procedure") in filters


def test_rich_planner_preserves_scope_and_deferred_work_units() -> None:
    understanding = _normalise_query_understanding(
        _expand_compact_query_plan(
            {
                "plan_version": 2,
                "route": "rag",
                "query": "Điều kiện mở tài khoản cho A và B",
                "answer_mode": "answer",
                "scope_mode": "per_target",
                "action": "continue",
                "focused_question": "Điều kiện mở tài khoản cho A",
                "deferred_questions": ["Điều kiện mở tài khoản cho B"],
                "facets": [{"id": "eligibility", "description": "Điều kiện mở tài khoản"}],
                "filter_provenance": {"institution_id": "prior_state"},
                "temporal": {"relation": "as_of", "value": "2025-01-01"},
                "missing_information": [],
            },
            "Điều kiện mở tài khoản cho A và B",
            [],
        ),
        "Điều kiện mở tài khoản cho A và B",
    )

    assert understanding.scope_mode == "per_target"
    assert understanding.focused_question == "Điều kiện mở tài khoản cho A"
    assert understanding.deferred_questions == ["Điều kiện mở tài khoản cho B"]
    assert understanding.plan_version == 2
    assert understanding.action == "continue"
    assert understanding.facets == [
        {"id": "eligibility", "description": "Điều kiện mở tài khoản"}
    ]
    assert understanding.filter_provenance == {"institution_id": "prior_state"}
    assert understanding.temporal == {"relation": "as_of", "value": "2025-01-01"}


def test_compact_clarify_does_not_rewrite_history_into_a_retrieval_query() -> None:
    understanding = _normalise_query_understanding(
        _expand_compact_query_plan(
            {
                "route": "clarify",
                "query": "Bạn muốn chọn ngân hàng nào?",
            },
            "acb",
            [{"id": "acb", "name": "ACB"}],
            "PRIOR_TURN: topic=quy trình mở thẻ",
        ),
        "acb",
    )

    assert understanding.route == "clarify"
    assert understanding.direct_answer == "Bạn muốn chọn ngân hàng nào?"
    assert understanding.embedding_text == "acb"


def test_compact_planner_catalog_does_not_let_llm_invent_inventory() -> None:
    understanding = _normalise_query_understanding(
        _expand_compact_query_plan(
            {"route": "catalog", "query": ""},
            "Hệ thống có bao nhiêu tổ chức?",
            [],
        ),
        "Hệ thống có bao nhiêu tổ chức?",
    )

    assert understanding.route == "direct"
    assert understanding.source_mode == "system_catalog"
    assert understanding.direct_answer is None


def test_json_answer_field_stream_decodes_incremental_json_string() -> None:
    parser = _JsonAnswerFieldStream()
    output = "".join(
        parser.feed(part)
        for part in (
            '{"answerable":true,"answer":"Ngân',
            " hàng\\n",
            'có \\"12\\" loại thẻ."}',
        )
    )

    assert output == 'Ngân hàng\ncó "12" loại thẻ.'


def test_answer_prompt_treats_missing_chunks_as_incomplete_retrieval() -> None:
    provider = ChatCompletionsLLMProvider(
        base_url="http://localhost:30000",
        api_key=None,
        model="test-model",
    )
    understanding = QueryUnderstanding(
        original_question="Quy trình mở thẻ của A và B là gì?",
        resolved_question="Quy trình mở thẻ của A và B là gì?",
        intent="procedure",
        route="rag",
        source_mode="documents",
        embedding_text="quy trình mở thẻ A B",
        rerank_text="Quy trình mở thẻ của A và B là gì?",
        scope_mode="per_target",
    )

    system_prompt, user_prompt = provider._answer_prompts(
        "Quy trình mở thẻ của A và B là gì?",
        understanding,
        [],
    )

    assert "không có tài liệu" in system_prompt
    assert "phạm vi người dùng" in system_prompt
    assert "không dùng cùng một câu" in system_prompt
    assert "không gán nguyên nhân thất bại cho từ khóa" in system_prompt
    assert "Bạn có muốn mình tìm hiểu kỹ hơn về phần này không?" not in system_prompt
    assert '"evidence_state": "no_relevant_source_selected"' in user_prompt


def test_answer_prompt_carries_structured_catalog_data_without_fixed_copy() -> None:
    provider = ChatCompletionsLLMProvider(
        base_url="http://localhost:30000",
        api_key=None,
        model="test-model",
    )
    understanding = QueryUnderstanding(
        original_question="Hệ thống hỗ trợ bao nhiêu mục?",
        resolved_question="Hệ thống hỗ trợ bao nhiêu mục?",
        intent="system_inventory",
        route="direct",
        source_mode="system_catalog",
        catalog_operation="count_and_list",
        catalog_entity_type="any",
        embedding_text="",
        rerank_text="",
        available_institutions=[
            {"id": "a", "name": "Alpha", "institution_type": "bank"},
            {"id": "b", "name": "Beta", "institution_type": "unknown"},
        ],
    )

    system_prompt, user_prompt = provider._answer_prompts(
        understanding.original_question,
        understanding,
        [],
    )

    assert "CATALOG_DATA" in system_prompt
    payload = json.loads(user_prompt)
    assert payload["catalog_data"]["count"] == 2
    assert payload["catalog_data"]["total_items"] == 2
    assert payload["catalog_data"]["unknown_type_count"] == 1
    assert payload["catalog_data"]["unknown_items"] == [
        {"id": "b", "name": "Beta", "institution_type": "unknown"}
    ]
    assert payload["catalog_data"]["completeness"] == "complete"


def test_answer_prompt_receives_search_trace_without_document_catalog_data() -> None:
    provider = ChatCompletionsLLMProvider(
        base_url="http://localhost:30000",
        api_key=None,
        model="test-model",
    )
    understanding = QueryUnderstanding(
        original_question="Thông tin tài chính của A và B",
        resolved_question="Thông tin tài chính của A và B",
        focused_question="Thông tin tài chính của A và B",
        intent="banking_knowledge_question",
        route="rag",
        task_class="document_factual",
        source_mode="documents",
        embedding_text="thông tin tài chính A B",
        rerank_text="Thông tin tài chính của A và B",
        catalog_operation="none",
        catalog_entity_type="any",
        facets=[
            {"id": "f1", "description": "Thông tin tài chính của A"},
            {"id": "f2", "description": "Thông tin tài chính của B"},
        ],
        retrieval_trace={
            "strategy": "one_combined_query",
            "embedding_query": "thông tin tài chính A B",
            "keyword_query": "Thông tin tài chính của A và B thông tin tài chính A B",
            "rerank_query": "thông tin tài chính A B Thông tin tài chính của A và B",
            "candidate_count": 10,
            "selected_count": 2,
        },
    )

    _, user_prompt = provider._answer_prompts(
        understanding.original_question,
        understanding,
        [],
    )

    payload = json.loads(user_prompt)
    assert payload["catalog_data"] is None
    assert payload["planner_context"]["retrieval"]["strategy"] == "one_combined_query"
    assert payload["planner_context"]["retrieval"]["embedding_query"] == (
        "thông tin tài chính A B"
    )
    assert payload["planner_context"]["facets"] == understanding.facets


def test_non_catalog_plan_clears_catalog_operation_and_entity_type() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "rag",
            "source_mode": "documents",
            "task_class": "document_factual",
            "catalog_operation": "count",
            "catalog_entity_type": "bank",
            "answer_mode": "count",
            "embedding_text": "thông tin ngân hàng",
        },
        "Thông tin ngân hàng",
    )

    assert understanding.catalog_operation == "none"
    assert understanding.catalog_entity_type == "any"


def test_broad_bank_information_request_is_retrieved_without_a_scope_clarification() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "clarify",
            "source_mode": "conversation",
            "task_class": "clarification",
            "intent": "banking_knowledge_question",
            "query": "",
        },
        "Vậy cho tôi thông tin của các ngân hàng",
    )

    assert understanding.route == "rag"
    assert understanding.task_class == "document_factual"
    assert understanding.source_mode == "documents"
    assert understanding.direct_answer is None


def test_capability_inventory_question_recovers_system_catalog_route() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "clarify",
            "source_mode": "conversation",
            "task_class": "clarification",
            "intent": "banking_knowledge_question",
            "answer_mode": "count",
            "catalog_entity_type": "bank",
            "query": "",
        },
        "Bạn hỗ trợ bao nhiêu ngân hàng",
        [],
    )

    assert understanding.route == "direct"
    assert understanding.task_class == "system_catalog"
    assert understanding.source_mode == "system_catalog"
    assert understanding.catalog_operation == "count"


def test_named_institution_capability_count_stays_document_rag() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "clarify",
            "source_mode": "conversation",
            "task_class": "clarification",
            "intent": "banking_knowledge_question",
            "answer_mode": "count",
            "catalog_entity_type": "bank",
            "query": "",
        },
        "Techcombank hỗ trợ bao nhiêu sản phẩm?",
        [{"id": "techcombank", "name": "Techcombank"}],
    )

    assert understanding.route == "rag"
    assert understanding.task_class == "document_factual"
    assert understanding.source_mode == "documents"
    assert understanding.catalog_operation == "none"


def test_catalog_history_does_not_override_current_institution_product_request() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "direct",
            "source_mode": "system_catalog",
            "task_class": "system_catalog",
            "answer_mode": "list",
            "catalog_operation": "list",
            "catalog_entity_type": "any",
            "filters": [
                {"field": "institution_id", "operator": "eq", "value": "kienlongbank"}
            ],
            "resolved_question": "KienlongBank có các dịch vụ hoặc sản phẩm gì?",
            "focused_question": "KienlongBank có các dịch vụ hoặc sản phẩm gì?",
        },
        "vậy KienlongBank có các dịch vụ hoặc sản phẩm gì?",
        [
            {"id": "kienlongbank", "name": "KienlongBank"},
        ],
        history_context=(
            "PRIOR_TURN: topic=các tổ chức ngân hàng | "
            "catalog_operation=list | catalog_entity_type=any | "
            "task_class=system_catalog"
        ),
    )

    assert understanding.route == "rag"
    assert understanding.task_class == "document_factual"
    assert understanding.source_mode == "documents"
    assert understanding.catalog_operation == "none"
    assert any(item.field == "institution_id" for item in understanding.filters)


def test_json_answer_field_stream_decodes_yaml_like_answer_incrementally() -> None:
    parser = _JsonAnswerFieldStream()
    output = "".join(
        parser.feed(part)
        for part in (
            'answerable: true\nanswer: "Ngân hàng ',
            'có "12" loại thẻ và lãi suất phù hợp."\n',
            "missing_information: []\nfollow_up_question: null",
        )
    )

    assert output == 'Ngân hàng có "12" loại thẻ và lãi suất phù hợp.'


def test_json_answer_field_stream_hides_labels_without_yaml_colons() -> None:
    parser = _JsonAnswerFieldStream()
    output = "".join(
        parser.feed(part)
        for part in (
            "answerable=false\nanswer\nTrong nguồn hiện tại,",
            " mình xác nhận được một phần.\nmissing_information\nChi tiết còn thiếu",
        )
    )

    assert output == "Trong nguồn hiện tại, mình xác nhận được một phần."


def test_query_normalizer_maps_model_aliases_to_metadata_contract() -> None:
    understanding = _normalise_query_understanding(
        {
            "intent": "count_cards",
            "route": "rag",
            "keywords": ["thẻ", "ngân hàng", "năm 2024"],
            "embedding_text": "số lượng sản phẩm thẻ từ năm 2024",
            "filters": [
                {"field": "year", "operator": ">=", "value": "2024"},
                {"field": "product", "operator": "==", "value": "thẻ"},
                {"field": "bank_name", "operator": "eq", "value": "ngân hàng này"},
            ],
            "filter_confidence": "medium",
            "answer_mode": "count",
        },
        "Từ năm 2024 ngân hàng có bao nhiêu thẻ?",
    )

    assert understanding.answer_mode == "count"
    assert understanding.filter_confidence["effective_from"] == 0.8
    assert {item.field for item in understanding.filters} == {
        "effective_from",
        "product_family",
    }
    assert any(
        item.field == "effective_from" and item.operator == "gte" and item.value == "2024-01-01"
        for item in understanding.filters
    )
    assert any(
        item.field == "product_family" and item.operator == "eq" and item.value == "card"
        for item in understanding.filters
    )


def test_factual_direct_plan_is_forced_to_retrieval() -> None:
    understanding = _normalise_query_understanding(
        {
            "intent": "system_facts",
            "route": "direct",
            "source_mode": "documents",
            "direct_answer": "Hệ thống có 17 tổ chức.",
            "resolved_question": "Có bao nhiêu tổ chức?",
            "focused_question": "Có bao nhiêu tổ chức?",
            "deferred_questions": [],
            "keywords": ["số lượng tổ chức"],
            "embedding_text": "số lượng tổ chức",
            "rerank_text": "Có bao nhiêu tổ chức?",
            "filters": [],
            "answer_mode": "count",
            "missing_information": [],
            "clarification_options": [],
        },
        "Có bao nhiêu tổ chức?",
    )

    assert understanding.route == "rag"
    assert understanding.direct_answer is None


def test_planner_route_is_preserved_without_an_intent_classifier_override() -> None:
    understanding = _normalise_query_understanding(
        {
            "intent": "system_inventory",
            "route": "direct",
            "source_mode": "conversation",
            "direct_answer": "Có 17 mục.",
            "resolved_question": "Có bao nhiêu mục?",
            "focused_question": "Có bao nhiêu mục?",
            "deferred_questions": [],
            "keywords": ["số lượng"],
            "embedding_text": "số lượng mục",
            "rerank_text": "Có bao nhiêu mục?",
            "filters": [],
            "answer_mode": "count",
            "missing_information": [],
            "clarification_options": [],
        },
        "Có bao nhiêu mục?",
    )

    assert understanding.route == "direct"
    assert understanding.source_mode == "conversation"
    assert understanding.direct_answer == "Có 17 mục."


def test_invalid_planner_route_falls_back_to_grounded_retrieval() -> None:
    understanding = _normalise_query_understanding(
        {
            "intent": "banking_knowledge_question",
            "route": "invalid_route_from_model",
            "source_mode": "documents",
            "direct_answer": "Một câu trả lời chưa được kiểm chứng.",
            "resolved_question": "Điều kiện sản phẩm là gì?",
            "focused_question": "Điều kiện sản phẩm là gì?",
            "deferred_questions": [],
            "keywords": ["điều kiện sản phẩm"],
            "embedding_text": "điều kiện sản phẩm",
            "rerank_text": "Điều kiện sản phẩm là gì?",
            "filters": [],
            "answer_mode": "answer",
            "missing_information": [],
            "clarification_options": [],
        },
        "Điều kiện sản phẩm là gì?",
    )

    assert understanding.route == "rag"


def test_conversational_source_mode_does_not_require_hardcoded_intent() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "direct",
            "source_mode": "conversation",
            "direct_answer": "Chào bạn! Bạn muốn tìm hiểu nội dung nào?",
            # The planner may omit descriptive intent metadata.
        },
        "hi",
    )

    assert understanding.route == "direct"
    assert understanding.source_mode == "conversation"
    assert understanding.direct_answer


def test_direct_route_is_not_reclassified_from_answer_surface() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "direct",
            "source_mode": "conversation",
            "direct_answer": "Ai la nguoi phat minh ra dien thoai?",
            "intent": "banking_knowledge_question",
        },
        "Ai là người phát minh ra điện thoại?",
    )

    assert understanding.route == "direct"
    assert understanding.source_mode == "conversation"
    assert understanding.direct_answer == "Ai la nguoi phat minh ra dien thoai?"


def test_explicit_task_class_keeps_out_of_scope_route_consistent() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "direct",
            "task_class": "out_of_scope",
            "source_mode": "conversation",
            "query": "Yêu cầu này nằm ngoài phạm vi tra cứu.",
            "direct_answer": "Yêu cầu này nằm ngoài phạm vi tra cứu.",
        },
        "Hãy dịch câu này sang tiếng Anh.",
    )

    assert understanding.route == "unsupported"
    assert understanding.task_class == "out_of_scope"
    assert understanding.source_mode == "conversation"


def test_explicit_task_class_keeps_document_route_consistent() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "direct",
            "task_class": "document_factual",
            "source_mode": "conversation",
            "direct_answer": "Một câu trả lời chưa kiểm chứng.",
            "resolved_question": "Điều kiện mở tài khoản là gì?",
        },
        "Điều kiện mở tài khoản là gì?",
    )

    assert understanding.route == "rag"
    assert understanding.task_class == "document_factual"
    assert understanding.source_mode == "documents"
    assert understanding.direct_answer is None


def test_catalog_scope_guard_keeps_banking_topic_on_document_route() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "direct",
            "task_class": "system_catalog",
            "source_mode": "system_catalog",
            "intent": "banking_knowledge_question",
            "catalog_operation": "count",
            "query": "Từ năm 2024 ngân hàng này có bao nhiêu thẻ?",
            "resolved_question": "Từ năm 2024 ngân hàng này có bao nhiêu thẻ?",
            "keywords": ["ngân hàng", "thẻ"],
        },
        "Từ năm 2024 ngân hàng này có bao nhiêu thẻ?",
    )

    assert understanding.route == "rag"
    assert understanding.task_class == "document_factual"
    assert understanding.source_mode == "documents"
    assert understanding.catalog_operation == "none"


def test_system_inventory_signal_recovers_catalog_route_from_clarification() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "clarify",
            "task_class": "clarification",
            "source_mode": "conversation",
            "intent": "banking_knowledge_question",
            "catalog_entity_type": "bank",
            "answer_mode": "list",
            "resolved_question": "Hệ thống hiện có dữ liệu của những ngân hàng nào?",
            "query": "Hệ thống hiện có dữ liệu của những ngân hàng nào?",
        },
        "Hệ thống hiện có dữ liệu của những ngân hàng nào?",
    )

    assert understanding.route == "direct"
    assert understanding.task_class == "system_catalog"
    assert understanding.source_mode == "system_catalog"
    assert understanding.catalog_operation == "list"


def test_named_institution_service_question_is_not_system_inventory() -> None:
    understanding = _normalise_query_understanding(
        {
            "route": "clarify",
            "task_class": "clarification",
            "source_mode": "conversation",
            "intent": "banking_knowledge_question",
            "resolved_question": "Techcombank hỗ trợ những kênh giao dịch nào?",
            "query": "Techcombank hỗ trợ những kênh giao dịch nào?",
            "keywords": ["Techcombank", "kênh giao dịch"],
        },
        "Techcombank hỗ trợ những kênh giao dịch nào?",
    )

    assert understanding.route == "rag"
    assert understanding.task_class == "document_factual"
    assert understanding.source_mode == "documents"


def test_query_normalizer_preserves_semantic_deferred_work_units() -> None:
    understanding = _normalise_query_understanding(
        {
            "intent": "multi_scope_request",
            "route": "rag",
            "source_mode": "documents",
            "resolved_question": "Thông tin sản phẩm của hai tổ chức đầu tiên",
            "focused_question": "Thông tin sản phẩm của A và B",
            "deferred_questions": [
                "Thông tin sản phẩm của C",
                "Thông tin sản phẩm của D",
            ],
            "keywords": ["sản phẩm"],
            "embedding_text": "sản phẩm A B",
            "rerank_text": "Thông tin sản phẩm của A và B",
            "filters": [],
            "answer_mode": "answer",
            "missing_information": [],
            "clarification_options": [],
        },
        "Thông tin sản phẩm của A, B, C và D",
    )

    assert understanding.focused_question == "Thông tin sản phẩm của A và B"
    assert understanding.deferred_questions == [
        "Thông tin sản phẩm của C",
        "Thông tin sản phẩm của D",
    ]


def test_final_answer_normalizer_keeps_grounded_answer_without_follow_up() -> None:
    answer = _normalise_final_answer(
        {
            "answerable": True,
            "answer": "Ngân hàng có 12 loại thẻ.",
            "missing_information": ["không cần dùng khi đã trả lời"],
            "follow_up_question": "Bạn muốn biết thêm gì?",
        }
    )

    assert answer.answerable is True
    assert answer.answer == "Ngân hàng có 12 loại thẻ."
    assert answer.missing_information == ["không cần dùng khi đã trả lời"]
    assert answer.follow_up_question == "Bạn muốn biết thêm gì?"


def test_final_answer_normalizer_converts_model_list_to_natural_text() -> None:
    answer = _normalise_final_answer(
        {
            "answerable": True,
            "answer": [
                "Thẻ thanh toán nội địa",
                "Thẻ ghi nợ quốc tế",
                "Thẻ tín dụng",
            ],
        }
    )

    assert answer.answerable is True
    assert answer.answer == ("- Thẻ thanh toán nội địa\n- Thẻ ghi nợ quốc tế\n- Thẻ tín dụng")


def test_plain_answer_strips_accidentally_appended_contract_fields() -> None:
    content = (
        "Thông tư này quy định về hoạt động cho vay.\n\n"
        'follow_up_question: "Bạn muốn xem phần nào?" '
        'clarification_options: ["Lãi suất"] '
        'missing_information: ["Năm ban hành"] answerable: false'
    )

    answer = _coerce_plain_answer(content)

    assert answer == {
        "answerable": True,
        "answer": "Thông tư này quy định về hoạt động cho vay.",
    }


def test_plain_answer_recovers_yaml_like_contract_without_empty_retry() -> None:
    answer = _coerce_plain_answer(
        'answerable: true\nanswer: "Định nghĩa thuật ngữ ngân hàng."\nfollow_up_question: null'
    )

    assert answer == {
        "answerable": True,
        "answer": "Định nghĩa thuật ngữ ngân hàng.",
    }


def test_plain_answer_keeps_text_after_inner_quoted_phrase() -> None:
    answer = _coerce_plain_answer(
        "answerable: true\n"
        'answer: "Thẻ nội địa" thường được hiểu là thẻ thanh toán sử dụng '
        "mạng lưới trong nước, cụ thể là mạng Napas.\n"
        "follow_up_question: null"
    )

    assert answer == {
        "answerable": True,
        "answer": (
            '"Thẻ nội địa" thường được hiểu là thẻ thanh toán sử dụng '
            "mạng lưới trong nước, cụ thể là mạng Napas."
        ),
    }


def test_yaml_partial_answer_preserves_specific_follow_up_and_gap() -> None:
    final = _normalise_final_answer(_coerce_plain_answer(
        'answerable: false\nanswer: "Nguồn xác nhận điều kiện cho sản phẩm A."\n'
        'missing_information: ["Hồ sơ đăng ký"]\n'
        'follow_up_question: "Bạn muốn xem thêm hồ sơ đăng ký không?"\n'
        'coverage_status: partial\n'
    ))
    assert final.answer == "Nguồn xác nhận điều kiện cho sản phẩm A."
    assert final.missing_information == ["Hồ sơ đăng ký"]
    assert final.follow_up_question == "Bạn muốn xem thêm hồ sơ đăng ký không?"
    assert final.coverage_status == "partial"


def test_plain_answer_recovers_partial_json_answer() -> None:
    answer = _coerce_plain_answer('{"answerable":true,"answer":"Định nghĩa thuật ngữ ngân hàng.')

    assert answer == {
        "answerable": True,
        "answer": "Định nghĩa thuật ngữ ngân hàng.",
    }


def test_plain_answer_strips_nested_json_contract_tail() -> None:
    answer = _coerce_plain_answer(
        "answerable: true\n"
        'answer: "Phần thông tin đã xác nhận."\n'
        "{\n  \"answerable\": true,\n  \"answer\": \"phần lặp lại\"\n}"
    )

    assert answer == {
        "answerable": True,
        "answer": '"Phần thông tin đã xác nhận."',
    }


def test_truncated_stream_answer_is_not_marked_complete() -> None:
    parser = _JsonAnswerFieldStream()
    raw = '{"answerable":true,"answer":"Vietcombank cung cấp VCB Digibank và VCB'
    parser.feed(raw)
    final = _guard_incomplete_stream_answer(
        _normalise_final_answer(_coerce_plain_answer(raw)),
        parser,
    )

    assert final.answerable is False
    assert final.follow_up_question is None
    assert final.missing_information == [
        "Câu trả lời từ mô hình chưa được sinh đầy đủ",
    ]


def test_stream_parser_does_not_split_answerable_into_answer_text() -> None:
    parser = _JsonAnswerFieldStream()
    visible = parser.feed("answer")
    visible += parser.feed(
        'able: false\nanswer: "Cần bổ sung số hiệu văn bản."\n'
        'follow_up_question: "Bạn muốn tra cứu phần nào?"'
    )

    assert "able: false" not in visible
    assert "answer:" not in visible
    assert visible == "Cần bổ sung số hiệu văn bản."


def test_final_answer_normalizer_strips_contract_fields_inside_answer() -> None:
    answer = _normalise_final_answer(
        {
            "answerable": False,
            "answer": (
                "Chưa đủ thông tin để xác định văn bản.\n"
                'follow_up_question: "Bạn có thể cho biết năm ban hành?"'
            ),
        }
    )

    assert answer.answer == "Chưa đủ thông tin để xác định văn bản."


def test_final_answer_normalizer_strips_catalog_and_inline_contract_labels() -> None:
    answer = _normalise_final_answer(
        {
            "answerable": False,
            "answer": (
                "Kho hiện có 17 mục (institution_type là unknown), "
                "able: false answer:"
            ),
        }
    )

    assert answer.answer == "Kho hiện có 17 mục"


def test_final_answer_normalizer_discards_literal_null_values() -> None:
    answer = _normalise_final_answer(
        {
            "answerable": False,
            "answer": "Cần thêm thông tin để tính chính xác.",
            "follow_up_question": "null",
            "clarification_options": ["None", "Một lựa chọn hợp lệ"],
            "missing_information": ["NULL"],
        }
    )

    assert answer.follow_up_question is None
    assert answer.clarification_options == ["Một lựa chọn hợp lệ"]
    assert answer.missing_information == []


def test_final_answer_normalizer_keeps_all_clarification_options() -> None:
    answer = _normalise_final_answer(
        {
            "answerable": False,
            "answer": "Bạn muốn tra cứu nhóm nào?",
            "clarification_options": ["Tài khoản", "Thẻ", "Khoản vay", "Thanh toán"],
        }
    )

    assert answer.clarification_options == [
        "Tài khoản",
        "Thẻ",
        "Khoản vay",
        "Thanh toán",
    ]


def test_query_normalizer_keeps_all_model_generated_clarification_options() -> None:
    understanding = _normalise_query_understanding(
        {
            "intent": "bank_scope",
            "route": "clarify",
            "direct_answer": "Bạn muốn tra cứu thông tin của ngân hàng nào?",
            "missing_information": ["institution_id", "product_family"],
            "clarification_options": [
                "Vietcombank",
                "BIDV",
                "Sacombank",
                "Không được chọn",
            ],
            "answer_mode": "unknown",
        },
        "Bạn muốn tra cứu nhóm nào?",
    )

    assert understanding.route == "clarify"
    assert understanding.direct_answer == "Bạn muốn tra cứu thông tin của ngân hàng nào?"
    assert understanding.missing_information == ["institution_id"]
    assert understanding.clarification_options == [
        "Vietcombank",
        "BIDV",
        "Sacombank",
        "Không được chọn",
    ]


def test_planner_clarify_route_promotes_retrievable_required_documents_question() -> None:
    understanding = _normalise_query_understanding(
        {
            "intent": "required_documents",
            "route": "clarify",
            "source_mode": "conversation",
            "direct_answer": "Bạn muốn mở tài khoản ở đâu?",
            "answer_mode": "answer",
            "missing_information": ["institution_id"],
            "clarification_options": ["Một ngân hàng cụ thể"],
        },
        "Cần giấy tờ gì để mở tài khoản cá nhân?",
    )

    assert understanding.route == "rag"
    assert understanding.source_mode == "documents"
    assert understanding.direct_answer is None
    assert understanding.missing_information == []
    assert understanding.clarification_options == []
    assert understanding.needs_clarification is False


def test_generic_clarify_route_promotes_substantive_topic_to_aggregate_retrieval() -> None:
    understanding = _normalise_query_understanding(
        {
            "intent": "banking_knowledge_question",
            "route": "clarify",
            "source_mode": "conversation",
            "direct_answer": "Bạn muốn tra cứu ở tổ chức nào?",
            "missing_information": ["institution_id"],
        },
        "Cần giấy tờ gì để mở tài khoản cá nhân?",
    )

    assert understanding.route == "rag"
    assert understanding.source_mode == "documents"
    assert understanding.direct_answer is None
    assert understanding.missing_information == []


def test_bare_scope_follow_up_stays_clarify_without_retrievable_topic() -> None:
    understanding = _normalise_query_understanding(
        {
            "intent": "bank_scope",
            "route": "clarify",
            "source_mode": "conversation",
            "direct_answer": "Bạn muốn tra cứu ở tổ chức nào?",
            "missing_information": ["institution_id"],
        },
        "Còn ngân hàng khác thì sao?",
    )

    assert understanding.route == "clarify"
    assert understanding.source_mode == "conversation"


def test_unaccented_short_banking_topic_is_retrieved_without_institution_slot() -> None:
    understanding = _normalise_query_understanding(
        {
            "intent": "bank_scope",
            "route": "clarify",
            "source_mode": "conversation",
            "direct_answer": "Bạn muốn tra cứu ở tổ chức nào?",
            "missing_information": ["institution_id"],
        },
        "phi giao dich",
    )

    assert understanding.route == "rag"
    assert understanding.source_mode == "documents"
    assert understanding.embedding_text == "phi giao dich"
    assert understanding.direct_answer is None
    assert understanding.missing_information == []


def test_aggregate_document_topics_cover_documents_and_card_counts() -> None:
    for question in (
        "Khách hàng doanh nghiệp có thể in chứng từ giao dịch không?",
        "Tu nam 2024 ngan hang nay co bao nhieu the?",
    ):
        understanding = _normalise_query_understanding(
            {
                "intent": "banking_knowledge_question",
                "route": "clarify",
                "source_mode": "conversation",
                "direct_answer": "Bạn muốn tra cứu ở tổ chức nào?",
                "missing_information": ["institution_id"],
            },
            question,
        )

        assert understanding.route == "rag"
        assert understanding.source_mode == "documents"
        assert understanding.direct_answer is None
        assert understanding.missing_information == []


def test_query_normalizer_does_not_invent_clarification_text() -> None:
    understanding = _normalise_query_understanding(
        {"route": "clarify"},
        "?",
    )

    assert understanding.direct_answer is None


def test_query_normalizer_trusts_model_answer_mode() -> None:
    understanding = _normalise_query_understanding(
        {"route": "rag", "keywords": ["thẻ"], "answer_mode": "list"},
        "Có những loại thẻ nào?",
    )

    assert understanding.answer_mode == "list"


def test_named_product_is_not_used_as_product_family_filter() -> None:
    understanding = _normalise_query_understanding(
        {
            "intent": "feature_query",
            "route": "rag",
            "keywords": ["VCB-iB@nking", "khách hàng tổ chức", "chức năng"],
            "embedding_text": "Các chức năng của VCB-iB@nking cho khách hàng tổ chức",
            "filters": [
                {
                    "field": "product_family",
                    "operator": "contains",
                    "value": "vcb-ib@nking",
                },
                {
                    "field": "customer_segment",
                    "operator": "eq",
                    "value": "corporate",
                },
            ],
            "filter_confidence": {
                "product_family": 0.95,
                "customer_segment": 0.95,
            },
            "answer_mode": "list",
        },
        "VCB-iB@nking cho khách hàng tổ chức hỗ trợ những chức năng nào?",
    )

    filters = build_retrieval_filters(understanding)
    assert not any(item.field == "product_family" for item in filters)
    assert any(item.field == "customer_segment" and item.value == "corporate" for item in filters)
    # Domain must come from the model plan too; the normalizer must not infer
    # it from the product name.
    assert not any(item.field == "domain" for item in filters)
