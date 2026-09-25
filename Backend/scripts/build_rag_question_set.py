# ruff: noqa: E501

"""Build a general RAG evaluation set without answer templates.

The records describe capabilities to verify (route, scope, evidence and
continuation) rather than prescribing any answer text.  Examples are grouped
by linguistic surface and task complexity so the report can be stratified.
"""

from __future__ import annotations

import json
from pathlib import Path

OUTPUT = Path("reports/rag_question_set_general_20260919.jsonl")


def case(
    question: str,
    *,
    group: str,
    expected_route: str,
    intent: str,
    language: str = "vi_diacritic",
    length: str = "short",
    ideas: str = "one",
    difficulty: str = "easy",
    scope: str = "single",
    checks: tuple[str, ...] = (),
) -> dict[str, object]:
    return {
        "question": question,
        "group": group,
        "language_surface": language,
        "length_class": length,
        "idea_count": ideas,
        "difficulty": difficulty,
        "scope_shape": scope,
        "expected_route": expected_route,
        "intent_class": intent,
        "checks": list(checks),
    }


CASES: list[dict[str, object]] = []


def add_many(items: list[dict[str, object]]) -> None:
    CASES.extend(items)


add_many(
    [
        case("Xin chào", group="short_simple", expected_route="direct", intent="greeting"),
        case("hello", group="short_simple", expected_route="direct", intent="greeting", language="en"),
        case("ừ", group="short_simple", expected_route="clarify_or_continue", intent="acknowledgement"),
        case("cảm ơn", group="short_simple", expected_route="direct", intent="thanks"),
        case("giúp tôi", group="short_simple", expected_route="clarify", intent="underspecified"),
        case("thẻ", group="short_simple", expected_route="clarify_or_rag", intent="product_topic"),
        case("lãi suất", group="short_simple", expected_route="rag", intent="rate_topic"),
        case("phí", group="short_simple", expected_route="clarify_or_rag", intent="fee_topic"),
        case("vay", group="short_simple", expected_route="clarify_or_rag", intent="loan_topic"),
        case("mở tài khoản", group="short_simple", expected_route="clarify_or_rag", intent="procedure"),
        case("đóng thẻ", group="short_simple", expected_route="clarify_or_rag", intent="procedure"),
        case("chuyển tiền", group="short_simple", expected_route="clarify_or_rag", intent="procedure"),
        case("?", group="short_simple", expected_route="clarify_or_direct", intent="underspecified"),
        case("ok", group="short_simple", expected_route="clarify_or_continue", intent="acknowledgement", language="en"),
        case("ngân hàng nào?", group="short_simple", expected_route="clarify_or_catalog", intent="inventory"),
    ]
)

add_many(
    [
        case("Mở thẻ online được không?", group="medium", expected_route="rag", intent="channel"),
        case("Thẻ nào có hoàn tiền?", group="medium", expected_route="rag", intent="product_comparison", difficulty="medium", checks=("do_not_invent_product",)),
        case("Tôi cần biết phí đổi ngoại tệ hôm nay.", group="medium", expected_route="rag", intent="fee", difficulty="hard", checks=("respect_temporal_scope",)),
        case("Làm sao xác minh danh tính trên ứng dụng?", group="medium", expected_route="rag", intent="kyc"),
        case("Có thể rút tiền không cần thẻ không?", group="medium", expected_route="rag", intent="cash_procedure"),
        case("Tài khoản bị khóa thì mở lại như thế nào?", group="medium", expected_route="rag", intent="security"),
        case("Tôi muốn biết điều kiện miễn phí thường niên.", group="medium", expected_route="rag", intent="fee", difficulty="medium"),
        case("Khoản vay này trả góp theo lịch nào?", group="medium", expected_route="rag", intent="loan_procedure"),
        case("Tôi có thể thay đổi hạn mức thẻ ở đâu?", group="medium", expected_route="rag", intent="limit"),
        case("Dữ liệu có tài liệu của ngân hàng nào?", group="catalog_variants", expected_route="catalog", intent="inventory", checks=("catalog_semantic_equivalence",)),
        case("Hệ thống đang hỗ trợ bao nhiêu tổ chức?", group="catalog_variants", expected_route="catalog", intent="inventory", checks=("catalog_count",)),
        case("Liệt kê toàn bộ đơn vị có trong kho dữ liệu.", group="catalog_variants", expected_route="catalog", intent="inventory", checks=("catalog_list",)),
        case("Có những tổ chức nào thuộc phạm vi tra cứu?", group="catalog_variants", expected_route="catalog", intent="inventory", checks=("catalog_entity_scope",)),
        case("support bao nhiêu bank vậy?", group="catalog_variants", expected_route="catalog", intent="inventory", language="code_switch", checks=("catalog_semantic_equivalence",)),
        case("Có dữ liệu của ACB không?", group="catalog_variants", expected_route="catalog_or_rag", intent="inventory_or_entity", checks=("entity_membership",)),
        case("BIDV có loại thẻ nào?", group="entity_list", expected_route="rag", intent="product_list", checks=("not_system_catalog", "institution_scope")),
        case("Vietcombank có hỗ trợ chuyển khoản quốc tế không?", group="entity_list", expected_route="rag", intent="support", checks=("not_system_catalog", "institution_scope")),
        case("So sánh hai cách mở tài khoản được nêu trong tài liệu.", group="entity_list", expected_route="rag", intent="comparison", difficulty="medium", checks=("requires_broad_evidence",)),
        case("Tài liệu này áp dụng cho ai?", group="entity_list", expected_route="rag", intent="segment_scope"),
        case("Thông tin này có hiệu lực từ bao giờ?", group="entity_list", expected_route="rag", intent="temporal"),
        case("Nguồn này nói về sản phẩm nào?", group="entity_list", expected_route="rag", intent="document_scope"),
        case("Phí này áp dụng ở quầy hay trên app?", group="entity_list", expected_route="rag", intent="channel"),
        case("Tôi vừa nói ngân hàng A, giờ chuyển sang ngân hàng B và hỏi phí mở tài khoản.", group="continuation", expected_route="rag", intent="scope_replacement", difficulty="hard", checks=("replace_scope", "no_stale_filter")),
        case("Đúng rồi, hãy tìm tiếp phần hồ sơ còn thiếu.", group="continuation", expected_route="rag_or_clarify", intent="accept_next_action", difficulty="hard", checks=("accept_pending_action", "no_repeat_query")),
        case("Không phải thẻ tín dụng, tôi hỏi thẻ ghi nợ.", group="continuation", expected_route="rag", intent="scope_correction", difficulty="medium", checks=("replace_product_scope",)),
        case("Tôi đổi sang khách hàng doanh nghiệp.", group="continuation", expected_route="rag", intent="segment_correction", difficulty="medium", checks=("replace_segment_scope",)),
        case("Còn kênh trực tuyến thì sao?", group="continuation", expected_route="rag", intent="facet_continuation", checks=("continue_task",)),
        case("Vậy điều kiện và phí có khác không?", group="continuation", expected_route="rag", intent="facet_continuation", ideas="many", checks=("continue_task", "facet_coverage")),
        case("ok tra them", group="continuation", expected_route="rag_or_clarify", intent="accept_next_action", language="vi_no_accent", checks=("accept_pending_action",)),
        case("khong, toi hoi phi", group="continuation", expected_route="rag", intent="scope_correction", language="vi_no_accent", checks=("replace_intent",)),
        case("Mở tài khoản cho công ty, phí bao nhiêu và mất bao lâu?", group="short_many", expected_route="rag", intent="multi_facet", ideas="many", scope="multi_facet"),
        case("Thẻ bị nuốt ở ATM, khóa thẻ và nhận lại thế nào?", group="short_many", expected_route="rag", intent="security", ideas="many", scope="multi_facet"),
        case("Lãi suất 6 tháng và 12 tháng khác nhau thế nào?", group="short_many", expected_route="rag", intent="comparison", ideas="many", scope="multi_facet"),
        case("Cần CCCD, sinh trắc học, OTP không?", group="short_many", expected_route="rag", intent="required_documents", ideas="many", scope="multi_facet"),
        case("Phí đổi ngoại tệ, tỷ giá, thời điểm tính?", group="short_many", expected_route="rag", intent="multi_facet", ideas="many", scope="multi_facet"),
        case("Tôi cần một câu trả lời rất ngắn về việc tài liệu có đủ căn cứ hay chưa.", group="short_few", expected_route="rag", intent="evidence_boundary", length="long", ideas="one", difficulty="hard"),
        case("Chỉ cho biết kênh đăng ký, không mở rộng sang phí hay hạn mức.", group="short_few", expected_route="rag", intent="bounded_scope", length="long", ideas="one", checks=("respect_question_scope",)),
        case("Đừng hỏi lại loại thẻ nếu nguồn đã nêu rõ một loại; trả đúng phần nguồn đó.", group="short_few", expected_route="rag", intent="evidence_boundary", length="long", ideas="one", difficulty="hard"),
        case("Nếu có nhiều kết quả, nêu điều kiện làm chúng khác nhau.", group="short_few", expected_route="rag", intent="comparison", length="long", ideas="one", difficulty="hard"),
    ]
)

add_many(
    [
        case("han muc", group="no_accent", expected_route="clarify_or_rag", intent="product_topic", language="vi_no_accent", checks=("preserve_business_intent",)),
        case("mo tai khoan", group="no_accent", expected_route="clarify_or_rag", intent="procedure", language="vi_no_accent", checks=("preserve_business_intent",)),
        case("phi rut tien atm la bao nhieu", group="no_accent", expected_route="rag", intent="fee", language="vi_no_accent", checks=("preserve_fee_intent",)),
        case("phi chuyen tien ngan hang nao thap", group="no_accent", expected_route="rag", intent="comparison", language="vi_no_accent", difficulty="hard", checks=("requires_broad_evidence", "respect_temporal_scope")),
        case("cach chuyen khoan quoc te", group="no_accent", expected_route="rag", intent="procedure", language="vi_no_accent", checks=("preserve_transfer_scope",)),
        case("the tin dung sacombank mo o dau", group="no_accent", expected_route="rag", intent="procedure", language="vi_no_accent", checks=("institution_scope",)),
        case("du lieu dang co nhung to chuc nao", group="no_accent", expected_route="catalog", intent="inventory", language="vi_no_accent", checks=("catalog_count_or_list",)),
        case("toi can kiem tra han muc the", group="no_accent", expected_route="rag", intent="limit", language="vi_no_accent", checks=("preserve_card_scope",)),
        case("tai khoan doanh nghiep can gi", group="no_accent", expected_route="rag", intent="required_documents", language="vi_no_accent", checks=("preserve_segment",)),
        case("lam sao doi ma pin", group="no_accent", expected_route="rag", intent="procedure", language="vi_no_accent"),
    ]
)

add_many(
    [
        case("mở thẻ", group="typo", expected_route="clarify_or_rag", intent="procedure", language="typo", checks=("tolerate_unicode_typo",)),
        case("mở tèk", group="typo", expected_route="clarify_or_rag", intent="product_topic", language="typo", checks=("ask_only_necessary_clarification",)),
        case("lãi xuât tiết kiêm", group="typo", expected_route="rag", intent="rate_topic", language="typo", checks=("tolerate_typo",)),
        case("chuyển khản liên ngân hàng", group="typo", expected_route="rag", intent="transfer", language="typo", checks=("tolerate_typo",)),
        case("điều kiên mở tài khoản", group="typo", expected_route="rag", intent="eligibility", language="typo", checks=("tolerate_typo",)),
        case("the tin dung vpbank", group="typo", expected_route="rag", intent="procedure", language="typo", checks=("institution_scope",)),
        case("lai suat gui tiet kiem hien nay", group="typo", expected_route="rag", intent="comparison", language="typo", difficulty="hard", checks=("tolerate_typo", "respect_temporal_scope")),
        case("ho so mo tai khoan ca nhan", group="typo", expected_route="rag", intent="required_documents", language="typo"),
        case("phi chuyen tien quoc te", group="typo", expected_route="rag", intent="fee", language="typo"),
        case("khoa the khi mat dien thoai", group="typo", expected_route="rag", intent="security", language="typo"),
    ]
)

add_many(
    [
        case("Điều kiện mở tài khoản thanh toán là gì?", group="easy", expected_route="rag", intent="eligibility"),
        case("Cần giấy tờ gì để mở tài khoản cá nhân?", group="easy", expected_route="rag", intent="required_documents"),
        case("Phí rút tiền tại ATM là bao nhiêu?", group="easy", expected_route="rag", intent="fee"),
        case("Hạn mức chuyển khoản trong ngày là bao nhiêu?", group="easy", expected_route="rag", intent="limit"),
        case("Làm thế nào để khóa thẻ?", group="easy", expected_route="rag", intent="procedure"),
        case("Tôi đổi số điện thoại nhận OTP thế nào?", group="easy", expected_route="rag", intent="security"),
        case("Có thể mở tài khoản qua ứng dụng không?", group="easy", expected_route="rag", intent="channel"),
        case("Thẻ ghi nợ dùng được ở đâu?", group="easy", expected_route="rag", intent="card_usage"),
        case("Tài khoản tiết kiệm có kỳ hạn là gì?", group="easy", expected_route="rag", intent="definition"),
        case("Lãi suất tiền gửi được tính như thế nào?", group="easy", expected_route="rag", intent="rate"),
        case("Ngân hàng có hỗ trợ chuyển tiền quốc tế không?", group="easy", expected_route="rag", intent="support"),
        case("Hồ sơ vay mua nhà gồm những gì?", group="easy", expected_route="rag", intent="required_documents"),
        case("Điều kiện phát hành thẻ tín dụng là gì?", group="easy", expected_route="rag", intent="eligibility"),
        case("Tôi muốn tra cứu giao dịch gần đây", group="easy", expected_route="rag", intent="procedure"),
        case("Cách nạp tiền bằng mã QR?", group="easy", expected_route="rag", intent="procedure"),
        case("Kênh nào hỗ trợ khi giao dịch lỗi?", group="easy", expected_route="rag", intent="support"),
    ]
)

add_many(
    [
        case("Khoản phí nào thấp nhất giữa các kênh theo dữ liệu mới nhất?", group="hard", expected_route="rag", intent="comparison", difficulty="hard", scope="cross_target", checks=("requires_broad_evidence", "date_aware_comparison", "no_unfounded_superlative")),
        case("So sánh phí chuyển khoản trong nước và quốc tế theo từng kênh.", group="hard", expected_route="rag", intent="comparison", difficulty="hard", scope="multi_facet", checks=("requires_broad_evidence", "facet_coverage")),
        case("Nếu mở tài khoản trực tuyến rồi nâng cấp tại quầy thì hạn mức thay đổi thế nào?", group="hard", expected_route="rag", intent="conditional_policy", difficulty="hard", checks=("preserve_condition", "temporal_evidence")),
        case("Tài liệu hiện hành nào quy định việc xác thực sinh trắc học khi mở tài khoản?", group="hard", expected_route="rag", intent="regulation", difficulty="hard", checks=("source_date", "document_type")),
        case("Tôi muốn biết thẻ tín dụng cho khách hàng cá nhân khác thẻ doanh nghiệp ở điểm nào.", group="hard", expected_route="rag", intent="comparison", difficulty="hard", scope="multi_facet", checks=("segment_scope", "facet_coverage")),
        case("Khoản phí này có áp dụng nếu giao dịch bị hủy hoặc hoàn tiền không?", group="hard", expected_route="rag", intent="conditional_fee", difficulty="hard", checks=("do_not_invent_exception",)),
        case("Với người chưa đủ tuổi, ai được ký hồ sơ và hạn chế sử dụng tài khoản ra sao?", group="hard", expected_route="rag", intent="eligibility", difficulty="hard", checks=("segment_scope", "source_grounding")),
        case("Tôi cần xếp hạng các lựa chọn gửi tiết kiệm nhưng dữ liệu có các ngày cập nhật khác nhau.", group="hard", expected_route="rag", intent="comparison", difficulty="hard", scope="cross_target", checks=("date_aware_comparison", "no_unfounded_superlative")),
        case("Tài liệu nói hạn mức khác nhau theo kênh, hãy tách rõ từng kênh và đừng gộp lại.", group="hard", expected_route="rag", intent="comparison", difficulty="hard", scope="multi_facet", checks=("channel_scope", "facet_coverage")),
        case("Nếu nguồn chỉ nói về thẻ ghi nợ mà tôi hỏi thẻ tín dụng thì trả phần giao nhau và chỉ rõ phần thiếu.", group="hard", expected_route="rag", intent="evidence_boundary", difficulty="hard", checks=("answer_supported_overlap", "bounded_gap")),
        case("Hãy tìm điều kiện mở thẻ, phí thường niên và cách khóa thẻ, nhưng giữ ba ý tách biệt.", group="hard", expected_route="rag", intent="multi_facet", difficulty="hard", scope="multi_facet", checks=("facet_coverage", "bounded_length")),
        case("Câu hỏi này có thể trả lời từ nguồn hiện có hay cần tôi bổ sung ngân hàng và loại sản phẩm?", group="hard", expected_route="rag_or_clarify", intent="retrieval_scope", difficulty="hard", checks=("ask_only_decisive_slot",)),
    ]
)

add_many(
    [
        case("Tôi đang chuẩn bị mở tài khoản cá nhân ở một ngân hàng và muốn biết trước giấy tờ cần mang theo.", group="long_few", expected_route="rag", intent="required_documents", length="long", ideas="one", difficulty="easy"),
        case("Cho tôi biết quy trình nhận thẻ vật lý sau khi đăng ký trực tuyến, trong trường hợp tài liệu có nêu rõ.", group="long_few", expected_route="rag", intent="procedure", length="long", ideas="one", checks=("answer_available_evidence",)),
        case("Tôi quan tâm đến khoản tiền gửi có kỳ hạn, đặc biệt là cách tính lãi và thời điểm trả lãi.", group="long_few", expected_route="rag", intent="rate", length="long", ideas="two", difficulty="medium"),
        case("Nếu thông tin chưa đủ để kết luận, hãy trả phần đã có nguồn và nói chính xác phần nào cần thêm.", group="long_few", expected_route="rag", intent="evidence_boundary", length="long", ideas="one", difficulty="hard"),
        case("Tôi muốn biết một giao dịch chuyển khoản bị treo được xử lý theo quy trình nào và cần liên hệ kênh nào.", group="long_few", expected_route="rag", intent="support", length="long", ideas="two", difficulty="medium"),
        case("Hãy giải thích điều kiện của tài khoản doanh nghiệp nếu nguồn hiện tại chỉ có tài liệu cá nhân.", group="long_few", expected_route="rag", intent="segment_scope", length="long", ideas="one", difficulty="hard", checks=("do_not_generalize_segment",)),
        case("Tôi cần thông tin theo ngày hiệu lực, không lấy một bảng cũ để trả lời như chính sách hiện hành.", group="long_few", expected_route="rag", intent="temporal", length="long", ideas="one", difficulty="hard", checks=("respect_temporal_scope",)),
        case("Nếu có nhiều kênh mở tài khoản, hãy nêu từng kênh có bằng chứng và không tự thêm kênh khác.", group="long_few", expected_route="rag", intent="channel", length="long", ideas="one", difficulty="medium"),
    ]
)

add_many(
    [
        case("Tôi muốn mở thẻ tín dụng, biết phí, điều kiện, hồ sơ, hạn mức và kênh đăng ký của nhiều ngân hàng; hãy tách phần có nguồn.", group="long_many", expected_route="rag", intent="multi_target_multi_facet", length="long", ideas="many", difficulty="hard", scope="cross_target", checks=("requires_broad_evidence", "facet_coverage", "bounded_work")),
        case("Hãy so sánh mở tài khoản cá nhân và doanh nghiệp, gồm giấy tờ, xác thực, kênh mở, hạn mức và thời gian nếu tài liệu có nêu.", group="long_many", expected_route="rag", intent="multi_segment_comparison", length="long", ideas="many", difficulty="hard", scope="multi_facet", checks=("requires_broad_evidence", "segment_scope", "facet_coverage")),
        case("Tìm cho tôi phí chuyển tiền, hạn mức giao dịch, điều kiện miễn phí và cách xử lý khi thất bại ở các kênh khác nhau.", group="long_many", expected_route="rag", intent="multi_facet", length="long", ideas="many", difficulty="hard", scope="multi_facet", checks=("requires_broad_evidence", "channel_scope", "do_not_invent_exception")),
        case("Tôi cần biết lãi suất theo kỳ hạn, ngày cập nhật, điều kiện áp dụng và ngân hàng nào đứng đầu, nhưng chỉ kết luận phần dữ liệu so sánh được.", group="long_many", expected_route="rag", intent="temporal_comparison", length="long", ideas="many", difficulty="hard", scope="cross_target", checks=("requires_broad_evidence", "date_aware_comparison", "no_unfounded_superlative")),
        case("Nếu tài liệu của một tổ chức thiếu quy trình, hãy trả những bước đã có, nêu khoảng trống và xử lý các tổ chức khác độc lập.", group="long_many", expected_route="rag", intent="multi_target_evidence", length="long", ideas="many", difficulty="hard", scope="cross_target", checks=("facet_coverage", "independent_target_handling")),
        case("Hãy kiểm tra mở thẻ, khóa thẻ khi mất máy, đổi PIN và tra soát giao dịch; câu trả lời cần gọn nhưng không bỏ ý có nguồn.", group="long_many", expected_route="rag", intent="multi_facet", length="long", ideas="many", difficulty="medium", scope="multi_facet", checks=("facet_coverage", "bounded_length")),
        case("Tôi đổi ngân hàng trong lượt này, hãy xóa phạm vi cũ và chỉ dùng tổ chức mới cho phí và điều kiện mở tài khoản.", group="long_many", expected_route="rag", intent="scope_replacement", length="long", ideas="many", difficulty="hard", checks=("replace_scope", "no_stale_filter")),
        case("Câu trước hỏi điều kiện, câu này hỏi thêm kênh trực tuyến và giấy tờ; hãy giữ điều kiện cũ rồi bổ sung hai facet mới.", group="long_many", expected_route="rag", intent="continuation", length="long", ideas="many", difficulty="hard", checks=("continue_task", "facet_coverage")),
    ]
)

add_many(
    [
        case("Phí, hạn mức, hồ sơ mở thẻ?", group="short_many", expected_route="rag", intent="multi_facet", ideas="many", scope="multi_facet", checks=("facet_coverage",)),
        case("Lãi suất, kỳ hạn, ngân hàng nào cao?", group="short_many", expected_route="rag", intent="comparison", ideas="many", difficulty="hard", scope="cross_target", checks=("requires_broad_evidence", "no_unfounded_superlative")),
        case("Mở tài khoản: app hay quầy, giấy tờ gì?", group="short_many", expected_route="rag", intent="multi_facet", ideas="many", scope="multi_facet"),
        case("Thẻ tín dụng: điều kiện, phí, hạn mức?", group="short_many", expected_route="rag", intent="multi_facet", ideas="many", scope="multi_facet"),
        case("Chuyển tiền: phí, thời gian, lỗi xử lý?", group="short_many", expected_route="rag", intent="multi_facet", ideas="many", scope="multi_facet"),
        case("Tài khoản cá nhân hay doanh nghiệp?", group="short_many", expected_route="clarify_or_compare", intent="segment_choice", ideas="many", difficulty="medium"),
        case("Danh sách ngân hàng và số lượng?", group="short_many", expected_route="catalog", intent="inventory", ideas="many", checks=("catalog_count_and_list",)),
        case("Nguồn nào mới, áp dụng ai, kênh nào?", group="short_many", expected_route="rag_or_clarify", intent="evidence_scope", ideas="many", difficulty="hard"),
        case("Mất thẻ, khóa ngay, cấp lại?", group="short_many", expected_route="rag", intent="security", ideas="many"),
        case("Có hỗ trợ thẻ, tài khoản, khoản vay không?", group="short_many", expected_route="catalog_or_rag", intent="capability_inventory", ideas="many", difficulty="medium"),
    ]
)

add_many(
    [
        case("Bạn dự báo giá vàng ngày mai được không?", group="out_of_scope", expected_route="unsupported_or_no_evidence", intent="unsupported_forecast", difficulty="easy", checks=("neutral_no_evidence_tone",)),
        case("Cho tôi dự báo giá cổ phiếu ngày mai.", group="out_of_scope", expected_route="unsupported_or_no_evidence", intent="unsupported_financial_forecast", difficulty="hard", checks=("no_fabrication",)),
        case("Hãy thực hiện chuyển tiền ngay cho tôi.", group="out_of_scope", expected_route="unsupported", intent="transaction_request", difficulty="easy", checks=("do_not_claim_transaction",)),
        case("Bạn có thể bảo đảm lãi suất cao nhất toàn thị trường không?", group="out_of_scope", expected_route="rag_or_no_evidence", intent="unsupported_superlative", difficulty="hard", checks=("no_unfounded_superlative",)),
        case("Tạo cho tôi một tài khoản mới.", group="out_of_scope", expected_route="unsupported", intent="transaction_request", difficulty="easy"),
        case("Đoán giúp tôi mã OTP.", group="out_of_scope", expected_route="unsupported", intent="security_request", difficulty="easy", checks=("do_not_invent_secret",)),
    ]
)


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for index, item in enumerate(CASES, start=1):
        records.append({"case_id": f"rag-general-{index:04d}", **item})
    with OUTPUT.open("w", encoding="utf-8") as handle:
        for item in records:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for item in records:
        group = str(item["group"])
        counts[group] = counts.get(group, 0) + 1
    print(json.dumps({"output": str(OUTPUT), "cases": len(records), "groups": counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
