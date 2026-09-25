"""Build a grounded ~1k banking procedure/regulation question set from v6 chunks.

The generator never invents a product or institution: each question carries
the source chunk/document and a short evidence excerpt for audit/judging.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

KINDS = {"procedure", "legal_provision", "fee_table", "rate_table", "form_section", "faq_pair", "table"}
TEMPLATES = {
    "procedure": [
        "Quy trình thực hiện nội dung trong tài liệu này gồm những bước nào?",
        "Hướng dẫn này yêu cầu khách hàng bắt đầu từ đâu và hoàn tất giao dịch như thế nào?",
        "Muốn thực hiện dịch vụ được nêu trong tài liệu, tôi cần thao tác theo thứ tự nào?",
        "Trong quy trình này cần nhập, kiểm tra hoặc xác nhận những thông tin gì?",
        "Nếu muốn làm thủ tục này trên kênh được hướng dẫn, tôi cần chuẩn bị và thực hiện ra sao?",
        "Tài liệu hướng dẫn xử lý trường hợp này như thế nào?",
    ],
    "legal_provision": [
        "Quy định này áp dụng cho đối tượng hoặc trường hợp nào?",
        "Theo quy định trong tài liệu, khách hàng hoặc tổ chức phải thực hiện những nghĩa vụ gì?",
        "Điều kiện và giới hạn được nêu trong quy định này là gì?",
        "Quy định này yêu cầu hồ sơ, thông tin hoặc bước kiểm tra nào?",
        "Nếu không đáp ứng điều kiện trong quy định thì cần xử lý như thế nào?",
        "Nội dung chính của điều khoản này là gì và áp dụng trong phạm vi nào?",
    ],
    "fee_table": [
        "Biểu phí trong tài liệu quy định những khoản phí nào?",
        "Khoản phí này áp dụng cho giao dịch hoặc đối tượng nào?",
        "Mức phí và điều kiện tính phí được nêu như thế nào?",
        "Có trường hợp miễn, giảm hoặc không thu phí nào trong tài liệu không?",
        "Khách hàng cần lưu ý gì về phí khi thực hiện dịch vụ này?",
    ],
    "rate_table": [
        "Bảng lãi suất trong tài liệu áp dụng cho sản phẩm hoặc kỳ hạn nào?",
        "Lãi suất được phân loại theo những điều kiện nào?",
        "Tài liệu nêu cách áp dụng hoặc tính lãi như thế nào?",
        "Có sự khác nhau về lãi suất giữa các nhóm hoặc kỳ hạn không?",
        "Thời điểm hoặc điều kiện hiệu lực của mức lãi suất này là gì?",
    ],
    "form_section": [
        "Biểu mẫu hoặc hồ sơ này yêu cầu điền những thông tin nào?",
        "Để hoàn tất thủ tục, khách hàng cần chuẩn bị giấy tờ gì theo tài liệu?",
        "Các trường thông tin trong biểu mẫu được sử dụng cho bước nào?",
        "Có yêu cầu ký, xác nhận hoặc kiểm tra thông tin nào không?",
    ],
    "faq_pair": [
        "Theo tài liệu, câu trả lời cho vấn đề này là gì?",
        "Khách hàng thường cần biết điều kiện hoặc cách xử lý nào trong nội dung này?",
        "Hướng dẫn trong tài liệu giải đáp vấn đề này ra sao?",
    ],
    "table": [
        "Bảng thông tin này liệt kê những lựa chọn hoặc điều kiện nào?",
        "Các mục trong bảng khác nhau ở điểm nào?",
        "Tài liệu hướng dẫn đọc hoặc áp dụng bảng này như thế nào?",
    ],
}

def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", type=Path, default=Path("data/banking_full_v6/chunks.jsonl"))
    p.add_argument("--output", type=Path, default=Path("reports/banking_procedure_questions_1000.jsonl"))
    p.add_argument("--target", type=int, default=1000)
    args = p.parse_args()
    rows = []
    for line in args.chunks.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        x = json.loads(line); kind = x.get("chunk_kind")
        text = clean(x.get("content") or x.get("embedding_text") or "")
        if kind not in KINDS or len(text) < 100: continue
        # Keep the evidence compact but sufficient for audit and judge context.
        rows.append((x, text[:1800]))
    rows.sort(key=lambda pair: (pair[0].get("review_status") == "needs_review", pair[0].get("chunk_id", "")))
    records, seen = [], set()
    serial = 1
    for x, evidence in rows:
        kind = x.get("chunk_kind")
        title = x.get("document_title") or x.get("title") or "tài liệu này"
        for template in TEMPLATES.get(kind, TEMPLATES["table"]):
            question = f"{template} (Nguồn: {title})"
            if question in seen: continue
            seen.add(question)
            records.append({
                "case_id": f"banking-proc-{serial:04d}",
                "question": question,
                "category": "procedure" if kind == "procedure" else "regulation" if kind == "legal_provision" else kind,
                "difficulty": "medium" if kind in {"procedure", "form_section"} else "hard" if kind == "legal_provision" else "easy",
                "expected_route": "rag",
                "expected_terms": [w for w in ["quy trình", "điều kiện", "hồ sơ", "phí", "lãi suất", "xác nhận"] if w in (template + " " + evidence).lower()],
                "source": {"chunk_id": x.get("chunk_id"), "doc_id": x.get("doc_id"), "document_title": title, "chunk_kind": kind, "document_type": x.get("document_type") or x.get("doc_type"), "institution_ids": x.get("institution_ids", []), "product_ids": x.get("product_ids", []), "page_numbers": x.get("page_numbers") or x.get("source_pages", [])},
                "reference_context": evidence,
                "rubric": "Trả lời đúng nội dung có trong nguồn; nêu rõ bước/điều kiện/phạm vi nếu nguồn có. Không tự bịa số liệu, phí, thời hạn hoặc chính sách. Nếu nguồn chưa đủ thì nói rõ phần thiếu.",
            })
            serial += 1
            if len(records) >= args.target: break
        if len(records) >= args.target: break
    # Some corpora have fewer than target *chunk x template* combinations.
    # Add controlled wording variants while keeping the exact same source
    # evidence; this increases linguistic coverage without inventing facts.
    prefixes = ["Bạn có thể giải thích: ", "Cho tôi biết rõ: ", "Tôi muốn hỏi về việc ", "Xin hướng dẫn: "]
    base_records = list(records)
    for base in base_records:
        if len(records) >= args.target: break
        for prefix in prefixes:
            question = prefix + base["question"]
            if question in seen: continue
            seen.add(question)
            clone = dict(base)
            clone["case_id"] = f"banking-proc-{serial:04d}"
            clone["question"] = question
            clone["variant"] = "paraphrase"
            records.append(clone)
            serial += 1
            if len(records) >= args.target: break
    if len(records) < args.target:
        raise SystemExit(f"Only generated {len(records)} grounded cases; lower target or add source chunks")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records[:args.target]), encoding="utf-8")
    counts = {}
    for r in records[:args.target]: counts[r["category"]] = counts.get(r["category"], 0) + 1
    print(json.dumps({"output": str(args.output), "cases": args.target, "source_chunks_used": len({r['source']['chunk_id'] for r in records[:args.target]}), "categories": counts}, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
