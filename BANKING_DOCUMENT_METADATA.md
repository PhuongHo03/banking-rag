# Banking Document Metadata Schema

## 1. Mục đích

Tài liệu này định nghĩa metadata chuẩn cho tài liệu Banking được ingest vào hệ thống RAG. Metadata được gắn vào từng vector chunk và dùng cho:

- Lọc candidate trước khi vector search.
- Giới hạn kết quả theo sản phẩm, đối tượng khách hàng, kênh giao dịch và thời hạn hiệu lực.
- Kiểm soát phiên bản tài liệu và tránh trả lời bằng tài liệu đã hết hiệu lực.
- Truy xuất nguồn, hiển thị citation và audit câu trả lời.

Metadata không thay thế cho nội dung chunk. Các thông tin giải thích chính sách, điều kiện và biểu phí vẫn phải nằm trong `content` của chunk để embedding và reranker xử lý.

## 2. Quy ước chung

- Tên field dùng `snake_case`.
- Giá trị chuỗi dùng lowercase với enum; mã sản phẩm, mã tài liệu và mã tiền tệ có thể giữ uppercase theo hệ thống nguồn.
- Ngày dùng định dạng ISO 8601: `YYYY-MM-DD`.
- Timestamp dùng UTC, định dạng ISO 8601 có timezone, ví dụ `2026-09-10T03:00:00Z`.
- Field không có giá trị dùng `null`, không dùng chuỗi rỗng.
- Các field nhiều giá trị dùng mảng chuỗi và không lặp phần tử.
- Không đưa thông tin cá nhân, số tài khoản, số thẻ hoặc dữ liệu bí mật của khách hàng vào metadata.
- Các field enum phải được kiểm tra ở tầng ingestion; không chấp nhận giá trị tự do từ LLM query parser.

## 3. Metadata tối thiểu bắt buộc

| Field | Kiểu | Bắt buộc | Giá trị / quy tắc | Mục đích |
|---|---|---:|---|---|
| `document_id` | `string` | Có | ID ổn định của tài liệu logic | Nhận diện tài liệu gốc qua các phiên bản |
| `document_version` | `string` | Có | Ví dụ `1.0`, `2026-01`, `v3` | Phân biệt phiên bản tài liệu |
| `chunk_id` | `string` | Có | Duy nhất trong toàn bộ collection | Nhận diện vector point/chunk |
| `title` | `string` | Có | Tên hiển thị của tài liệu | Citation và debug |
| `document_type` | `enum` | Có | Xem danh sách ở mục 5 | Lọc theo loại tài liệu |
| `domain` | `enum[]` | Có | Một hoặc nhiều domain chuẩn | Lọc theo nghiệp vụ |
| `language` | `enum` | Có | `vi`, `en`, ... | Lọc theo ngôn ngữ |
| `market` | `enum` | Có | Ví dụ `VN` | Phạm vi thị trường/quốc gia |
| `status` | `enum` | Có | `draft`, `active`, `expired`, `archived`, `withdrawn` | Loại tài liệu không được sử dụng |
| `effective_from` | `date` | Có | Ngày bắt đầu có hiệu lực | Lọc theo thời gian |
| `effective_to` | `date \| null` | Có | Ngày hết hiệu lực; `null` nghĩa là chưa xác định | Lọc theo thời gian |
| `source_uri` | `string` | Có | URL, đường dẫn object storage hoặc mã nguồn nội bộ | Truy xuất nguồn |
| `source_system` | `string` | Có | Ví dụ `core_banking`, `sharepoint`, `cms` | Xác định hệ thống nguồn |
| `institution_id` | `string \| null` | Khuyến nghị | Mã ổn định của tổ chức phát hành, ví dụ `bidv`, `vietcombank`, `nhnn` | Giới hạn search theo ngân hàng/tổ chức |
| `institution_name` | `string \| null` | Khuyến nghị | Tên hiển thị của tổ chức phát hành | Citation và hiển thị |
| `ingested_at` | `timestamp` | Có | Thời điểm ingest | Audit và quản lý pipeline |

## 4. Metadata dùng cho retrieval filter

Đây là nhóm field nên được query parser sinh ra hoặc ánh xạ từ câu hỏi của người dùng. Chỉ áp dụng filter khi giá trị đã được chuẩn hóa và có độ tin cậy đủ cao.

| Field | Kiểu | Giá trị chuẩn gợi ý | Ví dụ |
|---|---|---|---|
| `product_code` | `string \| null` | Mã sản phẩm nội bộ | `CASA`, `CC_STANDARD`, `LOAN_HOME` |
| `product_family` | `enum \| null` | `account`, `card`, `loan`, `deposit`, `transfer`, `payment`, `insurance`, `investment` | `card` |
| `customer_segment` | `enum[]` | `individual`, `sme`, `corporate`, `institutional`, `vip`, `all` | `["individual", "all"]` |
| `channel` | `enum[]` | `branch`, `atm`, `pos`, `internet_banking`, `mobile_banking`, `phone_banking`, `qr`, `e_commerce`, `all` | `["mobile_banking"]` |
| `transaction_type` | `enum[]` | `cash_withdrawal`, `cash_deposit`, `internal_transfer`, `interbank_transfer`, `international_transfer`, `card_payment`, `bill_payment`, `top_up`, `all` | `["interbank_transfer"]` |
| `service_scope` | `enum[]` | `fee`, `limit`, `rate`, `eligibility`, `procedure`, `required_documents`, `security`, `complaint`, `support`, `all` | `["fee", "limit"]` |
| `currency` | `enum[]` | ISO 4217 | `["VND", "USD"]` |
| `region` | `string[]` | Mã tỉnh/thành hoặc vùng được chuẩn hóa | `["VN-HN"]` |
| `regulatory_scope` | `enum[]` | `internal_policy`, `sbv`, `tax`, `aml`, `kyc`, `pci_dss`, `other` | `["internal_policy"]` |

### Nguyên tắc áp dụng filter

1. Luôn filter các điều kiện chắc chắn: `market`, `language`, `status` và hiệu lực thời gian.
2. Nếu câu hỏi nêu rõ ngân hàng/tổ chức, filter `institution_id` theo đúng mã trong catalog của kho dữ liệu. Nếu không nêu, không tự suy đoán ngân hàng.
3. Chỉ filter `product_code`, `customer_segment`, `channel` hoặc `transaction_type` khi query parser xác định được rõ ràng.
4. Nếu một filter không chắc chắn, bỏ filter đó và để vector search/reranker xử lý; không tự ý thu hẹp tập kết quả.
5. Với field dạng mảng, phép so khớp mặc định là giao nhau. Ví dụ query `customer_segment = individual` khớp tài liệu có `customer_segment = ["individual", "all"]`.
6. Tài liệu đang có hiệu lực tại thời điểm truy vấn phải thỏa:

   ```text
   status = active
   AND effective_from <= query_date
   AND (effective_to IS NULL OR effective_to >= query_date)
   ```

## 5. Bộ giá trị enum chuẩn

### `document_type`

| Giá trị | Ý nghĩa |
|---|---|
| `product_terms` | Điều khoản và điều kiện sản phẩm |
| `fee_schedule` | Biểu phí |
| `interest_rate` | Lãi suất |
| `limit_schedule` | Hạn mức |
| `policy` | Chính sách nội bộ hoặc chính sách dịch vụ |
| `procedure` | Quy trình thực hiện nghiệp vụ |
| `faq` | Câu hỏi thường gặp |
| `regulation` | Văn bản pháp lý/quy định |
| `announcement` | Thông báo thay đổi hoặc vận hành |
| `campaign` | Chương trình ưu đãi |
| `security_notice` | Khuyến cáo và hướng dẫn an toàn |
| `form` | Biểu mẫu |
| `manual` | Tài liệu hướng dẫn sử dụng |
| `other` | Loại chưa được chuẩn hóa |

### `domain`

| Giá trị | Ý nghĩa |
|---|---|
| `account` | Tài khoản thanh toán/tài khoản tiền gửi |
| `card` | Thẻ tín dụng, ghi nợ, prepaid |
| `deposit` | Tiền gửi và tiết kiệm |
| `loan` | Khoản vay và tín dụng |
| `transfer` | Chuyển tiền/chuyển khoản |
| `payment` | Thanh toán hóa đơn, POS, QR |
| `digital_banking` | Internet Banking/Mobile Banking |
| `cash` | Nộp/rút tiền mặt |
| `foreign_exchange` | Ngoại hối |
| `remittance` | Kiều hối/chuyển tiền quốc tế |
| `kyc` | Định danh khách hàng |
| `aml` | Phòng chống rửa tiền |
| `fraud` | Phòng chống gian lận |
| `customer_support` | Hỗ trợ và khiếu nại |
| `other` | Domain chưa được chuẩn hóa |

### `access_level`

Field này không nhất thiết dùng cho semantic retrieval, nhưng nên có để kiểm soát quyền truy cập trước khi trả context cho LLM.

| Giá trị | Ý nghĩa |
|---|---|
| `public` | Có thể cung cấp cho mọi người dùng |
| `authenticated` | Chỉ người dùng đã đăng nhập |
| `internal` | Chỉ nhân viên nội bộ |
| `restricted` | Tài liệu giới hạn theo role/quyền |

## 6. Metadata provenance và chunk

Các field sau không nhất thiết dùng để filter câu hỏi, nhưng cần lưu để citation, debug và tái lập pipeline.

| Field | Kiểu | Bắt buộc | Mục đích |
|---|---|---:|---|
| `parent_document_id` | `string` | Khuyến nghị | Liên kết chunk với tài liệu cha |
| `section_path` | `string[]` | Khuyến nghị | Vị trí phân cấp, ví dụ `["Biểu phí", "Chuyển khoản"]` |
| `page_number` | `integer \| null` | Không | Trang trong PDF/Word |
| `chunk_index` | `integer` | Có | Vị trí chunk bắt đầu từ `0` |
| `chunk_count` | `integer` | Khuyến nghị | Tổng số chunk của phiên bản tài liệu |
| `char_start` | `integer \| null` | Không | Offset bắt đầu trong nội dung chuẩn hóa |
| `char_end` | `integer \| null` | Không | Offset kết thúc trong nội dung chuẩn hóa |
| `content_hash` | `string` | Khuyến nghị | Phát hiện nội dung trùng/thay đổi |
| `authoring_department` | `string \| null` | Không | Đơn vị phát hành tài liệu |
| `approved_by` | `string \| null` | Không | Người/đơn vị phê duyệt; không lưu PII nếu không cần |
| `published_at` | `timestamp \| null` | Không | Thời điểm công bố |
| `last_updated_at` | `timestamp \| null` | Không | Thời điểm cập nhật gần nhất |
| `access_level` | `enum` | Khuyến nghị | Kiểm soát quyền truy cập |
| `allowed_roles` | `string[]` | Nếu restricted | Danh sách role được phép đọc |

## 7. Metadata pipeline và observability

Nhóm này phục vụ vận hành, không nên dùng làm điều kiện semantic search.

| Field | Kiểu | Mục đích |
|---|---|---|
| `ingestion_batch_id` | `string` | Theo dõi một lần ingest |
| `parser_name` | `string` | Tên parser/extractor |
| `parser_version` | `string` | Phiên bản parser |
| `chunking_strategy` | `string` | Chiến lược chunking được dùng |
| `chunking_version` | `string` | Phiên bản chunking |
| `embedding_model` | `string` | Model tạo vector |
| `embedding_version` | `string` | Phiên bản cấu hình/model embedding |
| `indexed_at` | `timestamp` | Thời điểm ghi vào vector database |

## 8. Metadata mẫu cho một chunk

```json
{
  "document_id": "DOC-FEE-TRANSFER-001",
  "document_version": "2026-01",
  "parent_document_id": "DOC-FEE-TRANSFER-001",
  "chunk_id": "DOC-FEE-TRANSFER-001:2026-01:0007",
  "title": "Biểu phí dịch vụ ngân hàng số",
  "document_type": "fee_schedule",
  "domain": ["transfer", "digital_banking"],
  "language": "vi",
  "market": "VN",
  "status": "active",
  "effective_from": "2026-01-01",
  "effective_to": null,
  "product_family": "transfer",
  "product_code": "DIGITAL_TRANSFER",
  "customer_segment": ["individual"],
  "channel": ["mobile_banking", "internet_banking"],
  "transaction_type": ["interbank_transfer"],
  "service_scope": ["fee"],
  "currency": ["VND"],
  "region": ["all"],
  "regulatory_scope": ["internal_policy"],
  "section_path": ["Biểu phí", "Chuyển khoản liên ngân hàng"],
  "page_number": 4,
  "chunk_index": 7,
  "chunk_count": 18,
  "institution_id": "example_bank",
  "institution_name": "Ngân hàng ví dụ",
  "source_uri": "s3://banking-documents/fees/transfer-fee-2026-01.pdf",
  "source_system": "document_management",
  "access_level": "public",
  "published_at": "2025-12-20T02:00:00Z",
  "last_updated_at": "2025-12-20T02:00:00Z",
  "ingested_at": "2026-01-02T03:15:00Z",
  "content_hash": "sha256:...",
  "ingestion_batch_id": "batch-20260102-001",
  "parser_name": "pdf_text_parser",
  "parser_version": "1.0.0",
  "chunking_strategy": "heading_aware",
  "chunking_version": "1.0.0",
  "embedding_model": "multilingual-embedding-model",
  "embedding_version": "2026-01"
}
```

## 9. Quy tắc cho query parser

LLM phân tích câu hỏi không được trả về metadata tùy ý. Output nên dùng schema riêng, sau đó backend ánh xạ sang các field ở trên:

```json
{
  "embedding_text": "phí chuyển khoản liên ngân hàng bằng ứng dụng mobile banking",
  "filters": {
    "domain": ["transfer"],
    "channel": ["mobile_banking"],
    "service_scope": ["fee"],
    "customer_segment": null,
    "product_code": null
  },
  "filter_confidence": {
    "domain": 0.99,
    "channel": 0.96,
    "service_scope": 0.98,
    "customer_segment": 0.12,
    "product_code": 0.05
  }
}
```

Backend nên:

- Chỉ cho phép field nằm trong allowlist.
- Ánh xạ synonym tiếng Việt về enum chuẩn, ví dụ `app`, `ứng dụng`, `mobile app` → `mobile_banking`.
- Không áp dụng filter có confidence thấp.
- Luôn giữ câu hỏi gốc riêng để dùng cho reranker: `(original_question, chunk_content)`.
- Không lưu `embedding_text` của query vào metadata tài liệu; đây là dữ liệu tạm của request.

## 10. Phiên bản schema

Schema hiện tại: `1.1.0`.

Khi đổi tên field, đổi ý nghĩa field hoặc thay đổi enum có thể ảnh hưởng đến retrieval, cần tăng major/minor version và re-index các chunk liên quan.
