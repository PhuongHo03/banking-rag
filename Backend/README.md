# Banking RAG Backend

Backend FastAPI MVP cho pipeline:

```text
query
  -> LLM query understanding
  -> metadata filter
  -> embedding search
  -> rerank (original question, context chunk)
  -> top K context
  -> grounded answer LLM / follow-up question
```

## Cấu trúc

```text
app/
├── controller/  # HTTP endpoints
├── schemas/     # Pydantic request/response contracts
├── service/     # RAG orchestration và provider adapters
├── repos/       # SQL/vector repository
├── orm/         # SQLAlchemy models
└── database/    # engine, session, init database
```

## Chạy local

```bash
cd Backend
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
uvicorn app.main:app --reload
```

Với cấu hình test hiện tại app dùng:

- PostgreSQL cho document/chunk registry và lịch sử chat.
- Milvus làm vector database với `GPU_CAGRA` và metric `IP`; các vector được normalize để dùng
  GPU index/cuVS.
- LLM OpenAI-compatible qua vLLM ở `192.168.2.74:8027`, tự lấy model đầu tiên từ
  `/v1/models` khi `LLM_MODEL=auto` (hiện là `a2genesis/Qwen3.8-27B-NVFP4`).
- Qwen3 Embedding 0.6B qua `192.168.2.74:8017/v1/embeddings`.
- Qwen3 Reranker 0.6B qua `192.168.2.74:8018/v1/rerank`.

LLM HTTP dùng endpoint tương thích `/v1/chat/completions` với model trong `LLM_MODEL`. Adapter
embedding dùng format OpenAI `/v1/embeddings`; adapter reranker dùng format `/v1/rerank` tương
thích Cohere (`query`, `documents`, `top_n`).

Nếu cần chạy không có các model remote, đổi `EMBEDDING_PROVIDER=local` và
`RERANKER_PROVIDER=local`; khi đó đặt lại `EMBEDDING_DIMENSION=384` để khớp hash embedding.

Nếu đổi sang `VECTOR_BACKEND=memory`, vector chỉ lưu trong RAM và sau mỗi backend restart cần ingest
lại dữ liệu mẫu. Với Milvus, vector được lưu bền trong các volume Docker.

Với dữ liệu mẫu chỉ vài chunk, Milvus có thể đánh dấu index `GPU_CAGRA` là finished mà chưa build
graph GPU thật vì ngưỡng build tối thiểu chưa đạt. Cần ingest đủ dữ liệu (thường từ 1024 vector trở
lên) để benchmark đường chạy CAGRA/cuVS thực tế.

## Kiểm tra model và logs

Xem cấu hình provider/model hiện đang được backend nạp:

```bash
curl -sS http://127.0.0.1:8000/health | python -m json.tool
```

Các trường cần kiểm tra là `llm_model`, `embedding_model`, `reranker_model`, cùng với
`*_base_url` và `embedding_dimension`. API health không trả API key.

Khi chạy Uvicorn ở foreground, log sẽ hiển thị các sự kiện:

```text
providers_initialized ...
llm_request purpose=query_understanding model=...
embedding_request model=...
rerank_request model=...
llm_request purpose=answer_generation model=...
rag_complete ...
```

Có thể lưu log để tìm lại:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --log-level info 2>&1 | tee backend.log
rg "providers_initialized|llm_request|embedding_request|rerank_request|rag_complete" backend.log
```

## Milvus GPU/cuVS

`GPU_CAGRA` là GPU index của Milvus dùng các primitive cuVS trong GPU-enabled Milvus image;
không có một cờ `use_cuvs` riêng ở `pymilvus`. Máy chạy Milvus cần NVIDIA GPU, driver và
NVIDIA Container Toolkit. Compose của stack nằm ở `Backend/docker-compose.yml`:

```bash
cd /home/ntcai/demo-banking-rag/Backend
docker compose up -d
```

Compose khởi động PostgreSQL cùng các dependency của Milvus là etcd và MinIO. PostgreSQL lắng
nghe tại `localhost:5432`, Milvus tại `localhost:19530`; Web UI Milvus ở
`http://localhost:9091/webui/`. Persistent volumes dùng chung với stack chính, nằm ở thư mục gốc `cache/`.
Nếu máy không có GPU, đổi tạm `MILVUS_INDEX_TYPE=FLAT` và `MILVUS_METRIC_TYPE=IP` để chạy
CPU, nhưng khi đó cuVS không được sử dụng.

## Các bảng PostgreSQL

Backend tự tạo bảng khi khởi động lần đầu bằng SQLAlchemy:

- `documents`: định danh, phiên bản, metadata và nguồn của tài liệu.
- `document_chunks`: bản sao nội dung chunk để audit/re-index; vector vẫn nằm trong Milvus.
- `chat_sessions`: một phiên hội thoại của frontend.
- `chat_messages`: tin nhắn user/assistant theo thứ tự trong phiên.
- `message_citations`: các chunk nguồn gắn với câu trả lời assistant.

Các bảng này là registry/audit của backend. Pipeline parse tài liệu có thể ghi cùng contract vào
`documents` và `document_chunks`, sau đó upsert vector tương ứng vào collection Milvus.

## API chính

### Ingest tài liệu

```bash
curl -X POST http://localhost:8000/v1/documents/ingest \
  -H 'Content-Type: application/json' \
  -d @examples/document.json
```

### Query RAG

```bash
curl -X POST http://localhost:8000/v1/rag/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"Từ năm 2024 ngân hàng có những sản phẩm thẻ nào?"}'
```

Response luôn có `answerable`. Khi context không đủ, `answerable=false`,
`missing_information` ghi rõ chiều dữ liệu còn thiếu và `follow_up_question` được
sinh theo context đó. Ví dụ context phân biệt theo `channel` nhưng câu hỏi chưa
nêu kênh thì hệ thống sẽ hỏi kênh cụ thể, thay vì trả một fallback chung.

`session_id` là tùy chọn trong API. Frontend hiện tại tự tạo một ID cho mỗi cuộc chat và backend
ghi user message, assistant message cùng citations vào PostgreSQL.

### Upload để test embedding

`POST /v1/documents/upload` chỉ bắt buộc file. Backend sẽ lưu file vào MinIO, parse
PDF/DOCX/TXT/MD/CSV/JSON/HTML, dùng parser built-in để trích xuất nội dung và dùng LLM để trích xuất metadata theo
[BANKING_DOCUMENT_METADATA.md](../BANKING_DOCUMENT_METADATA.md), chia chunk, gọi embedding rồi
upsert vào Milvus. Các field nhận diện như `document_id`, `document_version`, `source_uri` và
`source_system` do backend tự tạo/kiểm soát. `metadata_json` chỉ là field tùy chọn để override khi
debug hoặc khi pipeline parser đã có metadata chuẩn.

Parser built-in giữ số trang cho PDF, đọc bảng/đoạn văn trong DOCX, chuyển bảng CSV/HTML thành
dòng text có cấu trúc và format lại JSON. PDF scan không có lớp text sẽ bị từ chối với thông báo
cần OCR; hệ thống chưa tự chạy OCR.

Ví dụ:

```bash
curl -X POST http://localhost:8000/v1/documents/upload \
  -F 'file=@examples/upload-test.txt;type=text/plain'
```

Response `201` trả thêm `parsed_pages`, `parsed_characters`, `parser_name`, `parser_version`,
`detected_content_type`, `parse_warnings` và `indexed_chunks`. Sau khi nhận `201`, có thể mở frontend và hỏi về nội dung file. Endpoint
`POST /v1/documents/ingest` vẫn được giữ cho pipeline parser bên ngoài đã tạo sẵn chunks.

## Ghi chú về câu hỏi đếm/liệt kê

Pipeline hiện đã giữ `answer_mode` trong query understanding. Với câu hỏi dạng “bao nhiêu”,
“liệt kê tất cả” hoặc “so sánh”, bước tiếp theo nên thêm aggregation/deduplication theo
`product_code` trước khi gọi LLM cuối; không nên suy ra tổng số từ một top K nhỏ nếu phạm vi
dữ liệu chưa đầy đủ.
