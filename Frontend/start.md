# Chạy Banking RAG UI

Mở hai terminal. Frontend gọi FastAPI thông qua route server-side `/api/chat`.

## 1. Backend

```bash
cd /home/ntcai/demo-banking-rag/Backend
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
docker compose up -d postgres etcd minio milvus
uvicorn app.main:app --reload
```

Mở `http://localhost:8000/docs`, gọi `POST /v1/documents/ingest` với dữ liệu mẫu đã parse trong
`examples/document.json`. Các container phải healthy trước bước này.

## 2. Frontend

```bash
cd /home/ntcai/demo-banking-rag/Frontend
corepack pnpm install --ignore-scripts --frozen-lockfile
cp .env.example .env.local
```

```bash
corepack pnpm exec next dev --hostname 0.0.0.0 --port 4173
```

Mở `http://IPHOST:4173` từ bất kỳ máy nào cùng LAN. Trên chính máy chạy app,
`http://localhost:4173` vẫn hoạt động. `RAG_BACKEND_URL` mặc định là
`http://127.0.0.1:8000`; sửa `.env.local` nếu backend chạy ở host/port khác.

Trong ứng dụng, chọn `Thư viện` để xem các file đã upload và ingest. Có thể truy cập trực tiếp
`http://IPHOST:4173/library`.
