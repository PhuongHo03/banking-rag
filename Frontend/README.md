# Banking RAG frontend

Next.js chat UI connected to the FastAPI Banking RAG backend.

<p>
  <a href="https://github.com/shadcn-ui/chatbot-template/stargazers"><img src="https://shieldcn.dev/github/stars/shadcn-ui/chatbot-template.svg?variant=secondary&size=xs" alt="GitHub stars" /></a>
  <a href="https://github.com/shadcn-ui/chatbot-template/forks"><img src="https://shieldcn.dev/github/forks/shadcn-ui/chatbot-template.svg?variant=secondary&size=xs" alt="GitHub forks" /></a>
  <a href="https://github.com/shadcn-ui/chatbot-template/blob/main/LICENSE"><img src="https://shieldcn.dev/github/license/shadcn-ui/chatbot-template.svg?variant=secondary&size=xs" alt="License" /></a>
</p>

## Features

- Streaming chat with markdown rendering and shadcn/typeset
- Tool calling example
- Web search via each provider's built-in search tool
- Human-in-the-loop questionnaire. The model can ask clarifying questions, answered with the shadcn questionnaire component

## Local development

```bash
pnpm install
```

```bash
cp .env.example .env.local
# RAG_BACKEND_URL mặc định là http://127.0.0.1:8000
```

Start the dev server:

```bash
pnpm dev
```

Để các máy khác trong cùng LAN truy cập được khi chạy dev:

```bash
pnpm exec next dev --hostname 0.0.0.0 --port 4173
```

Sau đó mở `http://IPHOST:4173` trên máy client.

## Backend connection

| Env var              | Required       | Description                                                  |
| -------------------- | -------------- | ------------------------------------------------------------ |
| `RAG_BACKEND_URL`    | No             | FastAPI base URL, mặc định `http://127.0.0.1:8000`.          |

The browser calls `/api/chat`; the Next.js server proxies the latest user question and a chat
session ID to `POST ${RAG_BACKEND_URL}/v1/rag/query`, then converts the RAG JSON response into the
AI SDK UI stream expected by the chat components. This avoids requiring CORS in the browser.

Start the backend first:

```bash
cd ../Backend
source .venv/bin/activate
uvicorn app.main:app --reload
```

You can upload a PDF, DOCX, TXT, MD, CSV, JSON, or HTML file directly from the paperclip button
in the chat composer. The file is parsed and indexed before a new question can be sent. You can
also ingest a document through `http://localhost:8000/docs`, then start the frontend:

```bash
cd ../Frontend
pnpm dev
```

Open `http://localhost:3000` and ask a question about the indexed documents.

## Document library

Mở mục `Thư viện` trong sidebar hoặc truy cập `/library` để xem các tài liệu đã upload và ingest.
Thư viện hỗ trợ tìm kiếm, lọc theo trạng thái tài liệu, xem metadata/chunk, mở file gốc, index lại
và xóa tài liệu khỏi PostgreSQL, Milvus và MinIO.

## Security

The `/api/chat` proxy is public in development. Before exposing it to real traffic,
add authentication, rate limiting and request logging at the frontend/backend boundary.

## How it works

- [app/api/chat/route.ts](app/api/chat/route.ts) proxies requests to FastAPI and streams the RAG response
- [components/chat.tsx](components/chat.tsx) renders the conversation with `useChat` and shadcn chat primitives.
- [tools/](tools) retains the template's UI message types; the actual answer generation is handled by FastAPI.

## Tool parts

Assistant messages are a list of typed parts. [components/chat-message.tsx](components/chat-message.tsx) switches on `part.type` and delegates each one to a component in [components/parts/](components/parts):

| Part type          | Component                                                          | Renders                                                                                                                                       |
| ------------------ | ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `text`             | [text-part.tsx](components/parts/text-part.tsx)                   | Markdown via react-markdown and shadcn/typeset.                                                                                                |
| `tool-github_repo` | [github-repo-part.tsx](components/parts/github-repo-part.tsx)     | A spinner while the lookup runs, then a linked stat line (stars, forks, language).                                                             |
| `tool-web_search`  | [web-search-part.tsx](components/parts/web-search-part.tsx)       | A "Searching the web…" status while the search runs, then a persistent "Searched the web" line per search.                                     |
| `tool-ask_user`    | [ask-user-part.tsx](components/parts/ask-user-part.tsx)           | The answered questions inline. Pending questions render in [question-card.tsx](components/question-card.tsx), pinned to the scroller bottom.   |
| `source-url`, `source-document` | [sources-part.tsx](components/parts/sources-part.tsx) | RAG citations shown in a source drawer once the message finishes streaming. |

Tool parts move through states as the stream progresses — `input-streaming` → `input-available` → `output-available` (or `output-error`) — and each component switches on `part.state` to show progress, results, and failures.

### Adding your own tool

1. Create `tools/<name>.ts` (the filename is the model-facing tool name) exporting a `tool()` with a `description`, an `inputSchema`, and an `execute` function (omit `execute` for tools the user answers in the UI, like `ask_user`), then register it in [tools/index.ts](tools/index.ts).
2. Add a part component in [components/parts/](components/parts) and a `case "tool-<name>"` in [chat-message.tsx](components/chat-message.tsx).

Message types are inferred from the tool definitions via `InferUITools`, so `part.input` and `part.output` are fully typed in your part component — renaming a tool field is a build error, not a silent `undefined`.

## Adding components

```bash
npx shadcn@latest add button
```

## License

MIT — see [LICENSE](LICENSE).
