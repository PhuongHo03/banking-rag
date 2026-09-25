const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"

function backendUrl() {
  return (process.env.RAG_BACKEND_URL ?? DEFAULT_BACKEND_URL).replace(/\/$/, "")
}

async function backendError(response: Response) {
  const detail = await response.text()
  return Response.json(
    {
      error: `FastAPI backend trả lỗi ${response.status}.`,
      detail: detail.slice(0, 1000),
    },
    { status: response.status >= 400 && response.status < 600 ? response.status : 502 }
  )
}

export async function GET(request: Request) {
  const requestUrl = new URL(request.url)
  const query = new URLSearchParams()
  const limit = requestUrl.searchParams.get("limit")
  const offset = requestUrl.searchParams.get("offset")
  if (limit) query.set("limit", limit)
  if (offset) query.set("offset", offset)

  try {
    const response = await fetch(
      `${backendUrl()}/v1/chat/sessions?${query.toString()}`,
      { cache: "no-store" }
    )
    if (!response.ok) return backendError(response)
    return Response.json(await response.json())
  } catch {
    return Response.json(
      { error: `Không thể kết nối FastAPI backend tại ${backendUrl()}.` },
      { status: 502 }
    )
  }
}
