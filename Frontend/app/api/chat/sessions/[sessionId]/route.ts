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

async function getSessionId(context: { params: Promise<{ sessionId: string }> }) {
  const { sessionId } = await context.params
  return encodeURIComponent(sessionId)
}

export async function GET(
  _request: Request,
  context: { params: Promise<{ sessionId: string }> }
) {
  try {
    const sessionId = await getSessionId(context)
    const response = await fetch(
      `${backendUrl()}/v1/chat/sessions/${sessionId}`,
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

export async function PATCH(
  request: Request,
  context: { params: Promise<{ sessionId: string }> }
) {
  try {
    const sessionId = await getSessionId(context)
    const response = await fetch(
      `${backendUrl()}/v1/chat/sessions/${sessionId}`,
      {
        method: "PATCH",
        headers: {
          "content-type": request.headers.get("content-type") ?? "application/json",
        },
        body: await request.text(),
        cache: "no-store",
      }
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

export async function DELETE(
  _request: Request,
  context: { params: Promise<{ sessionId: string }> }
) {
  try {
    const sessionId = await getSessionId(context)
    const response = await fetch(
      `${backendUrl()}/v1/chat/sessions/${sessionId}`,
      { method: "DELETE", cache: "no-store" }
    )
    if (!response.ok) return backendError(response)
    return new Response(null, { status: 204 })
  } catch {
    return Response.json(
      { error: `Không thể kết nối FastAPI backend tại ${backendUrl()}.` },
      { status: 502 }
    )
  }
}
