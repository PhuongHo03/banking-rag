const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"

export function backendUrl() {
  return (process.env.RAG_BACKEND_URL ?? DEFAULT_BACKEND_URL).replace(/\/$/, "")
}

export async function backendError(response: Response) {
  const detail = await response.text()
  return Response.json(
    {
      error: `FastAPI backend trả lỗi ${response.status}.`,
      detail: detail.slice(0, 1000),
    },
    {
      status:
        response.status >= 400 && response.status < 600
          ? response.status
          : 502,
    }
  )
}
