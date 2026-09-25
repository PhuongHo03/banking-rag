const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
const BACKEND_TIMEOUT_MS = 180_000

export const runtime = "nodejs"
export const maxDuration = 180

export async function POST(request: Request) {
  let formData: FormData
  try {
    formData = await request.formData()
  } catch {
    return Response.json({ error: "Dữ liệu upload không hợp lệ." }, { status: 400 })
  }

  const file = formData.get("file")
  if (!(file instanceof File) || file.size === 0) {
    return Response.json({ error: "Vui lòng chọn một file tài liệu." }, { status: 400 })
  }

  const backendUrl = (
    process.env.RAG_BACKEND_URL ?? DEFAULT_BACKEND_URL
  ).replace(/\/$/, "")

  try {
    const response = await fetch(`${backendUrl}/v1/documents/upload`, {
      method: "POST",
      body: formData,
      signal: AbortSignal.any([
        request.signal,
        AbortSignal.timeout(BACKEND_TIMEOUT_MS),
      ]),
      cache: "no-store",
    })
    const body = await response.text()
    return new Response(body, {
      status: response.status,
      headers: {
        "content-type": response.headers.get("content-type") ?? "application/json",
      },
    })
  } catch (error) {
    const timedOut = error instanceof DOMException && error.name === "TimeoutError"
    return Response.json(
      {
        error: timedOut
          ? `Backend không phản hồi trong ${BACKEND_TIMEOUT_MS / 1000} giây.`
          : "Không thể kết nối tới backend để upload tài liệu.",
      },
      { status: timedOut ? 504 : 502 }
    )
  }
}
