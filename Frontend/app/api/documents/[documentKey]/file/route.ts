import { backendError, backendUrl } from "@/lib/backend-api"

type RouteContext = { params: Promise<{ documentKey: string }> }

export async function GET(_request: Request, context: RouteContext) {
  const { documentKey } = await context.params
  try {
    const response = await fetch(
      `${backendUrl()}/v1/documents/${encodeURIComponent(documentKey)}/file`,
      { cache: "no-store" }
    )
    if (!response.ok) return backendError(response)

    const headers = new Headers()
    for (const key of [
      "cache-control",
      "content-disposition",
      "content-length",
      "content-type",
    ]) {
      const value = response.headers.get(key)
      if (value) headers.set(key, value)
    }
    return new Response(response.body, { status: response.status, headers })
  } catch {
    return Response.json(
      { error: `Không thể kết nối FastAPI backend tại ${backendUrl()}.` },
      { status: 502 }
    )
  }
}
