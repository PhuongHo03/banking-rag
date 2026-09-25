import { backendError, backendUrl } from "@/lib/backend-api"

type RouteContext = { params: Promise<{ documentKey: string }> }

async function encodedDocumentKey(context: RouteContext) {
  const { documentKey } = await context.params
  return encodeURIComponent(documentKey)
}

export async function GET(request: Request, context: RouteContext) {
  const documentKey = await encodedDocumentKey(context)
  const requestUrl = new URL(request.url)
  const chunkLimit = requestUrl.searchParams.get("chunk_limit")
  const suffix = chunkLimit
    ? `?chunk_limit=${encodeURIComponent(chunkLimit)}`
    : ""

  try {
    const response = await fetch(
      `${backendUrl()}/v1/documents/${documentKey}${suffix}`,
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

export async function DELETE(_request: Request, context: RouteContext) {
  const documentKey = await encodedDocumentKey(context)
  try {
    const response = await fetch(
      `${backendUrl()}/v1/documents/${documentKey}`,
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
