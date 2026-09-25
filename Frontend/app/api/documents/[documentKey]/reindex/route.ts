import { backendError, backendUrl } from "@/lib/backend-api"

type RouteContext = { params: Promise<{ documentKey: string }> }

export async function POST(_request: Request, context: RouteContext) {
  const { documentKey } = await context.params
  try {
    const response = await fetch(
      `${backendUrl()}/v1/documents/${encodeURIComponent(documentKey)}/reindex`,
      { method: "POST", cache: "no-store" }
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
