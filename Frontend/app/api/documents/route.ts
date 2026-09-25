import { backendError, backendUrl } from "@/lib/backend-api"

export async function GET(request: Request) {
  const requestUrl = new URL(request.url)
  const query = new URLSearchParams()

  for (const key of ["query", "status", "limit", "offset"]) {
    const value = requestUrl.searchParams.get(key)
    if (value) query.set(key, value)
  }

  const suffix = query.toString() ? `?${query.toString()}` : ""
  try {
    const response = await fetch(`${backendUrl()}/v1/documents${suffix}`, {
      cache: "no-store",
    })
    if (!response.ok) return backendError(response)
    return Response.json(await response.json())
  } catch {
    return Response.json(
      { error: `Không thể kết nối FastAPI backend tại ${backendUrl()}.` },
      { status: 502 }
    )
  }
}
