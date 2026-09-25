import { createUIMessageStream, createUIMessageStreamResponse } from "ai"

import {
  type ChatSourceMetadata,
  type ChatUIMessage,
} from "@/tools"

const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"

type BackendCitation = {
  chunk_id: string
  document_id: string
  title?: string | null
  source_uri?: string | null
  filename?: string | null
  page_number?: number | null
  section_path?: string[]
  snippet?: string | null
  score: number
}

type BackendRagResponse = {
  contract_version?: string
  request_id: string
  session_id: string
  question_at: string
  answer_at: string
  elapsed_ms: number
  answerable: boolean
  execution_status?: "ok" | "timeout" | "error" | "truncated" | "cancelled"
  answer?: string | null
  follow_up_question?: string | null
  missing_information: string[]
  clarification_options: string[]
  citations: BackendCitation[]
  intent?: string | null
  route?: "rag" | "direct" | "clarify" | "unsupported" | null
  source_mode?: "conversation" | "documents" | "system_catalog" | null
  candidate_count: number
  selected_count: number
  retrieval_status?: "ok" | "empty" | "degraded" | "error"
  rerank_status?: "ok" | "skipped" | "degraded" | "timeout" | "error"
  coverage_status?: "complete" | "partial" | "no_evidence" | "conflicting" | "unknown"
  used_source_ids?: string[]
  covered_facet_ids?: string[]
  missing_facet_ids?: string[]
  next_action?: Record<string, unknown> | null
}

function toSourceMetadata(citation: BackendCitation): ChatSourceMetadata {
  return {
    sourceId: `${citation.document_id}:${citation.chunk_id}`,
    chunkId: citation.chunk_id,
    documentId: citation.document_id,
    title: citation.title || citation.document_id,
    sourceUri: citation.source_uri ?? null,
    filename: citation.filename ?? null,
    pageNumber: citation.page_number ?? null,
    sectionPath: citation.section_path ?? [],
    snippet: citation.snippet ?? null,
    score: citation.score,
  }
}

type BackendStreamEvent =
  | {
      type: "start"
      request_id: string
      session_id: string
      question_at: string
    }
  | {
      type: "retrieval"
      request_id: string
      session_id: string
      intent: string
      route?: "rag" | "direct" | "clarify" | "unsupported"
      source_mode?: "conversation" | "documents" | "system_catalog"
      candidate_count: number
      selected_count: number
      retrieval_status?: "ok" | "empty" | "degraded" | "error"
      rerank_status?: "ok" | "skipped" | "degraded" | "timeout" | "error"
      relaxation_reason?: string | null
      missing_information?: string[]
      clarification_options?: string[]
      citations: BackendCitation[]
    }
  | {
      type: "text_delta"
      request_id: string
      delta: string
    }
  | {
      type: "complete"
      request_id: string
      session_id: string
      response: BackendRagResponse
    }
  | {
      type: "error"
      request_id: string
      session_id: string
      error: string
    }

function textFromMessage(message: unknown): string {
  if (!message || typeof message !== "object") return ""

  const value = message as {
    parts?: unknown
    content?: unknown
  }

  if (Array.isArray(value.parts)) {
    return value.parts
      .filter(
        (part): part is { type: "text"; text: string } =>
          Boolean(part) &&
          typeof part === "object" &&
          (part as { type?: unknown }).type === "text" &&
          typeof (part as { text?: unknown }).text === "string"
      )
      .map((part) => part.text)
      .join("")
      .trim()
  }

  return typeof value.content === "string" ? value.content.trim() : ""
}

function isObject(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object"
}

function isUnanswerableRagMessage(message: unknown): boolean {
  if (!isObject(message) || !isObject(message.metadata)) return false
  const rag = message.metadata.rag
  return isObject(rag) && rag.answerable === false
}

type ExtractedQuestion = {
  question: string
  previousQuestion?: string
}

function extractLatestUserQuestion(body: unknown): ExtractedQuestion | null {
  if (!body || typeof body !== "object") return null

  const payload = body as { question?: unknown; messages?: unknown }
  if (typeof payload.question === "string" && payload.question.trim()) {
    return { question: payload.question.trim() }
  }

  if (!Array.isArray(payload.messages)) return null

  let latestUserIndex = -1
  let latestQuestion = ""

  for (let index = payload.messages.length - 1; index >= 0; index -= 1) {
    const message = payload.messages[index]
    if (isObject(message) && message.role === "user") {
      latestQuestion = textFromMessage(message)
      if (latestQuestion) {
        latestUserIndex = index
        break
      }
    }
  }

  if (latestUserIndex < 0) return null

  const previousAssistant = payload.messages
    .slice(0, latestUserIndex)
    .reverse()
    .find((message) => isObject(message) && message.role === "assistant")
  if (!isUnanswerableRagMessage(previousAssistant)) {
    return { question: latestQuestion }
  }

  const previousUser = payload.messages
    .slice(0, latestUserIndex)
    .reverse()
    .find((message) => isObject(message) && message.role === "user")
  const previousQuestion = previousUser ? textFromMessage(previousUser) : ""

  if (!previousQuestion) return { question: latestQuestion }

  // Keep the previous question as an internal RAG field. The visible user
  // message remains only the new information they just typed, so history
  // does not display orchestration text such as "Câu hỏi trước: ...".
  return {
    question: latestQuestion,
    previousQuestion,
  }
}

function extractSessionId(body: unknown): string | null {
  if (!isObject(body) || typeof body.sessionId !== "string") return null
  const sessionId = body.sessionId.trim()
  return sessionId || null
}

function isHttpUrl(value: string | null | undefined): value is string {
  if (!value) return false
  try {
    const url = new URL(value)
    return url.protocol === "http:" || url.protocol === "https:"
  } catch {
    return false
  }
}

function responseText(result: BackendRagResponse): string {
  // Keep the grounded answer and its concrete next step visible for both
  // complete and incomplete answers.
  const cleanModelText = (value: string | null | undefined) => {
    const text = value?.trim()
    if (!text || /^(?:null|none|nil)$/iu.test(text)) return null
    return text
  }
  const parts = [
    cleanModelText(result.answer),
    cleanModelText(result.follow_up_question),
  ].filter((part): part is string => Boolean(part))
  if (result.clarification_options?.length) {
    parts.push(
      result.clarification_options.map((option) => `- ${option}`).join("\n")
    )
  }
  if (parts.length) {
    return parts.join("\n\n")
  }

  return ""
}

async function* readBackendEvents(
  body: ReadableStream<Uint8Array>
): AsyncGenerator<BackendStreamEvent> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""

  try {
    while (true) {
      const { done, value } = await reader.read()
      buffer += decoder.decode(value, { stream: !done })
      const lines = buffer.split("\n")
      buffer = lines.pop() ?? ""

      for (const line of lines) {
        const trimmed = line.trim()
        if (!trimmed) continue
        const event = JSON.parse(trimmed) as BackendStreamEvent
        yield event
      }

      if (done) break
    }

    const lastLine = buffer.trim()
    if (lastLine) {
      yield JSON.parse(lastLine) as BackendStreamEvent
    }
  } finally {
    reader.releaseLock()
  }
}

export async function POST(req: Request) {
  let body: unknown
  try {
    body = await req.json()
  } catch {
    return Response.json({ error: "Invalid JSON body." }, { status: 400 })
  }

  const extractedQuestion = extractLatestUserQuestion(body)
  if (!extractedQuestion) {
    return Response.json(
      { error: "A user question is required." },
      { status: 400 }
    )
  }

  const sessionId = extractSessionId(body)

  const backendUrl = (
    process.env.RAG_BACKEND_URL ?? DEFAULT_BACKEND_URL
  ).replace(/\/$/, "")

  let backendResponse: Response
  try {
    backendResponse = await fetch(`${backendUrl}/v1/rag/query/stream`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        question: extractedQuestion.question,
        ...(extractedQuestion.previousQuestion
          ? { previous_question: extractedQuestion.previousQuestion }
          : {}),
        ...(sessionId ? { session_id: sessionId } : {}),
      }),
      // The browser/request signal is the cancellation boundary. A healthy
      // model stream may legitimately outlive the old fixed 180s timer.
      signal: req.signal,
      cache: "no-store",
    })
  } catch (error) {
    return Response.json(
      {
        error: `Không thể kết nối hoặc đọc FastAPI backend tại ${backendUrl}. ` +
          "Hãy kiểm tra backend đã chạy chưa hoặc yêu cầu đã bị hủy.",
      },
      { status: 502 }
    )
  }

  if (!backendResponse.ok) {
    const detail = await backendResponse.text()
    return Response.json(
      {
        error: `FastAPI backend trả lỗi ${backendResponse.status}.`,
        detail: detail.slice(0, 1000),
      },
      { status: 502 }
    )
  }

  if (!backendResponse.body) {
    return Response.json(
      { error: "FastAPI backend không mở stream response." },
      { status: 502 }
    )
  }
  const backendStream = backendResponse.body

  const stream = createUIMessageStream<ChatUIMessage>({
    execute: async ({ writer }) => {
      const textId = `rag-text-${crypto.randomUUID()}`
      let textStarted = false
      let textEnded = false
      let hasText = false

      // Forward provider deltas as soon as they arrive. The old fixed sleep
      // and 22/42-character slicing added visible latency without improving
      // correctness; the model stream already provides natural boundaries.
      const writeAnimatedText = async (value: string) => {
        if (!value) return
        startText()
        writer.write({ type: "text-delta", id: textId, delta: value })
        hasText = true
      }

      const flushAnimatedText = async () => undefined

      const startText = () => {
        if (textStarted) return
        writer.write({ type: "text-start", id: textId })
        textStarted = true
      }

      const finishText = () => {
        if (textEnded) return
        startText()
        writer.write({ type: "text-end", id: textId })
        textEnded = true
      }

      writer.write({ type: "start" })
      writer.write({ type: "start-step" })

      try {
        for await (const event of readBackendEvents(backendStream)) {
          switch (event.type) {
            case "start":
              break
            case "retrieval":
              writer.write({
                type: "message-metadata",
                messageMetadata: {
                  rag: {
                    requestId: event.request_id,
                    sessionId: event.session_id,
                    intent: event.intent,
                    route: event.route ?? null,
                    sourceMode: event.source_mode ?? null,
                    missingInformation: event.missing_information,
                    clarificationOptions: event.clarification_options,
                    candidateCount: event.candidate_count,
                    selectedCount: event.selected_count,
                    retrievalStatus: event.retrieval_status,
                    rerankStatus: event.rerank_status,
                    sources: event.citations.map(toSourceMetadata),
                  },
                },
              })

              for (const citation of event.citations) {
                const source = toSourceMetadata(citation)

                if (isHttpUrl(citation.source_uri)) {
                  writer.write({
                    type: "source-url",
                    sourceId: source.sourceId,
                    url: citation.source_uri,
                    title: source.title,
                  })
                } else {
                  writer.write({
                    type: "source-document",
                    sourceId: source.sourceId,
                    mediaType: "text/plain",
                    title: source.title,
                    filename: source.filename || citation.chunk_id,
                  })
                }
              }
              startText()
              break
            case "text_delta":
              if (event.delta) await writeAnimatedText(event.delta)
              break
            case "complete": {
              const result = event.response
              writer.write({
                type: "message-metadata",
                messageMetadata: {
                  rag: {
                    requestId: result.request_id,
                    sessionId: result.session_id,
                    answerable: result.answerable,
                    executionStatus: result.execution_status,
                    intent: result.intent ?? null,
                    route: result.route ?? null,
                    sourceMode: result.source_mode ?? null,
                    candidateCount: result.candidate_count,
                    selectedCount: result.selected_count,
                    contractVersion: result.contract_version,
                    retrievalStatus: result.retrieval_status,
                    rerankStatus: result.rerank_status,
                    coverageStatus: result.coverage_status,
                    usedSourceIds: result.used_source_ids,
                    coveredFacetIds: result.covered_facet_ids,
                    missingFacetIds: result.missing_facet_ids,
                    nextAction: result.next_action,
                    missingInformation: result.missing_information,
                    clarificationOptions: result.clarification_options,
                    sources: result.citations.map(toSourceMetadata),
                  },
                  timing: {
                    questionAt: result.question_at,
                    answerAt: result.answer_at,
                    elapsedMs: result.elapsed_ms,
                  },
                },
              })
              if (!hasText) {
                await writeAnimatedText(responseText(result))
              }
              await flushAnimatedText()
              finishText()
              writer.write({ type: "finish-step" })
              writer.write({ type: "finish", finishReason: "stop" })
              return
            }
            case "error":
              finishText()
              writer.write({ type: "error", errorText: event.error })
              writer.write({ type: "finish-step" })
              writer.write({ type: "finish", finishReason: "error" })
              return
          }
        }

        throw new Error("FastAPI stream ended before completion")
      } catch (error) {
        finishText()
        writer.write({
          type: "error",
          errorText:
            error instanceof Error
              ? error.message
              : "Không thể đọc stream từ FastAPI backend.",
        })
        writer.write({ type: "finish-step" })
        writer.write({ type: "finish", finishReason: "error" })
      }
    },
  })

  return createUIMessageStreamResponse({ stream })
}
