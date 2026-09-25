import {
  type ChatMessageMetadata,
  type ChatSourceMetadata,
  type ChatTimingMetadata,
  type ChatUIMessage,
} from "@/tools"

export type ChatSessionSummary = {
  session_id: string
  title: string | null
  created_at: string
  updated_at: string
  last_message_at: string | null
  message_count: number
}

export type ChatCitation = {
  chunk_id: string
  document_id: string
  title: string | null
  source_uri: string | null
  filename: string | null
  page_number: number | null
  section_path: string[]
  snippet: string | null
  score: number
}

export type ChatHistoryMessage = {
  message_id: string
  request_id: string | null
  sequence_no: number
  role: "user" | "assistant"
  content: string
  answerable: boolean | null
  metadata: Record<string, unknown>
  created_at: string
  citations: ChatCitation[]
}

export type ChatSessionDetail = ChatSessionSummary & {
  messages: ChatHistoryMessage[]
}

export type ChatSessionListResponse = {
  sessions: ChatSessionSummary[]
  total: number
  limit: number
  offset: number
}

function historyTiming(
  metadata: Record<string, unknown>,
  createdAt: string,
  role: ChatHistoryMessage["role"]
): ChatTimingMetadata {
  const raw = metadata.timing
  const timing =
    raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {}

  return {
    createdAt,
    questionAt:
      typeof timing.question_at === "string"
        ? timing.question_at
        : role === "user"
          ? createdAt
          : undefined,
    answerAt:
      typeof timing.answer_at === "string"
        ? timing.answer_at
        : role === "assistant"
          ? createdAt
          : undefined,
    elapsedMs:
      typeof timing.elapsed_ms === "number" ? timing.elapsed_ms : undefined,
  }
}

function missingInformation(metadata: Record<string, unknown>): string[] {
  return Array.isArray(metadata.missing_information)
    ? metadata.missing_information.filter(
        (item): item is string => typeof item === "string"
      )
    : []
}

function visibleHistoryContent(message: ChatHistoryMessage): string {
  if (message.role !== "user") {
    // Older responses could persist a model placeholder as a standalone
    // trailing line when follow_up_question was returned as "null".
    if (/^(?:null|none)$/iu.test(message.content.trim())) return ""
    return message.content.replace(/\r?\n\s*(?:null|none)\s*$/iu, "").trimEnd()
  }

  // Backward compatibility for exchanges saved before previous_question was
  // separated from the visible question. Those records contain the internal
  // wrapper, but the UI should show only what the user actually typed.
  const prefix = "Câu hỏi trước:"
  const marker = "Thông tin bổ sung của người dùng:"
  if (!message.content.startsWith(prefix)) return message.content

  const markerIndex = message.content.indexOf(marker)
  if (markerIndex < prefix.length) return message.content

  return message.content.slice(markerIndex + marker.length).trim()
}

export type ChatSessionGroup = {
  label: string
  sessions: ChatSessionSummary[]
}

export function historyMessageToUIMessage(
  message: ChatHistoryMessage
): ChatUIMessage {
  const parts: ChatUIMessage["parts"] = [
    { type: "text", text: visibleHistoryContent(message) },
  ]

  const sources: ChatSourceMetadata[] = []

  const storedRoute =
    typeof message.metadata.route === "string"
      ? message.metadata.route
      : undefined
  const storedIntent =
    typeof message.metadata.intent === "string"
      ? message.metadata.intent
      : undefined
  const storedSourceMode =
    typeof message.metadata.source_mode === "string"
      ? message.metadata.source_mode
      : undefined
  const storedCoverageStatus =
    message.metadata.coverage_status === "complete" ||
    message.metadata.coverage_status === "partial" ||
    message.metadata.coverage_status === "no_evidence" ||
    message.metadata.coverage_status === "conflicting" ||
    message.metadata.coverage_status === "unknown"
      ? message.metadata.coverage_status
      : undefined
  const storedUsedSourceIds = Array.isArray(message.metadata.used_source_ids)
    ? message.metadata.used_source_ids.filter(
        (item): item is string => typeof item === "string"
      )
    : undefined
  const storedCoveredFacetIds = Array.isArray(message.metadata.covered_facet_ids)
    ? message.metadata.covered_facet_ids.filter(
        (item): item is string => typeof item === "string"
      )
    : undefined
  const storedMissingFacetIds = Array.isArray(message.metadata.missing_facet_ids)
    ? message.metadata.missing_facet_ids.filter(
        (item): item is string => typeof item === "string"
      )
    : undefined
  const canShowStoredSources =
    storedIntent !== "greeting" &&
    storedRoute !== "direct" &&
    storedRoute !== "clarify" &&
    storedRoute !== "unsupported" &&
    storedSourceMode !== "conversation" &&
    storedSourceMode !== "system_catalog"

  if (message.role === "assistant" && canShowStoredSources) {
    for (const citation of message.citations) {
      const sourceId = `${citation.document_id}:${citation.chunk_id}`
      const title = citation.title || citation.document_id
      parts.push({
        type: "source-document",
        sourceId,
        mediaType: "text/plain",
        title,
        filename: citation.filename || citation.chunk_id,
      })
      sources.push({
        sourceId,
        chunkId: citation.chunk_id,
        documentId: citation.document_id,
        title,
        sourceUri: citation.source_uri,
        filename: citation.filename,
        pageNumber: citation.page_number,
        sectionPath: citation.section_path,
        snippet: citation.snippet,
        score: citation.score,
      })
    }
  }

  if (message.role === "assistant") {
    return {
      id: message.message_id,
      role: message.role,
      parts,
      metadata: {
        rag: {
          contractVersion:
            typeof message.metadata.contract_version === "string"
              ? message.metadata.contract_version
              : undefined,
          answerable: message.answerable !== false,
          executionStatus:
            message.metadata.execution_status === "ok" ||
            message.metadata.execution_status === "timeout" ||
            message.metadata.execution_status === "error" ||
            message.metadata.execution_status === "truncated" ||
            message.metadata.execution_status === "cancelled"
              ? message.metadata.execution_status
              : undefined,
          intent: storedIntent ?? null,
          route:
            storedRoute === "rag" ||
            storedRoute === "direct" ||
            storedRoute === "clarify" ||
            storedRoute === "unsupported"
              ? storedRoute
              : null,
          sourceMode:
            storedSourceMode === "conversation" ||
            storedSourceMode === "documents" ||
            storedSourceMode === "system_catalog"
              ? storedSourceMode
              : null,
          missingInformation: missingInformation(message.metadata),
          coverageStatus: storedCoverageStatus,
          usedSourceIds: storedUsedSourceIds,
          coveredFacetIds: storedCoveredFacetIds,
          missingFacetIds: storedMissingFacetIds,
          retrievalStatus:
            message.metadata.retrieval_status === "ok" ||
            message.metadata.retrieval_status === "empty" ||
            message.metadata.retrieval_status === "degraded" ||
            message.metadata.retrieval_status === "error"
              ? message.metadata.retrieval_status
              : undefined,
          rerankStatus:
            message.metadata.rerank_status === "ok" ||
            message.metadata.rerank_status === "skipped" ||
            message.metadata.rerank_status === "degraded" ||
            message.metadata.rerank_status === "timeout" ||
            message.metadata.rerank_status === "error"
              ? message.metadata.rerank_status
              : undefined,
          nextAction:
            message.metadata.next_action &&
            typeof message.metadata.next_action === "object"
              ? (message.metadata.next_action as Record<string, unknown>)
              : null,
          sources,
        },
        timing: historyTiming(
          message.metadata,
          message.created_at,
          message.role
        ),
      },
    }
  }

  return {
    id: message.message_id,
    role: message.role,
    parts,
    metadata: {
      timing: historyTiming(message.metadata, message.created_at, message.role),
    } satisfies ChatMessageMetadata,
  }
}

export function formatSessionDate(value: string | null) {
  if (!value) return "Chưa có tin nhắn"
  return new Intl.DateTimeFormat("vi-VN", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(value))
}

function startOfDay(value: Date) {
  return new Date(value.getFullYear(), value.getMonth(), value.getDate())
}

function daysBetween(first: Date, second: Date) {
  return Math.floor(
    (startOfDay(first).getTime() - startOfDay(second).getTime()) /
      (1000 * 60 * 60 * 24)
  )
}

export function formatSessionTime(value: string | null) {
  if (!value) return "Chưa có tin nhắn"

  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return "Chưa có tin nhắn"
  const daysAgo = daysBetween(new Date(), date)

  if (daysAgo === 0) {
    return new Intl.DateTimeFormat("vi-VN", {
      hour: "2-digit",
      minute: "2-digit",
    }).format(date)
  }

  if (daysAgo === 1) return "Hôm qua"
  if (daysAgo > 1 && daysAgo < 7) return `${daysAgo} ngày trước`

  return new Intl.DateTimeFormat("vi-VN", {
    day: "2-digit",
    month: "2-digit",
  }).format(date)
}

export function compactSessionTitle(value: string | null, maxChars = 54) {
  const title = (value || "Phiên chat không có tiêu đề").trim()
  if (title.length <= maxChars) return title

  const boundary = title.slice(0, maxChars - 1).lastIndexOf(" ")
  const end = boundary >= 24 ? boundary : maxChars - 1
  return `${title.slice(0, end).trimEnd()}…`
}

export function groupChatSessions(
  sessions: ChatSessionSummary[]
): ChatSessionGroup[] {
  const groups = new Map<string, ChatSessionSummary[]>()
  const labels = ["Hôm nay", "Hôm qua", "7 ngày qua", "Cũ hơn"]

  for (const session of sessions) {
    const date = session.last_message_at
      ? new Date(session.last_message_at)
      : new Date(session.updated_at)
    const daysAgo = daysBetween(new Date(), date)
    const label =
      daysAgo === 0
        ? labels[0]
        : daysAgo === 1
          ? labels[1]
          : daysAgo > 1 && daysAgo < 7
            ? labels[2]
            : labels[3]

    const group = groups.get(label) ?? []
    group.push(session)
    groups.set(label, group)
  }

  return labels.flatMap((label) => {
    const group = groups.get(label)
    return group?.length ? [{ label, sessions: group }] : []
  })
}
