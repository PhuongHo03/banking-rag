import { type InferUITools, type UIDataTypes, type UIMessage } from "ai"

import { askUser } from "./ask_user"
import { githubRepo } from "./github_repo"
import { getWebSearch } from "./web_search"

const baseTools = {
  github_repo: githubRepo,
  ask_user: askUser,
}

export type ChatTimingMetadata = {
  createdAt?: string
  questionAt?: string
  answerAt?: string
  elapsedMs?: number
}

export type ChatSourceMetadata = {
  sourceId: string
  chunkId: string
  documentId: string
  title: string
  sourceUri?: string | null
  filename?: string | null
  pageNumber?: number | null
  sectionPath?: string[]
  snippet?: string | null
  score?: number
}

export type ChatRagMetadata = {
  contractVersion?: string
  requestId?: string
  sessionId?: string
  answerable?: boolean
  executionStatus?: "ok" | "timeout" | "error" | "truncated" | "cancelled"
  intent?: string | null
  route?: "rag" | "direct" | "clarify" | "unsupported" | null
  sourceMode?: "conversation" | "documents" | "system_catalog" | null
  candidateCount?: number
  selectedCount?: number
  missingInformation?: string[]
  clarificationOptions?: string[]
  coverageStatus?: "complete" | "partial" | "no_evidence" | "conflicting" | "unknown"
  usedSourceIds?: string[]
  coveredFacetIds?: string[]
  missingFacetIds?: string[]
  retrievalStatus?: "ok" | "empty" | "degraded" | "error"
  rerankStatus?: "ok" | "skipped" | "degraded" | "timeout" | "error"
  nextAction?: Record<string, unknown> | null
  sources?: ChatSourceMetadata[]
}

export type ChatMessageMetadata = {
  rag?: ChatRagMetadata
  timing?: ChatTimingMetadata
}

export function getTools(modelId: string) {
  const webSearch = getWebSearch(modelId)
  return webSearch ? { ...baseTools, web_search: webSearch } : baseTools
}

export type ChatUIMessage = UIMessage<
  ChatMessageMetadata,
  UIDataTypes,
  InferUITools<typeof baseTools> & {
    web_search: {
      input: { query?: string }
      output: unknown
    }
  }
>

export type ChatMessagePart = ChatUIMessage["parts"][number]

export type TextMessagePart = Extract<ChatMessagePart, { type: "text" }>

export type SourceUrlPart = Extract<ChatMessagePart, { type: "source-url" }>

export type SourceDocumentPart = Extract<
  ChatMessagePart,
  { type: "source-document" }
>

export type GithubRepoToolPart = Extract<
  ChatMessagePart,
  { type: "tool-github_repo" }
>

export type AskUserToolPart = Extract<
  ChatMessagePart,
  { type: "tool-ask_user" }
>

export type WebSearchToolPart = Extract<
  ChatMessagePart,
  { type: "tool-web_search" }
>
