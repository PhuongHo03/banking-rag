"use client"

import { type ChatUIMessage } from "@/tools"
import { AskUserPart } from "@/components/parts/ask-user-part"
import { GithubRepoPart } from "@/components/parts/github-repo-part"
import { SourcesPart } from "@/components/parts/sources-part"
import { TextPart } from "@/components/parts/text-part"
import { WebSearchPart } from "@/components/parts/web-search-part"
import { Bubble, BubbleContent } from "@/components/ui/bubble"
import { Message, MessageContent } from "@/components/ui/message"

function formatMessageTime(value: string | undefined) {
  if (!value) return null

  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return null

  return new Intl.DateTimeFormat("vi-VN", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).format(date)
}

function formatElapsedTime(value: number | undefined) {
  if (value === undefined || !Number.isFinite(value)) return null
  if (value < 1000) return `${Math.round(value)} ms`
  return `${(value / 1000).toFixed(1)} giây`
}

function formatTokenRate(
  message: ChatUIMessage,
  elapsedMs: number | undefined
) {
  if (
    message.role !== "assistant" ||
    elapsedMs === undefined ||
    !Number.isFinite(elapsedMs) ||
    elapsedMs <= 0
  ) {
    return null
  }

  const text = message.parts
    .filter((part) => part.type === "text")
    .map((part) => part.text)
    .join("")
    .trim()
  if (!text) return null

  // The backend uses the same conservative estimate for Vietnamese text
  // while the model usage is not exposed by the streaming endpoint yet.
  const estimatedTokens = Math.max(1, Math.ceil(text.length / 2))
  const tokensPerSecond = estimatedTokens / (elapsedMs / 1000)
  if (!Number.isFinite(tokensPerSecond)) return null

  const formattedRate =
    tokensPerSecond >= 100
      ? Math.round(tokensPerSecond).toString()
      : tokensPerSecond.toFixed(1)
  return `~${formattedRate} tokens/s`
}

function MessageTiming({
  message,
  isStreaming,
}: {
  message: ChatUIMessage
  isStreaming: boolean
}) {
  if (isStreaming) return null

  const timing = message.metadata?.timing
  const timestamp = formatMessageTime(
    message.role === "assistant"
      ? (timing?.answerAt ?? timing?.createdAt)
      : (timing?.questionAt ?? timing?.createdAt)
  )
  const elapsed =
    message.role === "assistant" ? formatElapsedTime(timing?.elapsedMs) : null
  const tokenRate = formatTokenRate(message, timing?.elapsedMs)

  if (!timestamp && !elapsed && !tokenRate) return null

  return (
    <div
      className="px-1.5 text-[11px] text-muted-foreground/70"
      title={tokenRate ? "Tốc độ token ước tính" : undefined}
    >
      {timestamp}
      {timestamp && elapsed ? " · " : ""}
      {elapsed ? `xử lý ${elapsed}` : ""}
      {tokenRate ? `${timestamp || elapsed ? " · " : ""}${tokenRate}` : ""}
    </div>
  )
}

export function ChatMessage({
  message,
  isStreaming = false,
  isBusy = false,
}: {
  message: ChatUIMessage
  isStreaming?: boolean
  isBusy?: boolean
}) {
  if (message.role === "user") {
    return (
      <Message align="end">
        <MessageContent>
          <Bubble align="end" variant="muted">
            <BubbleContent>
              {message.parts
                .filter((part) => part.type === "text")
                .map((part) => part.text)
                .join("")}
            </BubbleContent>
          </Bubble>
          <MessageTiming message={message} isStreaming={isStreaming} />
        </MessageContent>
      </Message>
    )
  }

  return (
    <Message align="start">
      <MessageContent>
        {message.parts.map((part, index) => {
          switch (part.type) {
            case "text":
              return <TextPart key={index} part={part} isStreaming={isStreaming} />
            case "tool-github_repo":
              return <GithubRepoPart key={part.toolCallId} part={part} />
            case "tool-ask_user":
              return <AskUserPart key={part.toolCallId} part={part} />
            case "tool-web_search":
              return <WebSearchPart key={part.toolCallId} part={part} />
            default:
              return null
          }
        })}
        {!isStreaming && <SourcesPart message={message} disabled={isBusy} />}
        <MessageTiming message={message} isStreaming={isStreaming} />
      </MessageContent>
    </Message>
  )
}
