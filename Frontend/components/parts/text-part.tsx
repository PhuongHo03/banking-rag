"use client"

import * as React from "react"
import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"

import {
  MarkdownCode,
  MarkdownPre,
  rehypeInlineCodeProperty,
} from "@/components/markdown-code"
import { type TextMessagePart } from "@/tools"

const STREAM_QUIET_MS = 900

function normalizeEscapedMarkdown(text: string): string {
  // Some streamed answers contain a second-escaped JSON newline (the literal
  // characters "\\n") instead of an actual newline. ReactMarkdown cannot
  // recognize paragraphs and lists until those presentation-only escapes are
  // normalized. Also recover the common over-escaped emphasis markers that
  // otherwise appear literally as \*\*text\*\*. Keep this narrow so ordinary
  // backslashes in the answer are not changed.
  return text
    .replace(/\\r\\n/g, "\n")
    .replace(/\\n/g, "\n")
    .replace(/\\r/g, "\n")
    .replace(/\\([*_~])/g, "$1")
}

function prepareStreamingMarkdown(text: string): string {
  let prepared = text

  // A model can send the next numbered item before its newline arrives in a
  // later delta. Add a render-only break so the list is visible immediately;
  // the actual message text remains unchanged.
  prepared = prepared.replace(/\s+(?=\d{1,2}\.\s+\*\*)/g, "\n\n")

  // Markdown parsers quite reasonably wait for closing markers. Temporarily
  // balance markers at the render boundary so an in-progress bold phrase is
  // styled instead of exposing raw ** characters. These markers are only in
  // the derived preview and disappear when the next delta completes them.
  if ((prepared.match(/\*\*/g)?.length ?? 0) % 2 === 1) {
    prepared += "**"
  }

  const fenceCount = prepared.match(/```/g)?.length ?? 0
  if (fenceCount % 2 === 1) {
    prepared += "\n```"
  }

  const inlineCode = prepared.replace(/```/g, "")
  if ((inlineCode.match(/(?<!`)`(?!`)/g)?.length ?? 0) % 2 === 1) {
    prepared += "`"
  }

  return prepared
}

export function TextPart({
  part,
  isStreaming = false,
}: {
  part: TextMessagePart
  isStreaming?: boolean
}) {
  const [quietText, setQuietText] = React.useState<string | null>(null)

  React.useEffect(() => {
    if (!isStreaming || !part.text.trim()) return

    const streamedText = part.text
    const timer = window.setTimeout(() => {
      setQuietText(streamedText)
    }, STREAM_QUIET_MS)

    return () => window.clearTimeout(timer)
  }, [isStreaming, part.text])

  const streamQuiet = isStreaming && quietText === part.text

  if (!part.text.trim()) {
    return null
  }

  const normalizedText = normalizeEscapedMarkdown(part.text)
  const markdownText = isStreaming
    ? prepareStreamingMarkdown(normalizedText)
    : normalizedText

  return (
    <div
      className={`typeset typeset-docs px-1.5${
        isStreaming
          ? ` stream-answer stream-answer-live${
              streamQuiet ? " stream-answer-quiet" : ""
            }`
          : ""
      }`}
      aria-live={isStreaming ? "polite" : undefined}
    >
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeInlineCodeProperty]}
        components={{
          code: MarkdownCode,
          pre: MarkdownPre,
        }}
      >
        {markdownText}
      </ReactMarkdown>
      {isStreaming && (
        <span className="stream-answer-cursor" aria-hidden="true" />
      )}
    </div>
  )
}
