"use client"

import * as React from "react"
import { useChat } from "@ai-sdk/react"
import { lastAssistantMessageIsCompleteWithToolCalls } from "ai"

import {
  type ChatSessionDetail,
  type ChatSessionListResponse,
  type ChatSessionSummary,
  historyMessageToUIMessage,
} from "@/lib/chat-history"
import { type GatewayModel } from "@/lib/models"
import { ChatHistorySidebar } from "@/components/chat-history-sidebar"
import { ChatMessage } from "@/components/chat-message"
import { DocumentLibrary } from "@/components/document-library"
import { PromptForm } from "@/components/prompt-form"
import { QuestionCard } from "@/components/question-card"
import { Suggestions } from "@/components/suggestions"
import { type ChatUIMessage } from "@/tools"
import { useChatActivity } from "@/lib/chat-activity"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyTitle,
} from "@/components/ui/empty"
import {
  MessageScroller,
  MessageScrollerButton,
  MessageScrollerContent,
  MessageScrollerItem,
  MessageScrollerProvider,
  MessageScrollerViewport,
} from "@/components/ui/message-scroller"

function createSessionId() {
  const webCrypto = globalThis.crypto
  if (typeof webCrypto?.randomUUID === "function") {
    return webCrypto.randomUUID()
  }

  // crypto.randomUUID is restricted to secure contexts in some browsers.
  // LAN demos are commonly served over plain HTTP, where getRandomValues is
  // still available.
  if (typeof webCrypto?.getRandomValues === "function") {
    const bytes = new Uint8Array(16)
    webCrypto.getRandomValues(bytes)
    return `session-${Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("")}`
  }

  return `session-${Date.now()}-${Math.random().toString(36).slice(2)}`
}

export function Chat({ models }: { models: GatewayModel[] }) {
  const { setBusy } = useChatActivity()
  const [model, setModel] = React.useState(models[0]?.id ?? "")
  const [activeSessionId, setActiveSessionId] = React.useState(() =>
    createSessionId()
  )
  const [initialMessages, setInitialMessages] = React.useState<ChatUIMessage[]>(
    []
  )
  const [sessions, setSessions] = React.useState<ChatSessionSummary[]>([])
  const [historyLoading, setHistoryLoading] = React.useState(true)
  const [historyError, setHistoryError] = React.useState<string | null>(null)
  const [loadingSessionId, setLoadingSessionId] = React.useState<string | null>(
    null
  )
  const [activeView, setActiveView] = React.useState<"chat" | "library">(
    "chat"
  )
  const refreshSessions = React.useCallback(async () => {
    try {
      setHistoryLoading(true)
      const response = await fetch("/api/chat/sessions?limit=50", {
        cache: "no-store",
      })
      const payload = (await response.json()) as
        ChatSessionListResponse | { error?: string }
      if (!response.ok) {
        throw new Error(
          "error" in payload && payload.error
            ? payload.error
            : "Không thể tải lịch sử chat."
        )
      }
      setSessions((payload as ChatSessionListResponse).sessions)
      setHistoryError(null)
    } catch (error) {
      setHistoryError(
        error instanceof Error ? error.message : "Không thể tải lịch sử chat."
      )
    } finally {
      setHistoryLoading(false)
    }
  }, [])

  React.useEffect(() => {
    const timer = window.setTimeout(() => {
      void refreshSessions()
    }, 0)
    return () => window.clearTimeout(timer)
  }, [refreshSessions])

  const { messages, sendMessage, status, stop, error, addToolOutput } =
    useChat<ChatUIMessage>({
      id: activeSessionId,
      messages: initialMessages,
      // Resume the conversation automatically once the user has answered the
      // ask_user questionnaire.
      sendAutomaticallyWhen: lastAssistantMessageIsCompleteWithToolCalls,
      onFinish: () => {
        void refreshSessions()
      },
    })

  const resolvedModel = models.some((m) => m.id === model)
    ? model
    : (models[0]?.id ?? "")

  const isBusy = status === "submitted" || status === "streaming"

  React.useEffect(() => {
    setBusy(isBusy)
  }, [isBusy, setBusy])

  React.useEffect(() => () => setBusy(false), [setBusy])

  function sendQuestion(text: string) {
    if (isBusy) return
    const questionAt = new Date().toISOString()
    sendMessage(
      {
        text,
        metadata: {
          timing: {
            createdAt: questionAt,
            questionAt,
          },
        },
      },
      {
        body: {
          model: resolvedModel,
          sessionId: activeSessionId,
        },
      }
    )
  }

  function startNewChat() {
    if (isBusy) return
    stop()
    setActiveView("chat")
    setInitialMessages([])
    setActiveSessionId(createSessionId())
    setHistoryError(null)
  }

  async function openSession(session: ChatSessionSummary) {
    if (isBusy) return
    setActiveView("chat")
    if (session.session_id === activeSessionId) return

    try {
      setLoadingSessionId(session.session_id)
      const response = await fetch(
        `/api/chat/sessions/${encodeURIComponent(session.session_id)}`,
        { cache: "no-store" }
      )
      const payload = (await response.json()) as
        ChatSessionDetail | { error?: string }
      if (!response.ok) {
        throw new Error(
          "error" in payload && payload.error
            ? payload.error
            : "Không thể tải session."
        )
      }

      const detail = payload as ChatSessionDetail
      setInitialMessages(detail.messages.map(historyMessageToUIMessage))
      setActiveSessionId(detail.session_id)
      setHistoryError(null)
    } catch (error) {
      setHistoryError(
        error instanceof Error ? error.message : "Không thể tải session."
      )
    } finally {
      setLoadingSessionId(null)
    }
  }

  async function deleteSession(session: ChatSessionSummary) {
    if (isBusy) return
    if (!window.confirm("Bạn có chắc muốn xóa session này không?")) return

    try {
      const response = await fetch(
        `/api/chat/sessions/${encodeURIComponent(session.session_id)}`,
        { method: "DELETE" }
      )
      if (!response.ok) {
        const payload = (await response.json().catch(() => null)) as {
          error?: string
        } | null
        throw new Error(payload?.error || "Không thể xóa session.")
      }

      setSessions((current) =>
        current.filter((item) => item.session_id !== session.session_id)
      )
      if (session.session_id === activeSessionId) startNewChat()
      setHistoryError(null)
    } catch (error) {
      setHistoryError(
        error instanceof Error ? error.message : "Không thể xóa session."
      )
    }
  }

  async function renameSession(
    session: ChatSessionSummary,
    title: string
  ): Promise<boolean> {
    if (isBusy) return false
    try {
      const response = await fetch(
        `/api/chat/sessions/${encodeURIComponent(session.session_id)}`,
        {
          method: "PATCH",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ title }),
        }
      )
      const payload = (await response.json().catch(() => null)) as
        | ChatSessionSummary
        | { error?: string }
        | null
      if (!response.ok) {
        throw new Error(
          payload && "error" in payload && payload.error
            ? payload.error
            : "Không thể đổi tên session."
        )
      }

      const updated = payload as ChatSessionSummary
      setSessions((current) =>
        current.map((item) =>
          item.session_id === session.session_id ? { ...item, ...updated } : item
        )
      )
      setHistoryError(null)
      return true
    } catch (error) {
      setHistoryError(
        error instanceof Error ? error.message : "Không thể đổi tên session."
      )
      return false
    }
  }

  const lastMessage = messages.at(-1)
  const assistantHasText =
    lastMessage?.role === "assistant" &&
    lastMessage.parts.some(
      (part) => part.type === "text" && part.text.trim().length > 0
    )
  const showThinking =
    isBusy &&
    (status === "submitted" ||
      (lastMessage?.role === "assistant" && !assistantHasText))
  const pendingQuestion =
    lastMessage?.role === "assistant"
      ? lastMessage.parts.find(
          (part): part is Extract<typeof part, { type: "tool-ask_user" }> =>
            part.type === "tool-ask_user" &&
            (part.state === "input-streaming" ||
              part.state === "input-available")
        )
      : undefined

  return (
    <div
      className="flex min-h-0 w-full flex-1 gap-4 px-3 pb-3 md:gap-5 md:px-4 md:pb-4 lg:px-6"
      aria-busy={isBusy}
    >
      <ChatHistorySidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        isBusy={isBusy}
        isLoading={historyLoading}
        loadingSessionId={loadingSessionId}
        onNewChat={startNewChat}
        onOpenLibrary={() => {
          if (!isBusy) setActiveView("library")
        }}
        libraryActive={activeView === "library"}
        onSelect={openSession}
        onDelete={deleteSession}
        onRename={renameSession}
      />

      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        {activeView === "library" ? (
          <DocumentLibrary
            onBackToChat={() => {
              if (!isBusy) setActiveView("chat")
            }}
            disabled={isBusy}
          />
        ) : (
          <>
        {historyError && (
          <Alert variant="destructive" className="mb-2">
            <AlertTitle>Lịch sử chat</AlertTitle>
            <AlertDescription>{historyError}</AlertDescription>
          </Alert>
        )}

        {messages.length === 0 ? (
          <div className="flex flex-1 items-center justify-center p-6">
            <Empty>
              <EmptyHeader>
                <EmptyTitle>What can I help with?</EmptyTitle>
                <EmptyDescription>
                  Ask about the indexed banking documents. Responses come from
                  the FastAPI RAG backend.
                </EmptyDescription>
              </EmptyHeader>
              <EmptyContent>
                <Suggestions onSelect={(prompt) => sendQuestion(prompt)} />
              </EmptyContent>
            </Empty>
          </div>
        ) : (
          <MessageScrollerProvider
            key={activeSessionId}
            autoScroll
            defaultScrollPosition="end"
            scrollEdgeThreshold={120}
          >
            <MessageScroller className="flex-1">
              <MessageScrollerViewport>
                <MessageScrollerContent className="mx-auto flex w-full max-w-2xl flex-col gap-6 px-6 py-6">
                  {messages.map((message) => (
                    <MessageScrollerItem
                      key={message.id}
                      messageId={message.id}
                      scrollAnchor={message.role === "user"}
                    >
                      <ChatMessage
                        message={message}
                        isStreaming={isBusy && message.id === lastMessage?.id}
                        isBusy={isBusy}
                      />
                    </MessageScrollerItem>
                  ))}
                  {showThinking && (
                    <MessageScrollerItem messageId="thinking">
                      <div className="thinking-indicator" aria-live="polite">
                        <span className="thinking-orb" aria-hidden="true" />
                        <span>Đang tìm câu trả lời</span>
                        <span className="thinking-dots" aria-hidden="true">
                          <i />
                          <i />
                          <i />
                        </span>
                      </div>
                    </MessageScrollerItem>
                  )}
                </MessageScrollerContent>
                {pendingQuestion && (
                  <QuestionCard
                    part={pendingQuestion}
                    onAnswer={(toolCallId, answer) =>
                      addToolOutput({
                        tool: "ask_user",
                        toolCallId,
                        output: answer,
                        options: {
                          body: {
                            model: resolvedModel,
                            sessionId: activeSessionId,
                          },
                        },
                      })
                    }
                  />
                )}
              </MessageScrollerViewport>
              <MessageScrollerButton disabled={isBusy} />
            </MessageScroller>
          </MessageScrollerProvider>
        )}

        <div className="mx-auto flex w-full max-w-2xl flex-col gap-2 px-6 pb-6">
          {error && (
            <Alert variant="destructive">
              <AlertTitle>Request failed</AlertTitle>
              <AlertDescription>{error.message}</AlertDescription>
            </Alert>
          )}
          <PromptForm
            models={models}
            model={resolvedModel}
            onModelChange={setModel}
            isBusy={isBusy}
            onSubmit={sendQuestion}
            onStop={() => stop()}
          />
        </div>
          </>
        )}
      </div>
    </div>
  )
}
