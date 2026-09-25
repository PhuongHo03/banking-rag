"use client"

import * as React from "react"
import {
  CheckIcon,
  LandmarkIcon,
  Loader2Icon,
  LibraryBigIcon,
  MoreHorizontalIcon,
  PencilIcon,
  PlusIcon,
  SearchIcon,
  SearchXIcon,
  Trash2Icon,
  XIcon,
} from "lucide-react"

import {
  compactSessionTitle,
  type ChatSessionSummary,
  formatSessionTime,
  groupChatSessions,
} from "@/lib/chat-history"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"

export function ChatHistorySidebar({
  sessions,
  activeSessionId,
  isBusy,
  isLoading,
  loadingSessionId,
  onNewChat,
  onOpenLibrary,
  libraryActive,
  onSelect,
  onDelete,
  onRename,
}: {
  sessions: ChatSessionSummary[]
  activeSessionId: string
  isBusy: boolean
  isLoading: boolean
  loadingSessionId: string | null
  onNewChat: () => void
  onOpenLibrary: () => void
  libraryActive: boolean
  onSelect: (session: ChatSessionSummary) => void
  onDelete: (session: ChatSessionSummary) => void
  onRename: (session: ChatSessionSummary, title: string) => Promise<boolean>
}) {
  const [query, setQuery] = React.useState("")
  const [actionSessionId, setActionSessionId] = React.useState<string | null>(
    null
  )
  const [editingSessionId, setEditingSessionId] = React.useState<string | null>(
    null
  )
  const [editingTitle, setEditingTitle] = React.useState("")
  const [renamePendingId, setRenamePendingId] = React.useState<string | null>(
    null
  )
  const searchInputRef = React.useRef<HTMLInputElement>(null)
  const renameInputRef = React.useRef<HTMLInputElement>(null)

  React.useEffect(() => {
    if (!editingSessionId) return

    const frame = window.requestAnimationFrame(() => {
      renameInputRef.current?.focus()
      renameInputRef.current?.select()
    })
    return () => window.cancelAnimationFrame(frame)
  }, [editingSessionId])

  React.useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (isBusy) return
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault()
        searchInputRef.current?.focus()
      }
    }

    window.addEventListener("keydown", onKeyDown)
    return () => window.removeEventListener("keydown", onKeyDown)
  }, [isBusy])

  React.useEffect(() => {
    if (!actionSessionId) return

    function closeActions(event: PointerEvent) {
      if (
        event.target instanceof Element &&
        event.target.closest("[data-history-actions]")
      ) {
        return
      }
      setActionSessionId(null)
    }

    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape") setActionSessionId(null)
    }

    document.addEventListener("pointerdown", closeActions)
    window.addEventListener("keydown", closeOnEscape)
    return () => {
      document.removeEventListener("pointerdown", closeActions)
      window.removeEventListener("keydown", closeOnEscape)
    }
  }, [actionSessionId])

  const filteredSessions = React.useMemo(() => {
    const normalizedQuery = query.trim().toLocaleLowerCase("vi-VN")
    if (!normalizedQuery) return sessions

    return sessions.filter((session) =>
      (session.title || "Phiên chat không có tiêu đề")
        .toLocaleLowerCase("vi-VN")
        .includes(normalizedQuery)
    )
  }, [query, sessions])

  const sessionGroups = React.useMemo(
    () => groupChatSessions(filteredSessions),
    [filteredSessions]
  )

  function beginRename(session: ChatSessionSummary) {
    setActionSessionId(null)
    setEditingSessionId(session.session_id)
    setEditingTitle(session.title || "")
  }

  function cancelRename() {
    if (renamePendingId) return
    setEditingSessionId(null)
    setEditingTitle("")
  }

  async function submitRename(
    event: React.FormEvent<HTMLFormElement>,
    session: ChatSessionSummary
  ) {
    event.preventDefault()
    const title = editingTitle.trim()
    if (!title || renamePendingId) return

    setRenamePendingId(session.session_id)
    const renamed = await onRename(session, title)
    setRenamePendingId(null)
    if (renamed) {
      setEditingSessionId(null)
      setEditingTitle("")
    }
  }

  return (
    <aside className="history-sidebar hidden min-h-0 w-[252px] shrink-0 flex-col overflow-hidden rounded-[22px] border md:flex">
      <div className="border-b border-white/8 px-3 pt-3 pb-3">
        <div className="flex items-center gap-2 px-1">
          <span
            className="flex size-8 shrink-0 items-center justify-center rounded-xl bg-primary/15 text-primary ring-1 ring-primary/20"
            aria-hidden="true"
          >
            <LandmarkIcon className="size-4" />
          </span>
          <div className="min-w-0 flex-1">
            <p className="truncate text-[13px] font-semibold tracking-[-0.01em]">
              Personal Banking Assistant
            </p>
            <p className="truncate text-[10px] text-muted-foreground">
              Lịch sử phiên chat
            </p>
          </div>
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            className="size-7 rounded-lg text-muted-foreground hover:text-foreground"
            aria-label="Tạo chat mới"
            title="Tạo chat mới"
            onClick={onNewChat}
            disabled={isBusy}
          >
            <PlusIcon />
          </Button>
        </div>

        <div className="relative mt-3">
          <SearchIcon className="pointer-events-none absolute top-1/2 left-2.5 size-3 -translate-y-1/2 text-muted-foreground" />
          <Input
            ref={searchInputRef}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Tìm kiếm cuộc trò chuyện"
            aria-label="Tìm kiếm cuộc trò chuyện"
            disabled={isBusy}
            className="h-8 rounded-[10px] border-white/6 bg-muted/45 pr-14 pl-8 text-[11px] shadow-none focus-visible:bg-background"
          />
          {query ? (
            <Button
              type="button"
              variant="ghost"
              size="icon-xs"
              className="absolute top-1/2 right-1 size-6 -translate-y-1/2 rounded-lg"
              aria-label="Xóa tìm kiếm"
              onClick={() => setQuery("")}
              disabled={isBusy}
            >
              <XIcon />
            </Button>
          ) : (
            <kbd className="pointer-events-none absolute top-1/2 right-2 -translate-y-1/2 rounded-md border bg-background/60 px-1.5 py-0.5 text-[10px] text-muted-foreground">
              ⌘K
            </kbd>
          )}
        </div>

        <button
          type="button"
          className={`mt-3 flex w-full items-center gap-2 rounded-xl px-2.5 py-2 text-left text-xs transition-colors focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none ${
            libraryActive
              ? "bg-primary/10 text-foreground"
              : "text-muted-foreground hover:bg-white/5 hover:text-foreground"
          }`}
          aria-current={libraryActive ? "page" : undefined}
          onClick={onOpenLibrary}
          disabled={isBusy}
        >
          <LibraryBigIcon className="size-3.5" />
          <span className="font-medium">Thư viện</span>
          <span className="ml-auto text-[10px] text-muted-foreground">Tài liệu</span>
        </button>
      </div>

      <div className="flex min-h-0 flex-1 flex-col">
        <div className="flex items-center justify-between px-4 pt-4 pb-1">
          <p className="text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">
            Cuộc trò chuyện
          </p>
          <span className="text-[11px] text-muted-foreground tabular-nums">
            {query
              ? `${filteredSessions.length}/${sessions.length}`
              : sessions.length}
          </span>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-3">
          {isLoading && sessions.length === 0 ? (
            <div className="flex items-center gap-2 px-3 py-6 text-xs text-muted-foreground">
              <Loader2Icon className="size-3.5 animate-spin" />
              Đang tải lịch sử…
            </div>
          ) : sessionGroups.length === 0 ? (
            <div className="flex flex-col items-center px-4 py-12 text-center">
              {query ? (
              <SearchXIcon className="mb-3 size-4 text-muted-foreground" />
            ) : (
                <span
                  className="mb-3 flex size-10 items-center justify-center rounded-2xl bg-primary/10 text-primary ring-1 ring-primary/15"
                  aria-hidden="true"
                >
                  <LandmarkIcon className="size-5" />
                </span>
              )}
              <p className="text-xs font-medium">
                {query
                  ? "Không tìm thấy cuộc trò chuyện"
                  : "Chưa có cuộc trò chuyện"}
              </p>
              <p className="mt-1 text-[11px] leading-relaxed text-muted-foreground">
                {query
                  ? "Thử tìm bằng một từ khóa khác."
                  : "Các cuộc trò chuyện của bạn sẽ xuất hiện ở đây."}
              </p>
            </div>
          ) : (
            <div className="space-y-4 pt-2">
              {sessionGroups.map((group) => (
                <section
                  key={group.label}
                  aria-labelledby={`history-${group.label}`}
                >
                  <h2
                    id={`history-${group.label}`}
                    className="px-2 pb-1.5 text-[10px] font-medium tracking-[0.08em] text-muted-foreground uppercase"
                  >
                    {group.label}
                  </h2>
                  <div className="space-y-0.5" role="list">
                    {group.sessions.map((session) => {
                      const selected = session.session_id === activeSessionId
                      const loading = loadingSessionId === session.session_id
                      const fullTitle =
                        session.title || "Phiên chat không có tiêu đề"
                      const title = compactSessionTitle(fullTitle)
                      const questionCount = Math.max(
                        1,
                        Math.ceil(session.message_count / 2)
                      )

                      return (
                        <div
                          key={session.session_id}
                          role="listitem"
                          className={`history-session group relative flex min-w-0 items-center rounded-[13px] transition-colors ${
                            selected
                              ? "history-session-selected"
                              : "hover:bg-white/5"
                          }`}
                        >
                          {editingSessionId === session.session_id ? (
                            <form
                              id={`rename-session-${session.session_id}`}
                              className="flex min-w-0 flex-1 items-center gap-2 px-2.5 py-1.5"
                              onSubmit={(event) => void submitRename(event, session)}
                            >
                              <span
                                className="session-glyph shrink-0"
                                aria-hidden="true"
                              />
                              <input
                                ref={renameInputRef}
                                value={editingTitle}
                                onChange={(event) => setEditingTitle(event.target.value)}
                                onKeyDown={(event) => {
                                  if (event.key === "Escape") cancelRename()
                                }}
                                maxLength={500}
                                disabled={
                                  isBusy ||
                                  renamePendingId === session.session_id
                                }
                                aria-label="Tên cuộc trò chuyện"
                                className="h-7 min-w-0 flex-1 rounded-lg border border-primary/40 bg-background/70 px-2 text-[11px] outline-none transition focus:border-primary focus:ring-2 focus:ring-primary/20 disabled:opacity-70"
                              />
                            </form>
                          ) : (
                            <button
                              type="button"
                              className="min-w-0 flex-1 px-2.5 py-2 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset disabled:cursor-wait disabled:opacity-70"
                              onClick={() => onSelect(session)}
                              disabled={loading || isBusy}
                              aria-current={selected ? "page" : undefined}
                              title={fullTitle}
                            >
                              <span className="flex min-w-0 items-start gap-2">
                                {loading ? (
                                  <Loader2Icon className="mt-0.5 size-3 shrink-0 animate-spin text-muted-foreground" />
                                ) : (
                                  <span className="session-glyph mt-1 shrink-0" aria-hidden="true" />
                                )}
                                <span className="min-w-0 flex-1">
                                  <span
                                    className={`line-clamp-1 block text-[12px] leading-snug tracking-[-0.01em] ${
                                      selected ? "font-medium" : "font-normal"
                                    }`}
                                  >
                                    {title}
                                  </span>
                                  <span className="mt-1 flex items-center gap-1 text-[9px] text-muted-foreground/80">
                                    <span>
                                      {formatSessionTime(
                                        session.last_message_at ??
                                          session.updated_at
                                      )}
                                    </span>
                                    <span aria-hidden="true">·</span>
                                    <span>{questionCount} lượt hỏi</span>
                                  </span>
                                </span>
                              </span>
                            </button>
                          )}
                          <div
                            className="relative mr-1.5 shrink-0"
                            data-history-actions
                          >
                            {editingSessionId === session.session_id ? (
                              <div className="flex items-center gap-0.5">
                                <Button
                                  type="submit"
                                  form={`rename-session-${session.session_id}`}
                                  variant="ghost"
                                  size="icon-xs"
                                  className="size-7 rounded-lg text-primary hover:bg-primary/10 hover:text-primary"
                                  aria-label="Lưu tên cuộc trò chuyện"
                                  title="Lưu"
                                  disabled={
                                    isBusy ||
                                    !editingTitle.trim() ||
                                    Boolean(renamePendingId)
                                  }
                                >
                                  {renamePendingId === session.session_id ? (
                                    <Loader2Icon className="animate-spin" />
                                  ) : (
                                    <CheckIcon />
                                  )}
                                </Button>
                                <Button
                                  type="button"
                                  variant="ghost"
                                  size="icon-xs"
                                  className="size-7 rounded-lg text-muted-foreground hover:text-foreground"
                                  aria-label="Hủy đổi tên"
                                  title="Hủy"
                                  onClick={cancelRename}
                                  disabled={isBusy || Boolean(renamePendingId)}
                                >
                                  <XIcon />
                                </Button>
                              </div>
                            ) : (
                              <>
                                <Button
                                  type="button"
                                  variant="ghost"
                                  size="icon-xs"
                                  className="size-7 rounded-lg text-muted-foreground opacity-0 transition-opacity group-hover:opacity-100 focus:opacity-100 focus-visible:opacity-100"
                                  aria-label={`Tùy chọn cho ${title}`}
                                  title="Tùy chọn cuộc trò chuyện"
                                  disabled={isBusy}
                                  onClick={() =>
                                    setActionSessionId((current) =>
                                      current === session.session_id
                                        ? null
                                        : session.session_id
                                    )
                                  }
                                >
                                  <MoreHorizontalIcon />
                                </Button>
                                {actionSessionId === session.session_id && (
                                  <div className="absolute top-8 right-0 z-20 min-w-40 rounded-xl border bg-popover p-1 text-popover-foreground shadow-lg">
                                    <button
                                      type="button"
                                      className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs outline-none hover:bg-accent focus-visible:bg-accent"
                                      disabled={isBusy}
                                      onClick={() => beginRename(session)}
                                    >
                                      <PencilIcon className="size-3.5" />
                                      Đổi tên
                                    </button>
                                    <div className="my-1 border-t border-border/70" />
                                    <button
                                      type="button"
                                      className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs text-destructive outline-none hover:bg-destructive/10 focus-visible:bg-destructive/10"
                                      disabled={isBusy}
                                      onClick={() => {
                                        setActionSessionId(null)
                                        onDelete(session)
                                      }}
                                    >
                                      <Trash2Icon className="size-3.5" />
                                      Xóa cuộc trò chuyện
                                    </button>
                                  </div>
                                )}
                              </>
                            )}
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </section>
              ))}
            </div>
          )}
        </div>
      </div>
    </aside>
  )
}
