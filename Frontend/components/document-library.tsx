"use client"

import * as React from "react"
import {
  ArrowLeftIcon,
  CheckCircle2Icon,
  ChevronRightIcon,
  CircleAlertIcon,
  FileTextIcon,
  FolderOpenIcon,
  Loader2Icon,
  RefreshCwIcon,
  SearchIcon,
  Trash2Icon,
  UploadCloudIcon,
  XIcon,
} from "lucide-react"

import {
  DOCUMENT_ACCEPT,
  documentTypeLabel,
  fileExtension,
  formatDocumentDate,
  formatDocumentSize,
  ingestionStatusLabel,
  sourceSystemLabel,
  type DocumentDetail,
  type DocumentLibraryItem,
  type DocumentLibraryResponse,
  type DocumentUploadResponse,
} from "@/lib/documents"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import {
  Drawer,
  DrawerClose,
  DrawerContent,
  DrawerDescription,
  DrawerHeader,
  DrawerTitle,
} from "@/components/ui/drawer"

type StatusFilter = "" | "active" | "archived" | "expired"

function getErrorMessage(payload: unknown, fallback: string) {
  if (!payload || typeof payload !== "object") return fallback
  const record = payload as { detail?: unknown; error?: unknown }
  if (typeof record.detail === "string" && record.detail) return record.detail
  if (typeof record.error === "string" && record.error) return record.error
  return fallback
}

function statusClasses(status: DocumentLibraryItem["ingestion_status"]) {
  if (status === "failed") {
    return "border-destructive/20 bg-destructive/10 text-destructive"
  }
  if (status === "processing") {
    return "border-amber-500/20 bg-amber-500/10 text-amber-500"
  }
  return "border-emerald-500/20 bg-emerald-500/10 text-emerald-500"
}

function DocumentIcon({ fileName }: { fileName: string }) {
  const extension = fileExtension(fileName)
  const tone =
    extension === "PDF"
      ? "bg-rose-500/10 text-rose-400"
      : extension === "DOCX"
        ? "bg-sky-500/10 text-sky-400"
        : extension === "CSV" || extension === "JSON"
          ? "bg-emerald-500/10 text-emerald-400"
          : "bg-primary/10 text-primary"

  return (
    <span className={`flex size-10 shrink-0 items-center justify-center rounded-xl ${tone}`}>
      <FileTextIcon className="size-5" />
    </span>
  )
}

function DocumentCard({
  document,
  onOpen,
  disabled = false,
}: {
  document: DocumentLibraryItem
  onOpen: () => void
  disabled?: boolean
}) {
  return (
    <button
      type="button"
      className="group flex w-full items-center gap-3 rounded-2xl border border-border/70 bg-card/65 px-4 py-3.5 text-left transition-all hover:border-primary/30 hover:bg-card focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
      onClick={onOpen}
      disabled={disabled}
    >
      <DocumentIcon fileName={document.file_name} />
      <span className="min-w-0 flex-1">
        <span className="flex min-w-0 items-center gap-2">
          <span className="truncate text-sm font-medium">{document.file_name}</span>
          <span
            className={`hidden shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium sm:inline-flex ${statusClasses(document.ingestion_status)}`}
          >
            {ingestionStatusLabel(document.ingestion_status)}
          </span>
        </span>
        <span className="mt-1 block truncate text-xs text-muted-foreground">
          {document.title}
        </span>
        <span className="mt-2 flex flex-wrap items-center gap-x-1.5 gap-y-1 text-[11px] text-muted-foreground">
          <span>{fileExtension(document.file_name)}</span>
          <span aria-hidden="true">·</span>
          <span>{document.parsed_pages ?? "—"} trang</span>
          <span aria-hidden="true">·</span>
          <span>{document.indexed_chunks} đoạn</span>
          <span aria-hidden="true">·</span>
          <span>{formatDocumentDate(document.updated_at)}</span>
        </span>
      </span>
      <ChevronRightIcon className="size-4 shrink-0 text-muted-foreground transition-transform group-hover:translate-x-0.5" />
    </button>
  )
}

export function DocumentLibrary({
  onBackToChat,
  disabled = false,
}: {
  onBackToChat: () => void
  disabled?: boolean
}) {
  const [documents, setDocuments] = React.useState<DocumentLibraryItem[]>([])
  const [total, setTotal] = React.useState(0)
  const [totalChunks, setTotalChunks] = React.useState(0)
  const [query, setQuery] = React.useState("")
  const [statusFilter, setStatusFilter] = React.useState<StatusFilter>("")
  const [loading, setLoading] = React.useState(true)
  const [error, setError] = React.useState<string | null>(null)
  const [uploading, setUploading] = React.useState(false)
  const [uploadMessage, setUploadMessage] = React.useState<string | null>(null)
  const [selectedKey, setSelectedKey] = React.useState<string | null>(null)
  const [detail, setDetail] = React.useState<DocumentDetail | null>(null)
  const [detailLoading, setDetailLoading] = React.useState(false)
  const [detailError, setDetailError] = React.useState<string | null>(null)
  const [reindexing, setReindexing] = React.useState(false)
  const [deleting, setDeleting] = React.useState(false)
  const fileInputRef = React.useRef<HTMLInputElement>(null)

  const loadDocuments = React.useCallback(
    async (signal?: AbortSignal) => {
      setLoading(true)
      try {
        const params = new URLSearchParams({ limit: "100" })
        if (query.trim()) params.set("query", query.trim())
        if (statusFilter) params.set("status", statusFilter)
        const response = await fetch(`/api/documents?${params.toString()}`, {
          cache: "no-store",
          signal,
        })
        const payload = (await response.json().catch(() => null)) as
          | DocumentLibraryResponse
          | { error?: string; detail?: string }
          | null
        if (!response.ok) {
          throw new Error(getErrorMessage(payload, "Không thể tải thư viện tài liệu."))
        }
        const result = payload as DocumentLibraryResponse
        setDocuments(result.documents)
        setTotal(result.total)
        setTotalChunks(result.total_chunks)
        setError(null)
      } catch (reason) {
        if (reason instanceof DOMException && reason.name === "AbortError") return
        setError(reason instanceof Error ? reason.message : "Không thể tải thư viện tài liệu.")
      } finally {
        if (!signal?.aborted) setLoading(false)
      }
    },
    [query, statusFilter]
  )

  React.useEffect(() => {
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      void loadDocuments(controller.signal)
    }, query.trim() ? 250 : 0)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [loadDocuments, query])

  async function openDocument(documentKey: string) {
    if (disabled) return
    setSelectedKey(documentKey)
    setDetail(null)
    setDetailError(null)
    setDetailLoading(true)
    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(documentKey)}?chunk_limit=80`,
        { cache: "no-store" }
      )
      const payload = (await response.json().catch(() => null)) as
        | DocumentDetail
        | { error?: string; detail?: string }
        | null
      if (!response.ok) {
        throw new Error(getErrorMessage(payload, "Không thể tải chi tiết tài liệu."))
      }
      setDetail(payload as DocumentDetail)
    } catch (reason) {
      setDetailError(
        reason instanceof Error ? reason.message : "Không thể tải chi tiết tài liệu."
      )
    } finally {
      setDetailLoading(false)
    }
  }

  function closeDetail() {
    setSelectedKey(null)
    setDetail(null)
    setDetailError(null)
  }

  async function handleFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    if (disabled) return
    const file = event.target.files?.[0]
    event.target.value = ""
    if (!file) return

    setUploading(true)
    setUploadMessage(`Đang parse và lập chỉ mục ${file.name}…`)
    setError(null)
    try {
      const formData = new FormData()
      formData.append("file", file)
      const response = await fetch("/api/documents/upload", {
        method: "POST",
        body: formData,
      })
      const payload = (await response.json().catch(() => null)) as
        | DocumentUploadResponse
        | { error?: string; detail?: string }
        | null
      if (!response.ok) {
        throw new Error(getErrorMessage(payload, "Upload tài liệu thất bại."))
      }

      const result = payload as DocumentUploadResponse
      setUploadMessage(
        `Đã lập chỉ mục ${result.indexed_chunks} đoạn từ ${result.parsed_pages} trang.`
      )
      await loadDocuments()
      await openDocument(result.document_key)
    } catch (reason) {
      setUploadMessage(null)
      setError(reason instanceof Error ? reason.message : "Upload tài liệu thất bại.")
    } finally {
      setUploading(false)
    }
  }

  async function reindexDocument() {
    if (disabled || !selectedKey) return
    setReindexing(true)
    setDetailError(null)
    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(selectedKey)}/reindex`,
        { method: "POST" }
      )
      const payload = (await response.json().catch(() => null)) as
        | { error?: string; detail?: string }
        | null
      if (!response.ok) {
        throw new Error(getErrorMessage(payload, "Không thể lập chỉ mục lại tài liệu."))
      }
      await loadDocuments()
      await openDocument(selectedKey)
    } catch (reason) {
      setDetailError(
        reason instanceof Error
          ? reason.message
          : "Không thể lập chỉ mục lại tài liệu."
      )
    } finally {
      setReindexing(false)
    }
  }

  async function deleteSelectedDocument() {
    if (disabled || !selectedKey || !detail) return
    if (!window.confirm(`Xóa “${detail.file_name}” khỏi thư viện và chỉ mục?`)) return

    setDeleting(true)
    setDetailError(null)
    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(selectedKey)}`,
        { method: "DELETE" }
      )
      const payload = (await response.json().catch(() => null)) as {
        error?: string
        detail?: string
      } | null
      if (!response.ok) {
        throw new Error(getErrorMessage(payload, "Không thể xóa tài liệu."))
      }
      closeDetail()
      await loadDocuments()
    } catch (reason) {
      setDetailError(reason instanceof Error ? reason.message : "Không thể xóa tài liệu.")
    } finally {
      setDeleting(false)
    }
  }

  const fileUrl = selectedKey
    ? `/api/documents/${encodeURIComponent(selectedKey)}/file`
    : "#"

  return (
    <main
      className="library-surface flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden rounded-[22px] border"
      aria-busy={disabled}
    >
      <div className="shrink-0 border-b border-border/70 px-5 pt-4 pb-4 sm:px-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex min-w-0 items-start gap-3">
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              className="mt-0.5 rounded-xl text-muted-foreground"
              aria-label="Quay lại cuộc trò chuyện"
              title="Quay lại cuộc trò chuyện"
              onClick={onBackToChat}
              disabled={disabled}
            >
              <ArrowLeftIcon />
            </Button>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <FolderOpenIcon className="size-4 text-primary" />
                <h1 className="truncate text-lg font-semibold tracking-tight">Thư viện</h1>
              </div>
              <p className="mt-1 text-xs text-muted-foreground">
                Tài liệu đã tải lên và lập chỉ mục cho Personal Banking Assistant.
              </p>
            </div>
          </div>
          <>
            <input
              ref={fileInputRef}
              type="file"
        aria-label="Chọn tệp để tải lên"
              className="sr-only"
              accept={DOCUMENT_ACCEPT}
              onChange={handleFileChange}
              disabled={disabled || uploading}
            />
            <Button
              type="button"
              size="sm"
              className="rounded-xl"
              disabled={disabled || uploading}
              onClick={() => fileInputRef.current?.click()}
            >
              {uploading ? (
                <Loader2Icon data-icon="inline-start" className="animate-spin" />
              ) : (
                <UploadCloudIcon data-icon="inline-start" />
              )}
              {uploading ? "Đang xử lý…" : "Tải tài liệu lên"}
            </Button>
          </>
        </div>

        <div className="mt-5 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          <span className="rounded-full border border-border/70 bg-muted/35 px-2.5 py-1">
            {total} tài liệu
          </span>
          <span className="rounded-full border border-border/70 bg-muted/35 px-2.5 py-1">
            {totalChunks} đoạn đã index
          </span>
          {uploadMessage && (
            <span className="inline-flex items-center gap-1.5 text-emerald-500">
              <CheckCircle2Icon className="size-3.5" />
              {uploadMessage}
            </span>
          )}
        </div>

        <div className="mt-4 flex flex-col gap-2 sm:flex-row sm:items-center">
          <div className="relative min-w-0 flex-1">
            <SearchIcon className="pointer-events-none absolute top-1/2 left-3 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Tìm theo tên file, tiêu đề hoặc mã tài liệu"
              aria-label="Tìm kiếm tài liệu"
              className="h-9 rounded-xl border-border/70 bg-muted/30 pl-9 pr-9 text-xs shadow-none"
              disabled={disabled}
            />
            {query && (
              <Button
                type="button"
                variant="ghost"
                size="icon-xs"
                className="absolute top-1/2 right-1.5 -translate-y-1/2 rounded-lg"
                aria-label="Xóa tìm kiếm tài liệu"
                onClick={() => setQuery("")}
                disabled={disabled}
              >
                <XIcon />
              </Button>
            )}
          </div>
          <div className="flex items-center gap-1 overflow-x-auto rounded-xl border border-border/70 bg-muted/25 p-1">
            {(
              [
                ["", "Tất cả"],
                ["active", "Đang dùng"],
                ["archived", "Lưu trữ"],
                ["expired", "Hết hiệu lực"],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value || "all"}
                type="button"
                className={`shrink-0 rounded-lg px-2.5 py-1.5 text-[11px] transition-colors ${
                  statusFilter === value
                    ? "bg-background text-foreground shadow-sm"
                    : "text-muted-foreground hover:text-foreground"
                }`}
                onClick={() => setStatusFilter(value)}
                disabled={disabled}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4 sm:px-6">
        {error && (
          <div className="mb-3 flex items-start gap-2 rounded-xl border border-destructive/20 bg-destructive/10 px-3 py-2.5 text-xs text-destructive">
            <CircleAlertIcon className="mt-0.5 size-4 shrink-0" />
            <span className="min-w-0 flex-1">{error}</span>
            <button
              type="button"
              onClick={() => setError(null)}
              aria-label="Đóng thông báo lỗi"
              disabled={disabled}
            >
              <XIcon className="size-3.5" />
            </button>
          </div>
        )}

        {loading ? (
          <div className="flex min-h-48 items-center justify-center gap-2 text-xs text-muted-foreground">
            <Loader2Icon className="size-4 animate-spin" />
            Đang tải thư viện…
          </div>
        ) : documents.length === 0 ? (
          <div className="flex min-h-64 flex-col items-center justify-center px-5 text-center">
            <span className="mb-3 flex size-12 items-center justify-center rounded-2xl border border-primary/15 bg-primary/10 text-primary">
              <FolderOpenIcon className="size-5" />
            </span>
            <h2 className="text-sm font-medium">
              {query || statusFilter ? "Không tìm thấy tài liệu" : "Thư viện đang trống"}
            </h2>
            <p className="mt-1 max-w-sm text-xs leading-relaxed text-muted-foreground">
              {query || statusFilter
                ? "Thử đổi từ khóa hoặc bộ lọc để tìm tài liệu khác."
                : "Tải lên PDF, DOCX, TXT, Markdown, CSV, JSON hoặc HTML để bắt đầu lập chỉ mục."}
            </p>
            {!query && !statusFilter && (
              <Button
                type="button"
                variant="outline"
                size="sm"
                className="mt-4 rounded-xl"
                onClick={() => fileInputRef.current?.click()}
                disabled={disabled}
              >
                <UploadCloudIcon data-icon="inline-start" />
                Tải tài liệu đầu tiên
              </Button>
            )}
          </div>
        ) : (
          <div className="mx-auto flex w-full max-w-4xl flex-col gap-2.5">
            {documents.map((document) => (
              <DocumentCard
                key={document.document_key}
                document={document}
                disabled={disabled}
                onOpen={() => void openDocument(document.document_key)}
              />
            ))}
          </div>
        )}
      </div>

      <Drawer
        open={Boolean(selectedKey)}
        onOpenChange={(open) => {
          if (!open && !disabled) closeDetail()
        }}
        swipeDirection="right"
        modal={false}
      >
        <DrawerContent className="w-[min(92vw,38rem)] border-border/80 bg-popover shadow-2xl">
          <DrawerHeader className="border-b border-border/70 p-4 pb-3 text-left">
            <div className="flex items-start justify-between gap-3">
              <div className="flex min-w-0 items-start gap-3">
                {detail ? <DocumentIcon fileName={detail.file_name} /> : <span className="size-10" />}
                <div className="min-w-0">
                  <DrawerTitle className="truncate text-base">
                    {detail?.file_name || "Chi tiết tài liệu"}
                  </DrawerTitle>
                  <DrawerDescription className="mt-1 truncate text-xs">
                    {detail?.title || "Đang tải thông tin tài liệu…"}
                  </DrawerDescription>
                </div>
              </div>
              <DrawerClose
                render={
                  <Button
                    variant="ghost"
                    size="icon-sm"
                    className="-mt-1 -mr-1 rounded-lg text-muted-foreground"
                    aria-label="Đóng chi tiết tài liệu"
                    title="Đóng"
                  />
                }
              >
                <XIcon />
              </DrawerClose>
            </div>
          </DrawerHeader>

          <div className="min-h-0 flex-1 overflow-y-auto p-4">
            {detailLoading ? (
              <div className="flex min-h-48 items-center justify-center gap-2 text-xs text-muted-foreground">
                <Loader2Icon className="size-4 animate-spin" />
                Đang tải chi tiết…
              </div>
            ) : detailError ? (
              <div className="rounded-xl border border-destructive/20 bg-destructive/10 px-3 py-2.5 text-xs text-destructive">
                {detailError}
              </div>
            ) : detail ? (
              <div className="space-y-5">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded-full border px-2.5 py-1 text-[11px] font-medium ${statusClasses(detail.ingestion_status)}`}
                  >
                    {ingestionStatusLabel(detail.ingestion_status)}
                  </span>
                  <span className="rounded-full border border-border/70 bg-muted/35 px-2.5 py-1 text-[11px] text-muted-foreground">
                    {documentTypeLabel(detail.document_type)}
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  {[
                    ["Kích thước", formatDocumentSize(detail.file_size)],
                    ["Số trang", detail.parsed_pages ?? "Chưa xác định"],
                    ["Số đoạn", detail.indexed_chunks],
                    ["Nguồn", sourceSystemLabel(detail.source_system)],
                    ["Parser", detail.parser_name || "Chưa xác định"],
                    ["Cập nhật", formatDocumentDate(detail.updated_at)],
                  ].map(([label, value]) => (
                    <div key={label} className="rounded-xl border border-border/60 bg-muted/25 px-3 py-2.5">
                      <p className="text-[10px] text-muted-foreground">{label}</p>
                      <p className="mt-1 truncate text-xs font-medium" title={String(value)}>
                        {value}
                      </p>
                    </div>
                  ))}
                </div>

                <div className="flex flex-wrap gap-2">
                  {detail.has_file && (
                    <Button
                      type="button"
                      size="sm"
                      className="rounded-xl"
                      disabled={disabled}
                      render={<a href={fileUrl} target="_blank" rel="noreferrer" />}
                    >
                      <FolderOpenIcon data-icon="inline-start" />
                      Mở file gốc
                    </Button>
                  )}
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    className="rounded-xl"
                    disabled={disabled || reindexing || deleting}
                    onClick={() => void reindexDocument()}
                  >
                    {reindexing ? (
                      <Loader2Icon data-icon="inline-start" className="animate-spin" />
                    ) : (
                      <RefreshCwIcon data-icon="inline-start" />
                    )}
                    {reindexing ? "Đang index lại…" : "Index lại"}
                  </Button>
                  <Button
                    type="button"
                    variant="destructive"
                    size="sm"
                    className="rounded-xl"
                    disabled={disabled || reindexing || deleting}
                    onClick={() => void deleteSelectedDocument()}
                  >
                    {deleting ? (
                      <Loader2Icon data-icon="inline-start" className="animate-spin" />
                    ) : (
                      <Trash2Icon data-icon="inline-start" />
                    )}
                    {deleting ? "Đang xóa…" : "Xóa tài liệu"}
                  </Button>
                </div>

                <section>
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <h2 className="text-sm font-medium">Nội dung đã lập chỉ mục</h2>
                      <p className="mt-1 text-[11px] text-muted-foreground">
                        Hiển thị {detail.chunks_returned}/{detail.indexed_chunks} đoạn đầu tiên.
                      </p>
                    </div>
                  </div>
                  <div className="mt-3 space-y-2">
                    {detail.chunks.map((chunk, index) => (
                      <article key={chunk.chunk_id} className="rounded-xl border border-border/60 bg-muted/20 px-3 py-3">
                        <div className="flex items-center justify-between gap-2 text-[10px] text-muted-foreground">
                          <span className="font-medium text-foreground/80">Đoạn {index + 1}</span>
                          {chunk.page_number ? <span>Trang {chunk.page_number}</span> : null}
                        </div>
                        {chunk.section_path.at(-1) && (
                          <p className="mt-1.5 line-clamp-2 text-[11px] font-medium text-primary/85">
                            {chunk.section_path.at(-1)}
                          </p>
                        )}
                        <p className="mt-1.5 whitespace-pre-wrap text-[11px] leading-relaxed text-muted-foreground">
                          {chunk.content}
                        </p>
                      </article>
                    ))}
                  </div>
                </section>
              </div>
            ) : null}
          </div>
        </DrawerContent>
      </Drawer>
    </main>
  )
}
