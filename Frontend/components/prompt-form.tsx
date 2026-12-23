"use client"

import * as React from "react"
import {
  ArrowUpIcon,
  CheckCircle2Icon,
  FileTextIcon,
  LoaderCircleIcon,
  PaperclipIcon,
  SquareIcon,
  XIcon,
} from "lucide-react"

import { type GatewayModel } from "@/lib/models"
import { ModelSelect } from "@/components/model-select"
import {
  InputGroup,
  InputGroupAddon,
  InputGroupButton,
  InputGroupTextarea,
} from "@/components/ui/input-group"

export function PromptForm({
  models,
  model,
  onModelChange,
  isBusy,
  onSubmit,
  onStop,
}: {
  models: GatewayModel[]
  model: string
  onModelChange: (model: string) => void
  isBusy: boolean
  onSubmit: (text: string) => void
  onStop: () => void
}) {
  const [input, setInput] = React.useState("")
  const [selectedFile, setSelectedFile] = React.useState<File | null>(null)
  const [uploadState, setUploadState] = React.useState<
    "idle" | "uploading" | "success" | "error"
  >("idle")
  const [uploadMessage, setUploadMessage] = React.useState("")
  const fileInputRef = React.useRef<HTMLInputElement>(null)

  async function handleFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    event.target.value = ""
    if (!file) return

    setSelectedFile(file)
    setUploadState("uploading")
    setUploadMessage("Đang parse và lập chỉ mục…")

    const formData = new FormData()
    formData.append("file", file)
    try {
      const response = await fetch("/api/documents/upload", {
        method: "POST",
        body: formData,
      })
      const payload = (await response.json().catch(() => null)) as {
        parsed_pages?: number
        indexed_chunks?: number
        detail?: string
        error?: string
      } | null
      if (!response.ok) {
        throw new Error(payload?.detail || payload?.error || "Upload tài liệu thất bại.")
      }

      setUploadState("success")
      setUploadMessage(
        `Đã thêm ${payload?.indexed_chunks ?? 0} đoạn từ ${payload?.parsed_pages ?? 0} trang.`
      )
    } catch (error) {
      setUploadState("error")
      setUploadMessage(
        error instanceof Error ? error.message : "Upload tài liệu thất bại."
      )
    }
  }

  function clearFile() {
    setSelectedFile(null)
    setUploadState("idle")
    setUploadMessage("")
  }

  function handleSubmit(event?: React.FormEvent) {
    event?.preventDefault()
    const text = input.trim()
    if (!text || isBusy || uploadState === "uploading") return
    onSubmit(text)
    setInput("")
  }

  const uploadBusy = uploadState === "uploading"

  return (
    <form onSubmit={handleSubmit}>
      <input
        ref={fileInputRef}
        type="file"
        aria-label="Đính kèm tài liệu"
        className="sr-only"
        accept=".pdf,.docx,.txt,.md,.csv,.json,.html,.htm,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain,text/csv,application/json,text/html"
        onChange={handleFileChange}
        disabled={isBusy || uploadBusy}
      />
      <InputGroup>
        <InputGroupTextarea
          placeholder="Send a message…"
          className="p-3.5"
          value={input}
          disabled={isBusy || uploadBusy}
          onChange={(event) => setInput(event.target.value)}
          onKeyDown={(event) => {
            if (
              event.key === "Enter" &&
              !event.shiftKey &&
              !event.nativeEvent.isComposing
            ) {
              event.preventDefault()
              handleSubmit()
            }
          }}
        />
        <InputGroupAddon align="block-end">
          <InputGroupButton
            type="button"
            size="icon-sm"
            variant="ghost"
            aria-label="Upload tài liệu"
            title="Upload tài liệu"
            disabled={isBusy || uploadBusy}
            onClick={() => fileInputRef.current?.click()}
          >
            <PaperclipIcon />
          </InputGroupButton>
          {selectedFile && (
            <div className="flex min-w-0 max-w-[min(55%,24rem)] items-center gap-1 text-xs">
              {uploadBusy ? (
                <LoaderCircleIcon className="size-3.5 shrink-0 animate-spin" />
              ) : uploadState === "success" ? (
                <CheckCircle2Icon className="size-3.5 shrink-0 text-emerald-600" />
              ) : uploadState === "error" ? (
                <FileTextIcon className="size-3.5 shrink-0 text-destructive" />
              ) : (
                <FileTextIcon className="size-3.5 shrink-0" />
              )}
              <span className="truncate" title={selectedFile.name}>
                {selectedFile.name}
              </span>
              <span className="hidden truncate text-muted-foreground sm:inline">
                {uploadMessage}
              </span>
              {!uploadBusy && (
                <button
                  type="button"
                  className="rounded-full p-0.5 hover:bg-muted"
                  aria-label="Bỏ tài liệu đã chọn"
                  disabled={isBusy || uploadBusy}
                  onClick={clearFile}
                >
                  <XIcon className="size-3.5" />
                </button>
              )}
            </div>
          )}
          <ModelSelect
            models={models}
            value={model}
            onValueChange={onModelChange}
            disabled={isBusy}
          />
          {isBusy ? (
            <InputGroupButton
              type="button"
              size="icon-sm"
              variant="outline"
              aria-label="Stop generating"
              className="ml-auto"
              data-allow-while-busy="true"
              onClick={onStop}
            >
              <SquareIcon />
            </InputGroupButton>
          ) : (
            <InputGroupButton
              type="submit"
              size="icon-sm"
              variant="default"
              aria-label="Send message"
              className="ml-auto"
              disabled={!input.trim() || uploadBusy}
            >
              <ArrowUpIcon />
            </InputGroupButton>
          )}
        </InputGroupAddon>
      </InputGroup>
    </form>
  )
}
