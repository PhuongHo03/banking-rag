"use client"

import * as React from "react"
import {
  BookOpenTextIcon,
  ChevronDownIcon,
  ExternalLinkIcon,
  FileTextIcon,
  XIcon,
} from "lucide-react"

import {
  type ChatMessagePart,
  type ChatSourceMetadata,
  type ChatUIMessage,
  type SourceDocumentPart,
  type SourceUrlPart,
} from "@/tools"
import { safeHttpUrl } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import {
  Drawer,
  DrawerClose,
  DrawerContent,
  DrawerDescription,
  DrawerHeader,
  DrawerTitle,
  DrawerTrigger,
} from "@/components/ui/drawer"

type SourcePart = SourceUrlPart | SourceDocumentPart

type SourceGroup = {
  key: string
  title: string
  sources: ChatSourceMetadata[]
}

function getLegacySources(parts: ChatMessagePart[]): ChatSourceMetadata[] {
  const sources = parts
    .filter(
      (part): part is SourcePart =>
        part.type === "source-url" || part.type === "source-document"
    )
    .filter((source) =>
      source.type === "source-url" ? safeHttpUrl(source.url) : true
    )

  const seen = new Set<string>()
  return sources.flatMap((source) => {
    if (seen.has(source.sourceId)) return []
    seen.add(source.sourceId)

    const title =
      source.title ||
      (source.type === "source-document" ? source.filename : undefined) ||
      source.sourceId
    const documentId =
      source.type === "source-document"
        ? source.sourceId.split(":", 1)[0] || source.sourceId
        : source.sourceId

    return [
      {
        sourceId: source.sourceId,
        chunkId:
          source.type === "source-document"
            ? source.filename ?? source.sourceId
            : source.sourceId,
        documentId,
        title,
        sourceUri: source.type === "source-url" ? source.url : null,
        filename: source.type === "source-document" ? source.filename : null,
        pageNumber: null,
        sectionPath: [],
        snippet: null,
      },
    ]
  })
}

function getSources(message: ChatUIMessage): ChatSourceMetadata[] {
  const ragMetadata = message.metadata?.rag
  // A source badge is meaningful only for a document-grounded route. The
  // explicit route guard also protects against stale/legacy source parts
  // surviving after a direct conversational answer.
  if (
    ragMetadata?.intent === "greeting" ||
    (ragMetadata?.route && ragMetadata.route !== "rag") ||
    ragMetadata?.sourceMode === "conversation" ||
    ragMetadata?.sourceMode === "system_catalog"
  ) {
    return []
  }
  const metadataSources = ragMetadata?.sources
  if (metadataSources?.length) return metadataSources
  return getLegacySources(message.parts)
}

function groupSources(sources: ChatSourceMetadata[]): SourceGroup[] {
  const groups = new Map<string, SourceGroup>()

  for (const source of sources) {
    const key = source.documentId || source.title || source.sourceId
    const group = groups.get(key)
    if (group) {
      group.sources.push(source)
      continue
    }

    groups.set(key, {
      key,
      title: source.title || source.filename || "Tài liệu ngân hàng",
      sources: [source],
    })
  }

  return Array.from(groups.values())
}

function formatPages(sources: ChatSourceMetadata[]) {
  const pages = Array.from(
    new Set(
      sources
        .map((source) => source.pageNumber)
        .filter((page): page is number => typeof page === "number" && page > 0)
    )
  ).sort((first, second) => first - second)

  if (pages.length === 0) return null
  if (pages.length <= 4) return `Trang ${pages.join(", ")}`

  return `Trang ${pages.slice(0, 3).join(", ")} +${pages.length - 3}`
}

function formatSection(source: ChatSourceMetadata, title: string) {
  const section = source.sectionPath?.filter(Boolean).at(-1)?.trim()
  if (!section) return null
  if (section.toLocaleLowerCase("vi-VN") === title.toLocaleLowerCase("vi-VN")) {
    return null
  }
  return section
}

function sourceKind(source: ChatSourceMetadata) {
  if (source.sourceUri && safeHttpUrl(source.sourceUri)) return "Nguồn trực tuyến"
  if (source.filename) return "Tài liệu nội bộ"
  return "Tài liệu đã lập chỉ mục"
}

function displayFilename(source: ChatSourceMetadata) {
  const rawFilename = source.filename?.trim()
  if (!rawFilename) return null

  const basename = rawFilename.split(/[\\/]/).at(-1)?.trim()
  if (!basename) return null

  // Older citation records may contain the UUID-prefixed object name. Keep
  // the original filename readable without changing the stored citation.
  return basename.replace(
    /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}-(?=.+\.)/i,
    ""
  )
}

function SourceGroupCard({
  group,
  index,
  expanded,
  disabled,
  onToggle,
}: {
  group: SourceGroup
  index: number
  expanded: boolean
  disabled: boolean
  onToggle: () => void
}) {
  const firstSource = group.sources[0]
  const pages = formatPages(group.sources)
  const filename = displayFilename(firstSource)
  const externalUrl = firstSource.sourceUri
    ? safeHttpUrl(firstSource.sourceUri)
    : undefined
  const detailsId = `source-group-details-${index}`

  return (
    <section className="overflow-hidden rounded-2xl border border-border/70 bg-muted/25 transition-colors hover:border-border">
      <button
        type="button"
        className="flex w-full items-start gap-3 px-3.5 py-3 text-left outline-none transition-colors hover:bg-muted/45 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset"
        aria-expanded={expanded}
        aria-controls={detailsId}
        onClick={onToggle}
        disabled={disabled}
      >
        <span className="mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-lg border border-primary/15 bg-primary/10 text-primary">
          <FileTextIcon className="size-3.5" />
        </span>
        <span className="min-w-0 flex-1">
          <span className="block line-clamp-2 text-[13px] leading-snug font-medium text-foreground">
            {group.title}
          </span>
          <span className="mt-1.5 flex flex-wrap items-center gap-x-1.5 gap-y-1 text-[10px] text-muted-foreground">
            <span>{filename || sourceKind(firstSource)}</span>
            <span aria-hidden="true">·</span>
            <span>{group.sources.length} đoạn liên quan</span>
            {pages && (
              <>
                <span aria-hidden="true">·</span>
                <span>{pages}</span>
              </>
            )}
          </span>
        </span>
        <ChevronDownIcon
          className={`mt-1 size-4 shrink-0 text-muted-foreground transition-transform ${
            expanded ? "rotate-180" : ""
          }`}
          aria-hidden="true"
        />
      </button>

      {expanded && (
        <div
          id={detailsId}
          className="space-y-2 border-t border-border/60 bg-background/35 px-3 py-3"
        >
          {group.sources.map((source, sourceIndex) => {
            const section = formatSection(source, group.title)

            return (
              <article
                key={source.sourceId}
                className="rounded-xl border border-border/60 bg-background/70 px-3 py-2.5"
              >
                <div className="flex items-center justify-between gap-2 text-[10px] text-muted-foreground">
                  <span className="font-medium text-foreground/80">
                    Đoạn trích {sourceIndex + 1}
                  </span>
                  {source.pageNumber ? <span>Trang {source.pageNumber}</span> : null}
                </div>
                {section && (
                  <p className="mt-1.5 line-clamp-2 text-[10px] font-medium text-primary/85">
                    {section}
                  </p>
                )}
                <p className="mt-1.5 text-[11px] leading-relaxed text-muted-foreground">
                  {source.snippet
                    ? `“${source.snippet}”`
                    : "Đoạn nội dung này đã được dùng trong ngữ cảnh trả lời."}
                </p>
              </article>
            )
          })}

          {externalUrl && (
            disabled ? (
              <span
                aria-disabled="true"
                className="inline-flex items-center gap-1.5 px-1 text-[11px] font-medium text-primary opacity-50"
              >
                Mở tài liệu gốc
                <ExternalLinkIcon className="size-3" />
              </span>
            ) : (
              <a
                href={externalUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 px-1 text-[11px] font-medium text-primary underline-offset-4 hover:underline"
              >
                Mở tài liệu gốc
                <ExternalLinkIcon className="size-3" />
              </a>
            )
          )}
        </div>
      )}
    </section>
  )
}

export function SourcesPart({
  message,
  disabled = false,
}: {
  message: ChatUIMessage
  disabled?: boolean
}) {
  const sources = getSources(message)
  const groups = groupSources(sources)
  const [expandedState, setExpandedState] = React.useState<{
    messageId: string
    keys: string[]
  }>(() => ({
    messageId: message.id,
    keys: groups.length > 0 ? [groups[0].key] : [],
  }))
  const expandedGroups =
    expandedState.messageId === message.id
      ? expandedState.keys
      : groups.length > 0
        ? [groups[0].key]
        : []

  if (sources.length === 0) return null

  function toggleGroup(key: string) {
    setExpandedState((current) => {
      const currentKeys =
        current.messageId === message.id
          ? current.keys
          : groups.length > 0
            ? [groups[0].key]
            : []
      return {
        messageId: message.id,
        keys: currentKeys.includes(key)
          ? currentKeys.filter((item) => item !== key)
          : [...currentKeys, key],
      }
    })
  }

  return (
    <div className="p-1">
      <Drawer swipeDirection="right" modal={false}>
        <DrawerTrigger
          render={
            <Button
              variant="ghost"
              size="sm"
              className="h-7 rounded-lg px-1.5 text-muted-foreground hover:text-foreground"
              disabled={disabled}
            />
          }
        >
          <BookOpenTextIcon data-icon="inline-start" className="size-3.5" />
          <span>Nguồn tham khảo</span>
          <span className="rounded-full bg-muted px-1.5 py-0.5 text-[10px] tabular-nums text-muted-foreground">
            {groups.length} tài liệu · {sources.length} đoạn
          </span>
        </DrawerTrigger>

        <DrawerContent className="w-[min(92vw,34rem)] border-border/80 bg-popover shadow-2xl">
          <DrawerHeader className="border-b border-border/70 p-4 pb-3 text-left">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <DrawerTitle className="text-base">Nguồn tham khảo</DrawerTitle>
                <DrawerDescription className="mt-1 text-xs">
                  {groups.length} tài liệu · {sources.length} đoạn được dùng để trả lời
                </DrawerDescription>
              </div>
              <DrawerClose
                render={
                  <Button
                    variant="ghost"
                    size="icon-sm"
                    className="-mt-1 -mr-1 rounded-lg text-muted-foreground"
                    aria-label="Đóng nguồn tham khảo"
                    title="Đóng"
                    disabled={disabled}
                  />
                }
              >
                <XIcon />
              </DrawerClose>
            </div>
            <p className="mt-3 rounded-xl border border-primary/15 bg-primary/5 px-3 py-2 text-[11px] leading-relaxed text-muted-foreground">
              Mỗi tài liệu có thể chứa nhiều đoạn trích liên quan. Mở từng tài liệu để xem nội dung đã được dùng.
            </p>
          </DrawerHeader>

          <div className="min-h-0 flex-1 overflow-y-auto p-3 sm:p-4">
            <div
              className="space-y-2.5"
              role="list"
              aria-label="Danh sách tài liệu tham khảo"
            >
              {groups.map((group, index) => (
                <SourceGroupCard
                  key={group.key}
                  group={group}
                  index={index}
                  expanded={expandedGroups.includes(group.key)}
                  disabled={disabled}
                  onToggle={() => toggleGroup(group.key)}
                />
              ))}
            </div>
          </div>
        </DrawerContent>
      </Drawer>
    </div>
  )
}
