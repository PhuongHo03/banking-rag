"use client"

import Link from "next/link"

import { useChatActivity } from "@/lib/chat-activity"
import { NewChatButton } from "@/components/new-chat-button"

export function SiteHeader() {
  const { isBusy } = useChatActivity()

  return (
    <header className="flex items-center justify-between gap-2 px-6 py-3">
      <div className="flex items-center gap-4">
        <Link
          href="/"
          className={`text-sm font-medium${isBusy ? " pointer-events-none opacity-50" : ""}`}
          aria-disabled={isBusy}
          tabIndex={isBusy ? -1 : undefined}
          onClick={(event) => {
            if (isBusy) event.preventDefault()
          }}
        >
          Chat
        </Link>
      </div>
      <NewChatButton disabled={isBusy} />
    </header>
  )
}
