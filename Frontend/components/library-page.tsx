"use client"

import { DocumentLibrary } from "@/components/document-library"

export function LibraryPage() {
  return (
    <div className="flex min-h-0 flex-1 px-3 pb-3 md:px-4 md:pb-4 lg:px-6">
      <DocumentLibrary onBackToChat={() => window.location.assign("/")} />
    </div>
  )
}
