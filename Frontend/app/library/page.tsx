import type { Metadata } from "next"

import { LibraryPage } from "@/components/library-page"

export const metadata: Metadata = { title: "Thư viện | Personal Banking Assistant" }

export default function Page() {
  return <LibraryPage />
}
