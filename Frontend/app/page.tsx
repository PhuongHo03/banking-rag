import type { Metadata } from "next"

import { MODELS } from "@/lib/models"
import { Chat } from "@/components/chat"

export const metadata: Metadata = {
  title: "Personal Banking Assistant",
  description:
    "Personal Banking Assistant powered by the FastAPI RAG backend.",
}

export default function Page() {
  return <Chat models={MODELS} />
}
