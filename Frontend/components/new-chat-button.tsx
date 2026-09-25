import Link from "next/link"
import { PlusIcon } from "lucide-react"

import { Button } from "@/components/ui/button"

export function NewChatButton({ disabled = false }: { disabled?: boolean }) {
  return (
    <Button
      variant="secondary"
      disabled={disabled}
      render={disabled ? undefined : <Link href="/" />}
      nativeButton={disabled ? undefined : false}
    >
      <PlusIcon data-icon="inline-start" />
      New Chat
    </Button>
  )
}
