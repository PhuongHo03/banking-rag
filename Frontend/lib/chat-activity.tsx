"use client"

import * as React from "react"

type ChatActivityContextValue = {
  isBusy: boolean
  setBusy: (busy: boolean) => void
}

const ChatActivityContext = React.createContext<ChatActivityContextValue | null>(
  null
)

export function ChatActivityProvider({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  const [isBusy, setIsBusy] = React.useState(false)
  const busyRef = React.useRef(false)
  const setBusy = React.useCallback((busy: boolean) => {
    busyRef.current = busy
    setIsBusy(busy)
  }, [])
  const blockInteraction = React.useCallback(
    (event: React.SyntheticEvent<HTMLElement>) => {
      if (!busyRef.current) return

      const target = event.target
      if (
        target instanceof Element &&
        target.closest('[data-allow-while-busy="true"]')
      ) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
    },
    []
  )
  const value = React.useMemo(() => ({ isBusy, setBusy }), [isBusy, setBusy])

  return (
    <ChatActivityContext.Provider value={value}>
      <div
        className="contents"
        onPointerDownCapture={blockInteraction}
        onClickCapture={blockInteraction}
        onKeyDownCapture={blockInteraction}
      >
        {children}
      </div>
    </ChatActivityContext.Provider>
  )
}

export function useChatActivity() {
  const context = React.useContext(ChatActivityContext)
  if (!context) {
    throw new Error("useChatActivity must be used inside ChatActivityProvider")
  }
  return context
}
