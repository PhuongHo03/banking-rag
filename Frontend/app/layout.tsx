import "./globals.css"
import { ChatActivityProvider } from "@/lib/chat-activity"
import { SiteHeader } from "@/components/site-header"
import { ThemeProvider } from "@/components/theme-provider"

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode
}>) {
  return (
    <html lang="en" suppressHydrationWarning className="font-sans antialiased">
      <body>
        <ThemeProvider>
          <ChatActivityProvider>
            <div className="flex h-svh flex-col">
              <SiteHeader />
              {children}
            </div>
          </ChatActivityProvider>
        </ThemeProvider>
      </body>
    </html>
  )
}
