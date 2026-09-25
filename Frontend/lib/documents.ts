export type DocumentIngestionStatus = "indexed" | "processing" | "failed"

export type DocumentLibraryItem = {
  document_key: string
  document_id: string
  document_version: string
  title: string
  file_name: string
  content_type: string | null
  file_size: number | null
  parsed_pages: number | null
  indexed_chunks: number
  ingestion_status: DocumentIngestionStatus
  document_type: string
  source_uri: string
  source_system: string
  status: string
  effective_from: string
  effective_to: string | null
  parser_name: string | null
  parser_version: string | null
  embedding_model: string | null
  created_at: string
  updated_at: string
}

export type DocumentChunkPreview = {
  chunk_id: string
  chunk_index: number
  page_number: number | null
  section_path: string[]
  content: string
  char_start: number | null
  char_end: number | null
}

export type DocumentDetail = DocumentLibraryItem & {
  metadata: Record<string, unknown>
  chunks: DocumentChunkPreview[]
  has_file: boolean
  chunks_returned: number
}

export type DocumentLibraryResponse = {
  documents: DocumentLibraryItem[]
  total: number
  total_chunks: number
  limit: number
  offset: number
}

export type DocumentUploadResponse = {
  document_key: string
  document_id: string
  document_version: string
  indexed_chunks: number
  parsed_pages: number
  file_name: string
}

export const DOCUMENT_ACCEPT =
  ".pdf,.docx,.txt,.md,.csv,.json,.html,.htm,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain,text/csv,application/json,text/html"

export function formatDocumentSize(bytes: number | null) {
  if (bytes == null || bytes < 0) return "Kích thước chưa xác định"
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function formatDocumentDate(value: string) {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return "Chưa xác định"
  return new Intl.DateTimeFormat("vi-VN", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date)
}

export function documentTypeLabel(value: string) {
  const labels: Record<string, string> = {
    announcement: "Thông báo",
    campaign: "Chiến dịch",
    faq: "FAQ",
    fee_schedule: "Biểu phí",
    form: "Biểu mẫu",
    interest_rate: "Lãi suất",
    limit_schedule: "Hạn mức",
    manual: "Hướng dẫn",
    other: "Tài liệu khác",
    policy: "Chính sách",
    procedure: "Quy trình",
    product_terms: "Điều khoản sản phẩm",
    regulation: "Quy định",
    security_notice: "Thông báo bảo mật",
  }
  return labels[value] || value || "Tài liệu khác"
}

export function sourceSystemLabel(value: string) {
  if (value === "upload_api") return "Tải lên hệ thống"
  return value || "Nguồn nội bộ"
}

export function ingestionStatusLabel(value: DocumentIngestionStatus) {
  if (value === "processing") return "Đang xử lý"
  if (value === "failed") return "Lỗi ingest"
  return "Đã lập chỉ mục"
}

export function fileExtension(fileName: string) {
  const extension = fileName.split(".").at(-1)?.toUpperCase()
  return extension && extension.length <= 5 ? extension : "FILE"
}
