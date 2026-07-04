import client from "./client";

export interface Document {
  id: string;
  title: string;
  filename: string;
  status: "uploaded" | "parsing" | "parsed" | "embedding" | "embedded" | "indexing" | "indexed" | "error";
  file_size: number;
  mime_type: string;
  created_at: string;
  updated_at: string;
  chunk_count?: number;
  error_message?: string;
}

export const documentsApi = {
  list: (page = 1, size = 20) =>
    client.get<Document[]>("/documents", { params: { page, size } }),

  get: (id: string) =>
    client.get<Document>(`/documents/${id}`),

  upload: (file: File, onProgress?: (pct: number) => void) => {
    const form = new FormData();
    form.append("file", file);
    return client.post<Document>("/documents/upload", form, {
      headers: { "Content-Type": "multipart/form-data" },
      onUploadProgress: (e) => {
        if (onProgress && e.total) onProgress(Math.round((e.loaded / e.total) * 100));
      },
    });
  },

  delete: (id: string) =>
    client.delete(`/documents/${id}`),
};
