import { useState, useRef } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { documentsApi, type Document } from "@/api/documents";
import { PageHeader } from "@/components/ui/PageHeader";
import { Button } from "@/components/ui/Button";
import { StatusDot } from "@/components/ui/StatusDot";
import { formatBytes, formatRelativeTime } from "@/lib/format";

const statusTones: Record<Document["status"], "idle" | "active" | "done" | "warn" | "err"> = {
  uploaded: "idle",
  parsing: "active",
  parsed: "done",
  embedding: "active",
  embedded: "done",
  indexing: "active",
  indexed: "done",
  error: "err",
};

const statusLabels: Record<Document["status"], string> = {
  uploaded: "Uploaded",
  parsing: "Parsing",
  parsed: "Parsed",
  embedding: "Embedding",
  embedded: "Embedded",
  indexing: "Indexing",
  indexed: "Indexed",
  error: "Error",
};

export default function DocumentsPage() {
  const queryClient = useQueryClient();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);

  const { data, isLoading } = useQuery({
    queryKey: ["documents"],
    queryFn: () => documentsApi.list().then((r) => r.data),
  });

  const uploadMutation = useMutation({
    mutationFn: (file: File) =>
      documentsApi.upload(file, setUploadProgress).then((r) => r.data),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["documents"] });
      setUploadProgress(null);
    },
    onError: () => setUploadProgress(null),
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => documentsApi.delete(id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["documents"] }),
  });

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      uploadMutation.mutate(file);
      e.target.value = "";
    }
  };

  return (
    <div className="p-8">
      <PageHeader
        title="Documents"
        description="Manage your knowledge base documents"
        action={
          <>
            <input
              ref={fileInputRef}
              type="file"
              className="hidden"
              accept=".pdf,.doc,.docx,.txt,.md,.csv,.xlsx"
              onChange={handleFileSelect}
            />
            <Button onClick={() => fileInputRef.current?.click()}>
              Upload Document
            </Button>
          </>
        }
      />

      {/* Upload progress */}
      {uploadProgress !== null && (
        <div className="mb-4 bg-panel border border-line-soft rounded-md p-4">
          <div className="flex items-center gap-3">
            <StatusDot tone="active" />
            <span className="text-body-sm text-ink-secondary">Uploading...</span>
            <span className="text-body-sm text-amber ml-auto">{uploadProgress}%</span>
          </div>
          <div className="mt-2 h-1 bg-inset rounded-full overflow-hidden">
            <div
              className="h-full bg-amber transition-all duration-quick"
              style={{ width: `${uploadProgress}%` }}
            />
          </div>
        </div>
      )}

      {/* Document list */}
      {isLoading ? (
        <div className="text-center py-12 text-ink-tertiary">Loading...</div>
      ) : !data || data.length === 0 ? (
        <div className="bg-panel border border-line-soft rounded-md p-12 text-center">
          <span className="font-display text-display-lg text-ink-quaternary">◆</span>
          <p className="text-body-lg text-ink-tertiary mt-2">No documents yet</p>
          <p className="text-body-sm text-ink-quaternary mt-1">
            Upload documents to build your knowledge base
          </p>
        </div>
      ) : (
        <div className="bg-panel border border-line-soft rounded-md overflow-hidden">
          <table className="w-full">
            <thead>
              <tr className="border-b border-line-soft">
                <th className="text-left px-4 py-3 eyebrow">Title</th>
                <th className="text-left px-4 py-3 eyebrow">Status</th>
                <th className="text-left px-4 py-3 eyebrow">Size</th>
                <th className="text-left px-4 py-3 eyebrow">Chunks</th>
                <th className="text-left px-4 py-3 eyebrow">Uploaded</th>
                <th className="text-right px-4 py-3 eyebrow">Actions</th>
              </tr>
            </thead>
            <tbody>
              {data?.map((doc) => (
                <tr key={doc.id} className="border-b border-line-faint hover:bg-elevated/30 transition-colors">
                  <td className="px-4 py-3">
                    <div className="text-body-md text-ink-primary">{doc.title || doc.filename}</div>
                    {doc.error_message && (
                      <div className="text-body-sm text-err mt-0.5">{doc.error_message}</div>
                    )}
                  </td>
                  <td className="px-4 py-3">
                    <StatusDot tone={statusTones[doc.status]}>
                      {statusLabels[doc.status]}
                    </StatusDot>
                  </td>
                  <td className="px-4 py-3 text-body-sm text-ink-secondary">
                    {formatBytes(doc.file_size)}
                  </td>
                  <td className="px-4 py-3 text-body-sm text-ink-secondary">
                    {doc.chunk_count ?? "—"}
                  </td>
                  <td className="px-4 py-3 text-body-sm text-ink-tertiary">
                    {formatRelativeTime(doc.created_at)}
                  </td>
                  <td className="px-4 py-3 text-right">
                    <button
                      onClick={() => {
                        if (confirm("Delete this document?")) {
                          deleteMutation.mutate(doc.id);
                        }
                      }}
                      className="text-body-sm text-ink-tertiary hover:text-err transition-colors"
                    >
                      Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
