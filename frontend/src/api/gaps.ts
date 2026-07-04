import client from "./client";

export interface KnowledgeGap {
  id: string;
  question: string;
  gap_type: string;
  frequency: number;
  status: string;
  created_at: string;
}

export const gapsApi = {
  list: (page = 1, size = 20) =>
    client.get<KnowledgeGap[]>("/gaps", { params: { page, size } }),

  get: (id: string) =>
    client.get<KnowledgeGap>(`/gaps/${id}`),

  resolve: (id: string) =>
    client.post<KnowledgeGap>(`/gaps/${id}/resolve`),
};
