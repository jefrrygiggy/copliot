import client from "./client";

export interface Session {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  summary?: string;
}

export interface Message {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  created_at: string;
  metadata?: Record<string, unknown>;
}

export interface ChatRequest {
  session_id: string;
  message: string;
}

export const chatApi = {
  listSessions: () =>
    client.get<Session[]>("/chat/sessions"),

  createSession: (title?: string) =>
    client.post<Session>("/chat/sessions", { title }),

  deleteSession: (id: string) =>
    client.delete(`/chat/sessions/${id}`),

  getMessages: (sessionId: string) =>
    client.get<Message[]>(`/chat/sessions/${sessionId}/messages`),

  sendMessage: (data: ChatRequest) =>
    client.post<Message>("/chat/chat", data),
};
