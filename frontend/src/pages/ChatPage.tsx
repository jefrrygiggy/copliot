import { useState, useCallback, useRef } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { chatApi, type Message } from "@/api/chat";
import { createChatStream } from "@/lib/sse";
import { MessageList } from "@/components/chat/MessageList";
import { ChatComposer } from "@/components/chat/ChatComposer";
import { Button } from "@/components/ui/Button";
import type { ThinkingStep } from "@/components/chat/ThinkingTrail";

interface DisplayMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: { index: number; source: string; score?: number }[];
  thinkingSteps?: ThinkingStep[];
  isStreaming?: boolean;
}

export default function ChatPage() {
  const queryClient = useQueryClient();
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<DisplayMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const { data: sessions } = useQuery({
    queryKey: ["sessions"],
    queryFn: () => chatApi.listSessions().then((r) => r.data),
  });

  const createSession = useMutation({
    mutationFn: () => chatApi.createSession().then((r) => r.data),
    onSuccess: (session) => {
      setSessionId(session.id);
      setMessages([]);
      queryClient.invalidateQueries({ queryKey: ["sessions"] });
    },
  });

  const handleSelectSession = async (id: string) => {
    setSessionId(id);
    const { data } = await chatApi.getMessages(id);
    setMessages(
      data.map((m: Message) => ({
        id: m.id,
        role: m.role as "user" | "assistant",
        content: m.content,
      }))
    );
  };

  const handleSend = useCallback(
    async (content: string) => {
      if (!sessionId || isStreaming) return;

      // Add user message
      const userMsg: DisplayMessage = {
        id: `user-${Date.now()}`,
        role: "user",
        content,
      };
      setMessages((prev) => [...prev, userMsg]);

      // Add placeholder assistant message
      const assistantId = `assistant-${Date.now()}`;
      const assistantMsg: DisplayMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        isStreaming: true,
        thinkingSteps: [
          { label: "retrieval", status: "active" },
          { label: "generation", status: "pending" },
        ],
      };
      setMessages((prev) => [...prev, assistantMsg]);
      setIsStreaming(true);

      // Start SSE stream
      const controller = await createChatStream(sessionId, content, {
        onMessage: (data) => {
          try {
            const parsed = JSON.parse(data);
            // Backend wraps events as {"event": "<type>", "data": {...}}
            const eventType = parsed.event ?? parsed.type;
            const eventData = parsed.data ?? parsed;

            if (eventType === "token") {
              const text = eventData.content ?? eventData.text ?? "";
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? { ...m, content: m.content + text }
                    : m
                )
              );
            } else if (eventType === "step") {
              setMessages((prev) =>
                prev.map((m) => {
                  if (m.id !== assistantId || !m.thinkingSteps) return m;
                  const label = eventData.label ?? eventData.name ?? "";
                  const status = eventData.status ?? "done";
                  const duration = eventData.duration;
                  const steps = [...m.thinkingSteps];
                  const idx = steps.findIndex((s) => s.label === label);
                  if (idx >= 0) {
                    steps[idx] = { ...steps[idx], status, duration };
                  }
                  return { ...m, thinkingSteps: steps };
                })
              );
            } else if (eventType === "citations") {
              const citations = eventData.citations ?? eventData.sources ?? [];
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId ? { ...m, citations } : m
                )
              );
            } else if (eventType === "message_saved") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId ? { ...m, isStreaming: false } : m
                )
              );
            }
          } catch {
            // Plain text token (non-JSON line)
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: m.content + data }
                  : m
              )
            );
          }
        },
        onClose: () => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId ? { ...m, isStreaming: false } : m
            )
          );
          setIsStreaming(false);
        },
        onError: () => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? { ...m, content: m.content + "\n\n[Error: Stream interrupted]", isStreaming: false }
                : m
            )
          );
          setIsStreaming(false);
        },
      });

      abortRef.current = controller;
    },
    [sessionId, isStreaming]
  );

  const handleStop = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
  };

  return (
    <div className="flex h-full">
      {/* Session sidebar */}
      <div className="w-56 border-r border-line-soft bg-panel flex flex-col">
        <div className="p-3 border-b border-line-soft">
          <Button
            variant="ghost"
            size="sm"
            className="w-full"
            onClick={() => createSession.mutate()}
          >
            + New Chat
          </Button>
        </div>
        <div className="flex-1 overflow-y-auto py-2 px-2 space-y-0.5">
          {Array.isArray(sessions) && sessions.map((s) => (
            <button
              key={s.id}
              onClick={() => handleSelectSession(s.id)}
              className={`w-full text-left px-3 py-2 rounded-sm text-body-sm truncate transition-colors ${
                sessionId === s.id
                  ? "bg-elevated text-ink-primary border border-line-soft"
                  : "text-ink-secondary hover:text-ink-primary hover:bg-elevated/50"
              }`}
            >
              {s.title || "Untitled"}
            </button>
          ))}
        </div>
      </div>

      {/* Chat area */}
      <div className="flex-1 flex flex-col">
        {!sessionId ? (
          <div className="flex-1 flex items-center justify-center">
            <div className="text-center">
              <span className="font-display text-display-lg text-ink-quaternary">◇</span>
              <p className="text-body-lg text-ink-tertiary mt-2">
                Select a chat or create a new one
              </p>
            </div>
          </div>
        ) : (
          <>
            <MessageList messages={messages} />
            <div className="relative">
              <ChatComposer onSend={handleSend} disabled={isStreaming} />
              {isStreaming && (
                <button
                  onClick={handleStop}
                  className="absolute top-4 right-8 text-body-sm text-err hover:text-err/80 transition-colors"
                >
                  ■ Stop
                </button>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
