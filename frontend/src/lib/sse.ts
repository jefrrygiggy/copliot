import { useAuthStore } from "@/stores/authStore";

export interface SSEOptions {
  onMessage: (data: string) => void;
  onError?: (error: Event) => void;
  onOpen?: () => void;
  onClose?: () => void;
}

/**
 * Create an SSE connection to the streaming chat endpoint.
 * Uses fetch + ReadableStream because native EventSource doesn't support POST.
 */
export async function createChatStream(
  sessionId: string,
  message: string,
  opts: SSEOptions
): Promise<AbortController> {
  const controller = new AbortController();
  const token = useAuthStore.getState().accessToken;

  try {
    const res = await fetch("/api/v1/chat/chat/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({ session_id: sessionId, message }),
      signal: controller.signal,
    });

    if (!res.ok) {
      throw new Error(`SSE error: ${res.status}`);
    }

    opts.onOpen?.();

    const reader = res.body?.getReader();
    if (!reader) throw new Error("No readable stream");

    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const line of lines) {
        if (line.startsWith("data: ")) {
          const payload = line.slice(6);
          if (payload === "[DONE]") {
            opts.onClose?.();
            return controller;
          }
          opts.onMessage(payload);
        }
      }
    }

    opts.onClose?.();
  } catch (err) {
    if ((err as Error).name !== "AbortError") {
      opts.onError?.(err as Event);
    }
  }

  return controller;
}
