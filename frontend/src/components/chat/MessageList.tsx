import { useEffect, useRef } from "react";
import { UserMessage } from "./UserMessage";
import { AssistantMessage } from "./AssistantMessage";
import type { ThinkingStep } from "./ThinkingTrail";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: { index: number; source: string; score?: number }[];
  thinkingSteps?: ThinkingStep[];
  isStreaming?: boolean;
}

interface MessageListProps {
  messages: Message[];
}

export function MessageList({ messages }: MessageListProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  return (
    <div className="flex-1 overflow-y-auto px-6 py-4">
      {messages.length === 0 && (
        <div className="flex flex-col items-center justify-center h-full text-center">
          <span className="font-display text-display-lg text-ink-quaternary mb-2">◇</span>
          <p className="text-body-lg text-ink-tertiary">
            Ask a question to get started
          </p>
          <p className="text-body-sm text-ink-quaternary mt-1">
            I'll search your knowledge base and provide cited answers
          </p>
        </div>
      )}
      {messages.map((msg) =>
        msg.role === "user" ? (
          <UserMessage key={msg.id} content={msg.content} />
        ) : (
          <AssistantMessage
            key={msg.id}
            content={msg.content}
            citations={msg.citations}
            thinkingSteps={msg.thinkingSteps}
            isStreaming={msg.isStreaming}
          />
        )
      )}
      <div ref={bottomRef} />
    </div>
  );
}
