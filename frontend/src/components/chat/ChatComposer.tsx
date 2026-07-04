import { useState, type FormEvent, type KeyboardEvent } from "react";

interface ChatComposerProps {
  onSend: (message: string) => void;
  disabled?: boolean;
}

export function ChatComposer({ onSend, disabled }: ChatComposerProps) {
  const [value, setValue] = useState("");

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setValue("");
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="px-6 py-4 border-t border-line-soft">
      <div className="flex items-end gap-3 bg-inset border border-line-soft rounded-lg px-4 py-3 focus-within:border-amber transition-colors">
        <textarea
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a question..."
          disabled={disabled}
          rows={1}
          className="flex-1 bg-transparent text-body-md text-ink-primary placeholder:text-ink-tertiary resize-none max-h-32 outline-none"
          style={{ fieldSizing: "content" } as React.CSSProperties}
        />
        <button
          type="submit"
          disabled={disabled || !value.trim()}
          className="text-amber hover:text-amber-hover disabled:text-ink-quaternary transition-colors font-mono text-[14px]"
          title="Send"
        >
          ▸
        </button>
      </div>
      <p className="text-meta text-ink-quaternary mt-2">
        Enter to send · Shift+Enter for new line
      </p>
    </form>
  );
}
