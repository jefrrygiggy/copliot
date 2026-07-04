interface UserMessageProps {
  content: string;
}

export function UserMessage({ content }: UserMessageProps) {
  return (
    <div className="flex justify-end mb-4">
      <div className="max-w-[70%] bg-elevated border border-line-soft rounded-lg px-4 py-3">
        <p className="text-body-md text-ink-primary whitespace-pre-wrap">{content}</p>
      </div>
    </div>
  );
}
