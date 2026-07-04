export function Hairline({ vertical = false, className = "" }: { vertical?: boolean; className?: string }) {
  if (vertical) {
    return <div className={["w-px self-stretch bg-line-soft", className].join(" ")} />;
  }
  return <div className={["h-px w-full bg-line-soft", className].join(" ")} />;
}
