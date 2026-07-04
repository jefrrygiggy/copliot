import { forwardRef, type ButtonHTMLAttributes, type ReactNode } from "react";

type Variant = "primary" | "ghost" | "quiet";
type Size = "sm" | "md";

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: Size;
  children: ReactNode;
}

const variants: Record<Variant, string> = {
  primary:
    "bg-amber text-canvas font-medium hover:bg-amber-hover hover:shadow-glow-amber active:bg-amber",
  ghost:
    "bg-transparent text-ink-primary hairline hover:bg-elevated hover:border-line-strong",
  quiet:
    "bg-transparent text-ink-secondary hover:text-ink-primary",
};

const sizes: Record<Size, string> = {
  sm: "h-7 px-3 text-body-sm rounded-sm",
  md: "h-9 px-4 text-body-md rounded-sm",
};

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  ({ variant = "primary", size = "md", className = "", children, ...rest }, ref) => {
    return (
      <button
        ref={ref}
        {...rest}
        className={[
          "inline-flex items-center justify-center gap-2",
          "transition-all duration-quick ease-out",
          "disabled:opacity-40 disabled:cursor-not-allowed",
          variants[variant],
          sizes[size],
          className,
        ].join(" ")}
      >
        {children}
      </button>
    );
  }
);
Button.displayName = "Button";
