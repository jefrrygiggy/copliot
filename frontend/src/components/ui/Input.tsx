import { forwardRef, type InputHTMLAttributes } from "react";

interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  /** Optional label rendered under the input, all-caps, eyebrow style */
  label?: string;
  /** Render as a "field" style with single bottom hairline */
  fieldStyle?: "underline" | "box";
}

export const Input = forwardRef<HTMLInputElement, InputProps>(
  ({ label, fieldStyle = "box", className = "", ...rest }, ref) => {
    const base =
      "w-full text-body-md text-ink-primary placeholder:text-ink-tertiary transition-colors duration-quick";
    const styled =
      fieldStyle === "underline"
        ? "border-0 border-b border-line-soft focus:border-amber py-2 px-0 rounded-none bg-transparent"
        : "hairline focus:border-amber bg-inset px-3 h-9 rounded-sm";

    return (
      <div className="flex flex-col">
        <input
          ref={ref}
          {...rest}
          className={[base, styled, className].join(" ")}
        />
        {label && (
          <span className="eyebrow mt-2">{label}</span>
        )}
      </div>
    );
  }
);
Input.displayName = "Input";
