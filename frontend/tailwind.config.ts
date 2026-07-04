import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        // Atrium Nocturne palette
        canvas: "#08090B",
        panel: "#0E1014",
        elevated: "#15181D",
        inset: "#050608",

        ink: {
          DEFAULT: "#F5F2EC",
          primary: "#F5F2EC",
          secondary: "#A8A39B",
          tertiary: "#6B6862",
          quaternary: "#3A3834",
        },
        line: {
          faint: "rgba(245,242,236,0.06)",
          soft: "rgba(245,242,236,0.10)",
          strong: "rgba(245,242,236,0.18)",
        },
        amber: {
          DEFAULT: "#F59E0B",
          hover: "#FBBF24",
          quiet: "#92400E",
        },
        ok: "#7C9A6F",
        warn: "#C99A4B",
        err: "#B85450",
      },
      fontFamily: {
        display: [
          "Fraunces",
          "ui-serif",
          "Georgia",
          "PingFang SC",
          "serif",
        ],
        sans: [
          "Inter",
          "ui-sans-serif",
          "system-ui",
          "PingFang SC",
          "HarmonyOS Sans SC",
          "sans-serif",
        ],
        mono: [
          "JetBrains Mono",
          "ui-monospace",
          "SFMono-Regular",
          "Consolas",
          "monospace",
        ],
      },
      fontSize: {
        meta: ["11px", { lineHeight: "14px", letterSpacing: "0.06em" }],
        "body-sm": ["12px", { lineHeight: "18px", letterSpacing: "0.01em" }],
        "body-md": ["14px", { lineHeight: "22px" }],
        "body-lg": ["17px", { lineHeight: "28px" }],
        "heading-sm": ["13px", { lineHeight: "18px" }],
        "heading-md": ["16px", { lineHeight: "22px", letterSpacing: "-0.005em" }],
        "heading-lg": ["20px", { lineHeight: "28px", letterSpacing: "-0.01em" }],
        "display-md": ["28px", { lineHeight: "32px", letterSpacing: "-0.025em" }],
        "display-lg": ["40px", { lineHeight: "44px", letterSpacing: "-0.03em" }],
        "display-xl": ["56px", { lineHeight: "60px", letterSpacing: "-0.035em" }],
        "display-2xl": ["72px", { lineHeight: "76px", letterSpacing: "-0.04em" }],
      },
      borderRadius: {
        none: "0",
        xs: "2px",
        sm: "4px",
        md: "6px",
        lg: "10px",
      },
      boxShadow: {
        "glow-amber":
          "0 0 0 1px rgba(245,158,11,0.22), 0 0 24px rgba(245,158,11,0.18)",
        "inset-hairline": "inset 0 1px 0 rgba(255,255,255,0.04)",
      },
      transitionTimingFunction: {
        out: "cubic-bezier(0.22, 1, 0.36, 1)",
        spring: "cubic-bezier(0.34, 1.56, 0.64, 1)",
      },
      transitionDuration: {
        flash: "120ms",
        quick: "200ms",
        gentle: "320ms",
        slow: "560ms",
      },
      keyframes: {
        breathe: {
          "0%, 100%": { opacity: "0.55" },
          "50%": { opacity: "1" },
        },
        caretBlink: {
          "0%, 50%, 100%": { opacity: "1" },
          "25%, 75%": { opacity: "0.2" },
        },
        shimmer: {
          "0%": { backgroundPosition: "-200% 0" },
          "100%": { backgroundPosition: "200% 0" },
        },
        fadeUp: {
          "0%": { opacity: "0", transform: "translateY(4px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
      },
      animation: {
        breathe: "breathe 1.6s ease-in-out infinite",
        caret: "caretBlink 1.1s steps(1) infinite",
        shimmer: "shimmer 2.4s linear infinite",
        "fade-up": "fadeUp 320ms cubic-bezier(0.22, 1, 0.36, 1) both",
      },
    },
  },
  plugins: [],
} satisfies Config;
