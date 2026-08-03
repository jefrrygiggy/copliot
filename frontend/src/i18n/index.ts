import { createI18n } from "vue-i18n";
import { messages } from "./messages";

export type AppLocale = "zh-CN" | "en-US";

const stored = localStorage.getItem("copilot_locale");
const initialLocale: AppLocale = stored === "en-US" ? "en-US" : "zh-CN";

export const i18n = createI18n({
  legacy: false,
  locale: initialLocale,
  fallbackLocale: "zh-CN",
  messages,
});

export function setLocale(locale: AppLocale): void {
  i18n.global.locale.value = locale;
  localStorage.setItem("copilot_locale", locale);
  document.documentElement.lang = locale;
}

document.documentElement.lang = initialLocale;

