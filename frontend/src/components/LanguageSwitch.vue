<script setup lang="ts">
import { Languages } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import { setLocale, type AppLocale } from "../i18n";

const { locale } = useI18n({ useScope: "global" });
function change(value: string): void { setLocale(value as AppLocale); }
</script>

<template>
  <label class="language-switch" aria-label="Language">
    <Languages :size="16" />
    <select :value="locale" @change="change(($event.target as HTMLSelectElement).value)">
      <option value="zh-CN">中文</option>
      <option value="en-US">English</option>
    </select>
  </label>
</template>

