<script setup lang="ts">
import { computed } from "vue";
import { useI18n } from "vue-i18n";

const props = defineProps<{ status: string }>();
const { t, te } = useI18n();
const normalized = computed(() => props.status || "unknown");
const label = computed(() => te(`status.${normalized.value}`) ? t(`status.${normalized.value}`) : normalized.value);
const tone = computed(() => {
  const value = normalized.value.toUpperCase();
  if (["READY", "INDEXED", "RESOLVED", "CONNECTED"].includes(value)) return "success";
  if (["FAILED", "DELETED", "ERROR"].includes(value)) return "danger";
  if (["UPLOADING", "PROCESSING", "INDEXING"].includes(value)) return "progress";
  return "warning";
});
</script>

<template><span class="status-badge" :class="`status-${tone}`"><i />{{ label }}</span></template>

