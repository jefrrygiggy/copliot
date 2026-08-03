<script setup lang="ts">
import { Inbox } from "@lucide/vue";
defineProps<{ title: string; description?: string }>();
</script>

<template>
  <div class="empty-state">
    <div class="empty-icon"><slot name="icon"><Inbox :size="24" /></slot></div>
    <strong>{{ title }}</strong>
    <p v-if="description">{{ description }}</p>
    <slot />
  </div>
</template>

