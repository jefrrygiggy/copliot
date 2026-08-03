<script setup lang="ts">
import type { Component } from "vue";

defineProps<{ label: string; value: string | number; hint?: string; icon: Component; tone?: "teal" | "blue" | "amber" | "violet" }>();
</script>

<template>
  <article class="stat-card">
    <div class="stat-icon" :class="`tone-${tone ?? 'teal'}`"><component :is="icon" :size="20" /></div>
    <div class="stat-copy">
      <span>{{ label }}</span>
      <strong>{{ value }}</strong>
      <small v-if="hint">{{ hint }}</small>
    </div>
  </article>
</template>

