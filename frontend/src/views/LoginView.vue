<script setup lang="ts">
import { ref } from "vue";
import { useRoute, useRouter } from "vue-router";
import { Check, Eye, EyeOff, LockKeyhole, ShieldCheck, Sparkles } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import LanguageSwitch from "../components/LanguageSwitch.vue";
import { useAuthStore } from "../stores/auth";
import { getErrorMessage } from "../api/client";

const { t } = useI18n();
const auth = useAuthStore();
const router = useRouter();
const route = useRoute();
const username = ref("admin_demo");
const password = ref("Demo@2026!");
const showPassword = ref(false);
const error = ref("");

function useDemo(account: string): void {
  username.value = account;
  password.value = "Demo@2026!";
}

async function submit(): Promise<void> {
  error.value = "";
  try {
    await auth.login(username.value.trim(), password.value);
    const redirect = typeof route.query.redirect === "string" ? route.query.redirect : "/dashboard";
    await router.replace(redirect);
  } catch (cause) { error.value = getErrorMessage(cause, t("login.error")); }
}
</script>

<template>
  <main class="login-page">
    <section class="login-showcase">
      <div class="showcase-grid" />
      <div class="login-brand">
        <span class="brand-mark"><Sparkles :size="23" /></span>
        <span><strong>{{ t("brand.name") }}</strong><small>{{ t("brand.subtitle") }}</small></span>
      </div>
      <div class="login-pitch">
        <span class="eyebrow">{{ t("login.eyebrow") }}</span>
        <h1>{{ t("login.title") }}</h1>
        <p>{{ t("login.description") }}</p>
        <div class="feature-list">
          <div v-for="index in 3" :key="index" class="feature-item"><span><Check :size="14" /></span>{{ t(`login.feature${index}`) }}</div>
        </div>
      </div>
      <div class="login-foot"><ShieldCheck :size="15" />{{ t("login.secure") }}</div>
    </section>
    <section class="login-panel">
      <LanguageSwitch />
      <div class="login-form-wrap">
        <h2>{{ t("login.welcome") }}</h2>
        <p>{{ t("login.hint") }}</p>
        <form class="login-form" @submit.prevent="submit">
          <div class="form-field">
            <label for="username">{{ t("login.username") }}</label>
            <input id="username" v-model="username" class="input" autocomplete="username" :placeholder="t('login.usernamePlaceholder')" required />
          </div>
          <div class="form-field">
            <label for="password">{{ t("login.password") }}</label>
            <div class="password-field">
              <input id="password" v-model="password" class="input" :type="showPassword ? 'text' : 'password'" autocomplete="current-password" :placeholder="t('login.passwordPlaceholder')" required />
              <button type="button" class="icon-button" @click="showPassword = !showPassword"><EyeOff v-if="showPassword" :size="17" /><Eye v-else :size="17" /></button>
            </div>
          </div>
          <div v-if="error" class="inline-alert alert-error">{{ error }}</div>
          <button class="button button-primary login-submit" type="submit" :disabled="auth.loading">
            <span v-if="auth.loading" class="spinner" /><LockKeyhole v-else :size="17" />{{ auth.loading ? t("login.submitting") : t("login.submit") }}
          </button>
        </form>
        <div class="demo-accounts">
          <span>{{ t("login.demoChoose") }}</span>
          <div>
            <button type="button" :class="{ active: username === 'finance_demo' }" @click="useDemo('finance_demo')"><strong>{{ t("roleNames.finance") }}</strong><small>finance_demo</small></button>
            <button type="button" :class="{ active: username === 'knowledge_demo' }" @click="useDemo('knowledge_demo')"><strong>{{ t("roleNames.knowledgeManager") }}</strong><small>knowledge_demo</small></button>
            <button type="button" :class="{ active: username === 'engineer_demo' }" @click="useDemo('engineer_demo')"><strong>{{ t("roleNames.engineer") }}</strong><small>engineer_demo</small></button>
            <button type="button" :class="{ active: username === 'admin_demo' }" @click="useDemo('admin_demo')"><strong>{{ t("roleNames.admin") }}</strong><small>admin_demo</small></button>
          </div>
          <p>{{ t("login.demoPassword") }} <code>Demo@2026!</code></p>
        </div>
      </div>
    </section>
  </main>
</template>
