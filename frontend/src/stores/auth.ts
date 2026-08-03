import { computed, ref } from "vue";
import { defineStore } from "pinia";
import { authApi, type User } from "../api";
import { clearTokens, saveTokens } from "../api/client";

export const useAuthStore = defineStore("auth", () => {
  const user = ref<User | null>(null);
  const loading = ref(false);
  const authenticated = computed(() => Boolean(user.value));
  const isAdmin = computed(() => user.value?.roles.some((role) => role.toUpperCase() === "ADMIN") ?? false);
  function can(permission: string): boolean {
    return isAdmin.value || (user.value?.permissions.includes(permission) ?? false);
  }

  function canAny(...permissions: string[]): boolean {
    return isAdmin.value || permissions.some((permission) => can(permission));
  }

  async function login(username: string, password: string): Promise<void> {
    loading.value = true;
    try { saveTokens(await authApi.login(username, password)); user.value = await authApi.me(); }
    catch (error) { clearTokens(); user.value = null; throw error; }
    finally { loading.value = false; }
  }

  async function loadUser(): Promise<void> {
    if (user.value) return;
    // No in-memory access token is required here: if the token is missing
    // (e.g. after a page reload), the api client's 401 interceptor silently
    // refreshes it via the HttpOnly cookie before re-attempting /users/me.
    try { user.value = await authApi.me(); }
    catch { clearTokens(); user.value = null; throw new Error("Authentication expired"); }
  }

  async function logout(): Promise<void> {
    try { await authApi.logout(); } catch { /* local logout still completes */ }
    finally { clearTokens(); user.value = null; }
  }

  return { user, loading, authenticated, isAdmin, can, canAny, login, loadUser, logout };
});
