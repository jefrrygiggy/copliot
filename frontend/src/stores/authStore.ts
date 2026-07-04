import { create } from "zustand";
import { persist } from "zustand/middleware";
import axios from "axios";

interface User {
  id: string;
  username: string;
  email: string;
  roles: string[];
  department_id?: string | null;
  status?: number;
}

interface AuthState {
  accessToken: string | null;
  refreshToken: string | null;
  user: User | null;
  setTokens: (access: string, refresh: string) => void;
  setUser: (user: User) => void;
  logout: () => void;
}

export const useAuthStore = create<AuthState>()(
  persist(
    (set, get) => ({
      accessToken: null,
      refreshToken: null,
      user: null,
      setTokens: (accessToken, refreshToken) => set({ accessToken, refreshToken }),
      setUser: (user) => set({ user }),
      logout: () => {
        const { accessToken, refreshToken } = get();
        // Best-effort server-side revocation. Use a raw axios call (not the
        // interceptored `client`) so a 401 on the logout request itself does
        // not recurse back into the response interceptor → logout() → 401 loop.
        if (accessToken) {
          axios
            .post(
              "/api/v1/auth/logout",
              { refresh_token: refreshToken ?? null },
              { headers: { Authorization: `Bearer ${accessToken}` } }
            )
            .catch(() => {});
        }
        set({ accessToken: null, refreshToken: null, user: null });
        window.location.href = "/login";
      },
    }),
    {
      name: "copilot-auth",
      partialize: (state) => ({
        accessToken: state.accessToken,
        refreshToken: state.refreshToken,
        user: state.user,
      }),
    }
  )
);
