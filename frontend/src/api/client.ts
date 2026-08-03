import axios, { AxiosError, type InternalAxiosRequestConfig } from "axios";

const API_BASE = "/api/v1";

// The access token lives only in module-scope memory - it is never persisted to
// localStorage, so an XSS payload cannot exfiltrate a long-lived credential.
// The refresh token travels in an HttpOnly cookie the browser attaches
// automatically (withCredentials) and JS cannot read. On a page reload the
// in-memory access token is lost and is silently re-minted via the cookie.
let accessToken: string | null = null;

export const api = axios.create({ baseURL: API_BASE, timeout: 30_000, withCredentials: true });
export const rootApi = axios.create({ baseURL: "/", timeout: 10_000, withCredentials: true });

api.interceptors.request.use((config) => {
  if (accessToken) config.headers.Authorization = `Bearer ${accessToken}`;
  return config;
});

let refreshing: Promise<string> | null = null;

// Mint a fresh access token using the HttpOnly refresh cookie. No token is
// passed in the body or read from storage - the cookie is sent automatically.
async function refreshAccessToken(): Promise<string> {
  const { data } = await axios.post<TokenResponse>(`${API_BASE}/auth/refresh`, {}, { withCredentials: true });
  setAccessToken(data.access_token);
  return data.access_token;
}

api.interceptors.response.use(
  (response) => response,
  async (error: AxiosError) => {
    const request = error.config as (InternalAxiosRequestConfig & { _retried?: boolean }) | undefined;
    if (error.response?.status !== 401 || !request || request._retried || request.url?.includes("/auth/")) {
      return Promise.reject(error);
    }
    request._retried = true;
    try {
      refreshing ??= refreshAccessToken().finally(() => { refreshing = null; });
      request.headers.Authorization = `Bearer ${await refreshing}`;
      return api(request);
    } catch (refreshError) {
      clearTokens();
      if (window.location.pathname !== "/login") window.location.assign("/login");
      return Promise.reject(refreshError);
    }
  },
);

export interface TokenResponse {
  access_token: string;
  // The refresh token is delivered via an HttpOnly cookie, never in the body.
  refresh_token: string | null;
  token_type: string;
  expires_in: number;
}

// Save only the access token (in memory). The refresh token is intentionally
// not stored here - it lives in the HttpOnly cookie set by the backend.
export function saveTokens(tokens: TokenResponse): void {
  accessToken = tokens.access_token;
}

export function setAccessToken(token: string): void { accessToken = token; }
export function clearTokens(): void { accessToken = null; }
export function getAccessToken(): string | null { return accessToken; }

export function getErrorMessage(error: unknown, fallback: string): string {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map((item) => item.msg ?? String(item)).join("; ");
  }
  return error instanceof Error ? error.message : fallback;
}
