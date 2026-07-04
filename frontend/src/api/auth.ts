import client from "./client";

export interface LoginRequest {
  username: string;
  password: string;
}

export interface RegisterRequest {
  username: string;
  email: string;
  password: string;
}

export interface AuthResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
}

export interface UserProfile {
  id: string;
  username: string;
  email: string;
  roles: string[];
  department_id?: string | null;
  status?: number;
}

export const authApi = {
  login: (data: LoginRequest) =>
    client.post<AuthResponse>("/auth/login", data),

  register: (data: RegisterRequest) =>
    client.post("/auth/register", data),

  refresh: (refresh_token: string) =>
    client.post<AuthResponse>("/auth/refresh", { refresh_token }),

  logout: (refresh_token?: string | null) =>
    client.post("/auth/logout", { refresh_token: refresh_token ?? null }),

  getProfile: () =>
    client.get<UserProfile>("/users/me"),
};
