export const DEFAULT_API_BASE_URL = "http://localhost:8000";

/** Returns the configured backend base URL, or the default when unset or empty. */
export function resolveApiBaseUrl(value: unknown): string {
  if (typeof value !== "string") return DEFAULT_API_BASE_URL;
  const trimmed = value.trim();
  return trimmed === "" ? DEFAULT_API_BASE_URL : trimmed;
}

export const API_BASE_URL: string = resolveApiBaseUrl(import.meta.env.VITE_API_BASE_URL);
