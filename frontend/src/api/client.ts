/**
 * Creates the `GapFinderClient` used for every backend call (Req 18.1, 18.4).
 *
 * - The base URL is `API_BASE_URL` (`VITE_API_BASE_URL`, default `http://localhost:8000`).
 * - Only the `Authorization`, `Content-Type` and `Accept` headers are sent. The SDK sets
 *   these three, and `Authorization` only while it holds an access token. The `fetch`
 *   given to the SDK drops any other header as a safeguard.
 * - Token persistence and sign-out handling belong to the Session_Manager, which passes
 *   `tokens`, `onTokensChanged` and `onAuthLost` here.
 */
import { GapFinderClient, type GapFinderClientOptions } from "@gapfinder/api-client";

import { API_BASE_URL } from "../config";

/** Request headers the Web_App may send (Req 18.4), lower case. */
export const ALLOWED_REQUEST_HEADERS: readonly string[] = ["authorization", "content-type", "accept"];

/** Returns only the allowed headers of `headers`. Names are matched case-insensitively. */
export function filterRequestHeaders(headers: HeadersInit | undefined): Record<string, string> {
  const result: Record<string, string> = {};
  if (headers === undefined) return result;
  const entries: Array<[string, string]> =
    headers instanceof Headers
      ? Array.from(headers.entries())
      : Array.isArray(headers)
        ? headers.map(([name, value]): [string, string] => [name, value])
        : Object.entries(headers);
  for (const [name, value] of entries) {
    if (ALLOWED_REQUEST_HEADERS.includes(name.toLowerCase())) result[name] = value;
  }
  return result;
}

/** `fetch` that sends only the allowed headers. Reads `globalThis.fetch` on each call. */
const restrictedFetch: typeof fetch = (input, init) =>
  globalThis.fetch(input, { ...init, headers: filterRequestHeaders(init?.headers) });

export type CreateClientOptions = Pick<GapFinderClientOptions, "tokens" | "onTokensChanged" | "onAuthLost"> & {
  /** Overrides `API_BASE_URL`. Meant for tests. */
  baseUrl?: string;
  /** Overrides the transport. Meant for tests. The header restriction still applies. */
  fetch?: typeof fetch;
};

export function createGapFinderClient(options: CreateClientOptions = {}): GapFinderClient {
  const transport = options.fetch;
  const fetchImpl: typeof fetch =
    transport === undefined
      ? restrictedFetch
      : (input, init) => transport(input, { ...init, headers: filterRequestHeaders(init?.headers) });

  return new GapFinderClient({
    baseUrl: options.baseUrl ?? API_BASE_URL,
    tokens: options.tokens ?? null,
    ...(options.onTokensChanged !== undefined ? { onTokensChanged: options.onTokensChanged } : {}),
    ...(options.onAuthLost !== undefined ? { onAuthLost: options.onAuthLost } : {}),
    fetch: fetchImpl,
  });
}
