/**
 * Unit tests for the SDK additions: `GapFinderClient.refresh()` and the per-call `timeoutMs`.
 *
 * Requirements: 2.5, 5.3
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, GapFinderClient, REQUEST_TIMEOUT_CODE, type AuthTokens } from "@gapfinder/api-client";

const BASE = "http://api.test";
const START: AuthTokens = { accessToken: "access-1", refreshToken: "refresh-1" };

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

/** A fetch that never answers and rejects with an `AbortError` when its signal aborts. */
function hangingFetch(): ReturnType<typeof vi.fn> {
  return vi.fn((_url: unknown, init?: RequestInit) => {
    return new Promise<Response>((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
    });
  });
}

function makeClient(fetchImpl: ReturnType<typeof vi.fn>, tokens: AuthTokens | null = START) {
  const onTokensChanged = vi.fn();
  const onAuthLost = vi.fn();
  const client = new GapFinderClient({
    baseUrl: BASE,
    tokens,
    fetch: fetchImpl as unknown as typeof fetch,
    onTokensChanged,
    onAuthLost,
  });
  return { client, onTokensChanged, onAuthLost };
}

afterEach(() => {
  vi.useRealTimers();
});

describe("GapFinderClient.refresh", () => {
  it("returns the new token pair, stores it and notifies onTokensChanged", async () => {
    const fetchMock = vi.fn(async () =>
      json({ access_token: "access-2", refresh_token: "refresh-2", token_type: "bearer" }),
    );
    const { client, onTokensChanged } = makeClient(fetchMock);

    const pair = await client.refresh();

    expect(pair.access_token).toBe("access-2");
    expect(pair.refresh_token).toBe("refresh-2");
    expect(client.getTokens()).toEqual({ accessToken: "access-2", refreshToken: "refresh-2" });
    expect(onTokensChanged).toHaveBeenCalledWith({ accessToken: "access-2", refreshToken: "refresh-2" });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(`${BASE}/api/auth/refresh`);
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({ refresh_token: "refresh-1" });
  });

  it("throws ApiError and clears the session when the server rejects with 401", async () => {
    const fetchMock = vi.fn(async () => json({ detail: "Invalid refresh token" }, 401));
    const { client, onAuthLost } = makeClient(fetchMock);

    const error = await client.refresh().catch((e: unknown) => e);

    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(401);
    expect((error as ApiError).message).toBe("Invalid refresh token");
    expect(client.getTokens()).toBeNull();
    expect(onAuthLost).toHaveBeenCalledTimes(1);
  });

  it("throws ApiError and keeps the tokens on a 5xx response", async () => {
    const fetchMock = vi.fn(async () => json({ detail: "boom" }, 503));
    const { client, onAuthLost } = makeClient(fetchMock);

    const error = await client.refresh().catch((e: unknown) => e);

    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(503);
    expect(client.getTokens()).toEqual(START);
    expect(onAuthLost).not.toHaveBeenCalled();
  });

  it("throws an ApiError with status 0 on a network failure and keeps the tokens", async () => {
    const fetchMock = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    });
    const { client } = makeClient(fetchMock);

    const error = await client.refresh().catch((e: unknown) => e);

    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(0);
    expect(client.getTokens()).toEqual(START);
  });

  it("throws ApiError 401 without a network call when no refresh token is held", async () => {
    const fetchMock = vi.fn();
    const { client } = makeClient(fetchMock, null);

    const error = await client.refresh().catch((e: unknown) => e);

    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(401);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("per-call timeoutMs", () => {
  it("aborts the request after timeoutMs and rejects with a timeout ApiError", async () => {
    vi.useFakeTimers();
    const fetchMock = hangingFetch();
    const { client } = makeClient(fetchMock);

    const pending = client.health({ timeoutMs: 500 }).catch((e: unknown) => e);
    await vi.advanceTimersByTimeAsync(499);
    const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1];
    expect(init.signal?.aborted).toBe(false);

    await vi.advanceTimersByTimeAsync(1);
    const error = await pending;

    expect(init.signal?.aborted).toBe(true);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(0);
    expect((error as ApiError).code).toBe(REQUEST_TIMEOUT_CODE);
    expect((error as ApiError).isTimeout).toBe(true);
  });

  it("does not abort a request that finishes before timeoutMs", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(async () => json({ status: "ok" }));
    const { client } = makeClient(fetchMock);

    const result = await client.health({ timeoutMs: 500 });
    expect(result).toEqual({ status: "ok" });

    const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1];
    await vi.advanceTimersByTimeAsync(1000);
    expect(init.signal?.aborted).toBe(false);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("applies timeoutMs to refresh()", async () => {
    vi.useFakeTimers();
    const { client } = makeClient(hangingFetch());

    const pending = client.refresh({ timeoutMs: 100 }).catch((e: unknown) => e);
    await vi.advanceTimersByTimeAsync(100);
    const error = await pending;

    expect((error as ApiError).isTimeout).toBe(true);
    expect(client.getTokens()).toEqual(START);
  });

  it("surfaces a caller abort as the platform AbortError, not a timeout", async () => {
    const { client } = makeClient(hangingFetch());
    const controller = new AbortController();

    const pending = client.health({ signal: controller.signal, timeoutMs: 5000 }).catch((e: unknown) => e);
    controller.abort();
    const error = await pending;

    expect(error).not.toBeInstanceOf(ApiError);
    expect((error as Error).name).toBe("AbortError");
  });
});

describe("timeoutMs omitted", () => {
  it("sets no timer and returns the normal response", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(async () => json({ status: "ok" }));
    const { client } = makeClient(fetchMock);

    const result = await client.health();

    expect(result).toEqual({ status: "ok" });
    expect(vi.getTimerCount()).toBe(0);
    const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1];
    expect(init.signal?.aborted).toBe(false);
  });

  it("never aborts a slow request when timeoutMs is omitted", async () => {
    vi.useFakeTimers();
    let release: (() => void) | undefined;
    const fetchMock = vi.fn(
      () =>
        new Promise<Response>((resolve) => {
          release = () => resolve(json({ status: "ok" }));
        }),
    );
    const { client } = makeClient(fetchMock);

    const pending = client.health();
    await vi.advanceTimersByTimeAsync(10 * 60 * 1000);
    const init = (fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1];
    expect(init.signal?.aborted).toBe(false);

    release?.();
    await expect(pending).resolves.toEqual({ status: "ok" });
  });

  it.each([0, -5, Number.NaN, Number.POSITIVE_INFINITY])("treats timeoutMs=%s as no timeout", async (timeoutMs) => {
    vi.useFakeTimers();
    const fetchMock = vi.fn(async () => json({ status: "ok" }));
    const { client } = makeClient(fetchMock);

    await expect(client.health({ timeoutMs })).resolves.toEqual({ status: "ok" });
    expect(vi.getTimerCount()).toBe(0);
  });
});
