/**
 * Unit tests for the Session_Manager (the real class, with a fake `fetch` as transport).
 *
 * Covers restore success and 401, sign-in 401, 503 with the refresh token kept, role
 * rejection, sign-out clearing storage and caches, and the rule that tokens never reach
 * `localStorage`, cookies or the address.
 *
 * Requirements: 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.10, 2.11, 18.7, 18.8, 18.9
 */
import { ApiError } from "@gapfinder/api-client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  ACCOUNT_CREATED_MESSAGE,
  AUTH_UNAVAILABLE_MESSAGE,
  RESTORE_FAILED_MESSAGE,
  ROLE_UNSUPPORTED_MESSAGE,
  SESSION_EXPIRED_MESSAGE,
  SIGN_IN_INCOMPLETE_MESSAGE,
  SessionManager,
  type SessionManagerOptions,
  type SessionState,
} from "../../src/session/SessionManager";
import { REFRESH_TOKEN_KEY, topicsKey } from "../../src/stores/storage";

const BASE = "http://api.test";
const USER_ID = "11111111-1111-4111-8111-111111111111";
const OTHER_USER_ID = "22222222-2222-4222-8222-222222222222";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function b64url(value: unknown): string {
  return btoa(JSON.stringify(value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

/** Builds an unsigned JWT-shaped string with the given payload. */
function makeJwt(payload: Record<string, unknown>): string {
  return `${b64url({ alg: "none", typ: "JWT" })}.${b64url(payload)}.sig`;
}

/** Pass `null` as the role to build a payload without a `role` claim. */
function accessFor(role: string | null = "student", sub: string = USER_ID): string {
  return makeJwt(role === null ? { sub } : { sub, role });
}

function tokenBody(access: string, refresh: string): Record<string, unknown> {
  return { access_token: access, refresh_token: refresh, token_type: "bearer" };
}

type Responder = () => Response | Promise<Response>;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

interface RecordedCall {
  path: string;
  method: string;
  headers: Record<string, string>;
  body: unknown;
}

/** Fake backend: queue one responder per request path. Unqueued paths answer 500. */
class FakeBackend {
  readonly calls: RecordedCall[] = [];
  private readonly queues = new Map<string, Responder[]>();

  on(path: string, ...responders: Responder[]): this {
    this.queues.set(path, [...(this.queues.get(path) ?? []), ...responders]);
    return this;
  }

  callsTo(path: string): RecordedCall[] {
    return this.calls.filter((c) => c.path === path);
  }

  readonly fetch: typeof fetch = async (input, init) => {
    const url = new URL(String(input));
    const headers: Record<string, string> = {};
    for (const [name, value] of Object.entries((init?.headers ?? {}) as Record<string, string>)) {
      headers[name.toLowerCase()] = value;
    }
    const raw = init?.body;
    this.calls.push({
      path: url.pathname,
      method: init?.method ?? "GET",
      headers,
      body: typeof raw === "string" ? (JSON.parse(raw) as unknown) : undefined,
    });
    const queue = this.queues.get(url.pathname);
    const next = queue?.shift();
    if (next === undefined) return jsonResponse({ detail: "unexpected call" }, 500);
    return next();
  };
}

const ok = (body: unknown, status = 200): Responder => () => jsonResponse(body, status);
const fail = (status: number, detail = "error"): Responder => () => jsonResponse({ detail }, status);
const networkDown: Responder = () => {
  throw new TypeError("Failed to fetch");
};

function createManager(backend: FakeBackend, extra: Partial<SessionManagerOptions> = {}) {
  const clearCaches = vi.fn<(userId: string | null) => void>();
  const manager = new SessionManager({ baseUrl: BASE, fetch: backend.fetch, clearCaches, ...extra });
  const states: SessionState[] = [];
  manager.subscribe((s) => states.push(s));
  return { manager, clearCaches, states };
}

function signedOutState(manager: SessionManager): Extract<SessionState, { status: "signedOut" }> {
  const state = manager.getState();
  if (state.status !== "signedOut") throw new Error(`expected signedOut, got ${state.status}`);
  return state;
}

function signedInUser(manager: SessionManager) {
  const state = manager.getState();
  if (state.status !== "signedIn") throw new Error(`expected signedIn, got ${state.status}`);
  return state.user;
}

/** Every key and value held in a Storage, as one searchable string. */
function dump(storage: Storage): string {
  const parts: string[] = [];
  for (let i = 0; i < storage.length; i += 1) {
    const key = storage.key(i) as string;
    parts.push(key, storage.getItem(key) ?? "");
  }
  return parts.join("\n");
}

function expectNoTokenOutsideSessionStorage(...secrets: string[]): void {
  const everywhere = [dump(localStorage), document.cookie, window.location.href].join("\n");
  for (const secret of secrets) expect(everywhere).not.toContain(secret);
}

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
});

afterEach(() => {
  localStorage.clear();
  sessionStorage.clear();
  vi.restoreAllMocks();
});

// ---------------------------------------------------------------------------
// Restore (Req 2.5, 2.6, 2.8, 2.10, 2.11)
// ---------------------------------------------------------------------------

describe("SessionManager.restore", () => {
  it("starts signedOut and makes no request when no refresh token is stored", async () => {
    const backend = new FakeBackend();
    const { manager } = createManager(backend);

    expect(manager.getState()).toEqual({ status: "signedOut" });
    await manager.restore();

    expect(manager.getState()).toEqual({ status: "signedOut" });
    expect(backend.calls).toHaveLength(0);
  });

  it("starts in restoring, refreshes with the stored token and signs in from the new access token", async () => {
    sessionStorage.setItem(REFRESH_TOKEN_KEY, "refresh-old");
    const access = accessFor("teacher");
    const backend = new FakeBackend().on("/api/auth/refresh", ok(tokenBody(access, "refresh-new")));
    const { manager, states } = createManager(backend);

    expect(manager.getState()).toEqual({ status: "restoring" });
    await manager.restore();

    expect(manager.getState()).toEqual({ status: "signedIn", user: { id: USER_ID, role: "teacher" } });
    expect(states.at(-1)?.status).toBe("signedIn");

    const calls = backend.callsTo("/api/auth/refresh");
    expect(calls).toHaveLength(1);
    expect(calls[0]?.method).toBe("POST");
    expect(calls[0]?.body).toEqual({ refresh_token: "refresh-old" });
    expect(calls[0]?.headers["authorization"]).toBeUndefined();

    expect(manager.getAccessToken()).toBe(access);
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBe("refresh-new");
    expectNoTokenOutsideSessionStorage(access, "refresh-new", "refresh-old");
  });

  it("shares one refresh between concurrent restore calls", async () => {
    sessionStorage.setItem(REFRESH_TOKEN_KEY, "refresh-old");
    const backend = new FakeBackend().on("/api/auth/refresh", ok(tokenBody(accessFor(), "refresh-new")));
    const { manager } = createManager(backend);

    await Promise.all([manager.restore(), manager.restore()]);

    expect(backend.callsTo("/api/auth/refresh")).toHaveLength(1);
    expect(manager.getState().status).toBe("signedIn");
  });

  it("signs out with the expired-session message on 401, removes the refresh token and clears caches", async () => {
    sessionStorage.setItem(REFRESH_TOKEN_KEY, "refresh-old");
    const backend = new FakeBackend().on("/api/auth/refresh", fail(401, "Invalid refresh token"));
    const { manager, clearCaches } = createManager(backend);

    await manager.restore();

    expect(signedOutState(manager).message).toBe(SESSION_EXPIRED_MESSAGE);
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBeNull();
    expect(manager.getAccessToken()).toBeNull();
    expect(clearCaches).toHaveBeenCalledTimes(1);
    expect(clearCaches).toHaveBeenCalledWith(null);
  });

  it("keeps the refresh token and offers a retry on 503, then restores with the same token", async () => {
    sessionStorage.setItem(REFRESH_TOKEN_KEY, "refresh-old");
    const access = accessFor("student");
    const backend = new FakeBackend().on(
      "/api/auth/refresh",
      fail(503, "unavailable"),
      ok(tokenBody(access, "refresh-new")),
    );
    const { manager, clearCaches } = createManager(backend);

    await manager.restore();

    const state = signedOutState(manager);
    expect(state.message).toBe(AUTH_UNAVAILABLE_MESSAGE);
    expect(state.canRetryRestore).toBe(true);
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBe("refresh-old");
    expect(clearCaches).not.toHaveBeenCalled();

    await manager.restore();

    const calls = backend.callsTo("/api/auth/refresh");
    expect(calls).toHaveLength(2);
    expect(calls[1]?.body).toEqual({ refresh_token: "refresh-old" });
    expect(manager.getState()).toEqual({ status: "signedIn", user: { id: USER_ID, role: "student" } });
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBe("refresh-new");
  });

  it("keeps the refresh token and shows the generic message when the network is down", async () => {
    sessionStorage.setItem(REFRESH_TOKEN_KEY, "refresh-old");
    const backend = new FakeBackend().on("/api/auth/refresh", networkDown);
    const { manager } = createManager(backend);

    await manager.restore();

    const state = signedOutState(manager);
    expect(state.message).toBe(RESTORE_FAILED_MESSAGE);
    expect(state.canRetryRestore).toBe(true);
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBe("refresh-old");
  });

  it.each([
    ["an undecodable access token", "not-a-jwt", SIGN_IN_INCOMPLETE_MESSAGE],
    ["a token without sub", makeJwt({ role: "student" }), SIGN_IN_INCOMPLETE_MESSAGE],
    ["an unsupported role", accessFor("guest"), ROLE_UNSUPPORTED_MESSAGE],
  ])("discards the pair and removes the refresh token for %s", async (_name, access, message) => {
    sessionStorage.setItem(REFRESH_TOKEN_KEY, "refresh-old");
    const backend = new FakeBackend().on("/api/auth/refresh", ok(tokenBody(access, "refresh-new")));
    const { manager } = createManager(backend);

    await manager.restore();

    expect(signedOutState(manager).message).toBe(message);
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBeNull();
    expect(manager.getAccessToken()).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Sign in (Req 2.2, 2.3, 2.8, 2.10)
// ---------------------------------------------------------------------------

describe("SessionManager.login", () => {
  it.each(["student", "teacher", "admin"] as const)("signs in a %s from the access token payload", async (role) => {
    const access = accessFor(role);
    const backend = new FakeBackend().on("/api/auth/login", ok(tokenBody(access, "refresh-1")));
    const { manager, states } = createManager(backend);

    await manager.login("ada@example.com", "secret-pass");

    expect(manager.getState()).toEqual({
      status: "signedIn",
      user: { id: USER_ID, role, email: "ada@example.com" },
    });
    expect(states.map((s) => s.status)).toEqual(["signedIn"]);

    const [call] = backend.callsTo("/api/auth/login");
    expect(call?.method).toBe("POST");
    expect(call?.body).toEqual({ email: "ada@example.com", password: "secret-pass" });
    expect(manager.getAccessToken()).toBe(access);
  });

  it("keeps the access token in memory and the refresh token in sessionStorage only", async () => {
    const access = accessFor("student");
    const backend = new FakeBackend().on("/api/auth/login", ok(tokenBody(access, "refresh-1")));
    const { manager } = createManager(backend);
    const setItem = vi.spyOn(Storage.prototype, "setItem");

    await manager.login("ada@example.com", "secret-pass");

    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBe("refresh-1");
    expect(dump(sessionStorage)).not.toContain(access);
    expect(dump(sessionStorage)).not.toContain("secret-pass");
    expect(localStorage.length).toBe(0);
    expectNoTokenOutsideSessionStorage(access, "refresh-1", "secret-pass");
    // The only storage write is the refresh token key (and it landed in sessionStorage, checked above).
    expect(setItem.mock.calls.map(([key]) => key)).toEqual([REFRESH_TOKEN_KEY]);
  });

  it("sends the access token as a Bearer header on later calls", async () => {
    const access = accessFor("teacher");
    const backend = new FakeBackend()
      .on("/api/auth/login", ok(tokenBody(access, "refresh-1")))
      .on("/api/teacher/classes", ok({ items: [], total: 0 }));
    const { manager } = createManager(backend);

    await manager.login("t@example.com", "secret-pass");
    await manager.getClient().listClasses();

    expect(backend.callsTo("/api/teacher/classes")[0]?.headers["authorization"]).toBe(`Bearer ${access}`);
  });

  it("rejects with ApiError 401, stays signed out and stores no tokens", async () => {
    const backend = new FakeBackend().on("/api/auth/login", fail(401, "Incorrect email or password"));
    const { manager, clearCaches } = createManager(backend);

    const error = await manager.login("ada@example.com", "wrong-pass").catch((e: unknown) => e);

    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(401);
    expect(manager.getState()).toEqual({ status: "signedOut" });
    expect(manager.getAccessToken()).toBeNull();
    expect(sessionStorage.length).toBe(0);
    expect(localStorage.length).toBe(0);
    expect(clearCaches).not.toHaveBeenCalled();
  });

  it("rejects with ApiError 503 and lets the same call be sent again with the same values", async () => {
    const access = accessFor("student");
    const backend = new FakeBackend().on(
      "/api/auth/login",
      fail(503, "unavailable"),
      ok(tokenBody(access, "refresh-1")),
    );
    const { manager } = createManager(backend);

    const error = await manager.login("ada@example.com", "secret-pass").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(503);
    expect(manager.getState()).toEqual({ status: "signedOut" });

    await manager.login("ada@example.com", "secret-pass");

    const calls = backend.callsTo("/api/auth/login");
    expect(calls).toHaveLength(2);
    expect(calls[1]?.body).toEqual(calls[0]?.body);
    expect(manager.getState().status).toBe("signedIn");
  });

  it.each([
    ["a role outside student, teacher and admin", accessFor("guest"), ROLE_UNSUPPORTED_MESSAGE],
    ["a missing role", accessFor(null), ROLE_UNSUPPORTED_MESSAGE],
    ["an empty sub", accessFor("student", ""), SIGN_IN_INCOMPLETE_MESSAGE],
    ["an undecodable access token", "garbage", SIGN_IN_INCOMPLETE_MESSAGE],
  ])("rejects a Token_Pair with %s and keeps no tokens", async (_name, access, message) => {
    const backend = new FakeBackend().on("/api/auth/login", ok(tokenBody(access, "refresh-1")));
    const { manager } = createManager(backend);

    await manager.login("ada@example.com", "secret-pass");

    expect(signedOutState(manager).message).toBe(message);
    expect(manager.getAccessToken()).toBeNull();
    expect(manager.getClient().getTokens()).toBeNull();
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBeNull();
    expect(localStorage.length).toBe(0);
  });
});

describe("SessionManager.registerAndSignIn", () => {
  const body = { email: "new@example.com", password: "secret-pass", full_name: "New User", role: "student" as const };

  it("registers, then signs in with the same email and password", async () => {
    const backend = new FakeBackend()
      .on("/api/auth/register", ok({ id: USER_ID, email: body.email, full_name: body.full_name, role: "student" }, 201))
      .on("/api/auth/login", ok(tokenBody(accessFor("student"), "refresh-1")));
    const { manager } = createManager(backend);

    await manager.registerAndSignIn(body);

    expect(backend.callsTo("/api/auth/login")[0]?.body).toEqual({ email: body.email, password: body.password });
    expect(manager.getState()).toEqual({
      status: "signedIn",
      user: { id: USER_ID, role: "student", email: body.email, fullName: body.full_name },
    });
  });

  it("signs out with the account-created message and prefilled email when the sign-in fails", async () => {
    const backend = new FakeBackend()
      .on("/api/auth/register", ok({ id: USER_ID, email: body.email, full_name: body.full_name, role: "student" }, 201))
      .on("/api/auth/login", fail(503, "unavailable"));
    const { manager } = createManager(backend);

    await manager.registerAndSignIn(body);

    expect(manager.getState()).toEqual({
      status: "signedOut",
      message: ACCOUNT_CREATED_MESSAGE,
      prefillEmail: body.email,
    });
    expect(sessionStorage.length).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// Auth loss during use (Req 2.6, 18.7, 18.8)
// ---------------------------------------------------------------------------

describe("auth loss", () => {
  it("signs out, clears storage, caches and the Topic_Registry when a refresh is rejected with 401", async () => {
    const backend = new FakeBackend()
      .on("/api/auth/login", ok(tokenBody(accessFor("teacher"), "refresh-1")))
      .on("/api/teacher/classes", fail(401, "Token expired"))
      .on("/api/auth/refresh", fail(401, "Invalid refresh token"));
    const { manager, clearCaches, states } = createManager(backend);
    await manager.login("t@example.com", "secret-pass");
    localStorage.setItem(topicsKey(USER_ID), "[]");
    localStorage.setItem(topicsKey(OTHER_USER_ID), "[]");

    const error = await manager.getClient().listClasses().catch((e: unknown) => e);

    expect((error as ApiError).status).toBe(401);
    expect(signedOutState(manager).message).toBe(SESSION_EXPIRED_MESSAGE);
    expect(manager.getAccessToken()).toBeNull();
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBeNull();
    expect(clearCaches).toHaveBeenCalledTimes(1);
    expect(clearCaches).toHaveBeenCalledWith(USER_ID);
    expect(localStorage.getItem(topicsKey(USER_ID))).toBeNull();
    expect(localStorage.getItem(topicsKey(OTHER_USER_ID))).toBe("[]");
    expect(states.filter((s) => s.status === "signedOut")).toHaveLength(1);
  });

  it("clears caches before it publishes the signed-out state", async () => {
    const backend = new FakeBackend()
      .on("/api/auth/login", ok(tokenBody(accessFor("teacher"), "refresh-1")))
      .on("/api/teacher/classes", fail(401))
      .on("/api/auth/refresh", fail(401));
    const order: string[] = [];
    const { manager } = createManager(backend, { clearCaches: () => order.push("clearCaches") });
    manager.subscribe((s) => order.push(s.status));
    await manager.login("t@example.com", "secret-pass");

    await manager.getClient().listClasses().catch(() => undefined);

    expect(order).toEqual(["signedIn", "clearCaches", "signedOut"]);
  });

  it("keeps the session when a refresh fails with 503", async () => {
    const backend = new FakeBackend()
      .on("/api/auth/login", ok(tokenBody(accessFor("teacher"), "refresh-1")))
      .on("/api/teacher/classes", fail(401))
      .on("/api/auth/refresh", fail(503));
    const { manager, clearCaches } = createManager(backend);
    await manager.login("t@example.com", "secret-pass");

    await manager.getClient().listClasses().catch(() => undefined);

    expect(manager.getState().status).toBe("signedIn");
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBe("refresh-1");
    expect(clearCaches).not.toHaveBeenCalled();
  });
});

// ---------------------------------------------------------------------------
// Sign out (Req 2.7, 2.8, 18.7, 18.8)
// ---------------------------------------------------------------------------

describe("SessionManager.logout", () => {
  async function signedInManager(backend: FakeBackend, extra: Partial<SessionManagerOptions> = {}) {
    backend.on("/api/auth/login", ok(tokenBody(accessFor("student"), "refresh-1")));
    const created = createManager(backend, extra);
    await created.manager.login("ada@example.com", "secret-pass");
    return created;
  }

  it("calls logout with the refresh token, then clears tokens, Current_User, caches and the Topic_Registry", async () => {
    const backend = new FakeBackend().on("/api/auth/logout", () => new Response(null, { status: 204 }));
    const { manager, clearCaches } = await signedInManager(backend);
    const access = manager.getAccessToken();
    localStorage.setItem(topicsKey(USER_ID), '{"version":1,"entries":[]}');
    localStorage.setItem(topicsKey(OTHER_USER_ID), '{"version":1,"entries":[]}');

    await manager.logout();

    const [call] = backend.callsTo("/api/auth/logout");
    expect(call?.method).toBe("POST");
    expect(call?.body).toEqual({ refresh_token: "refresh-1" });
    expect(call?.headers["authorization"]).toBe(`Bearer ${access}`);

    expect(manager.getState()).toEqual({ status: "signedOut" });
    expect(manager.getAccessToken()).toBeNull();
    expect(manager.getClient().getTokens()).toBeNull();
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBeNull();
    expect(clearCaches).toHaveBeenCalledTimes(1);
    expect(clearCaches).toHaveBeenCalledWith(USER_ID);
    expect(localStorage.getItem(topicsKey(USER_ID))).toBeNull();
    expect(localStorage.getItem(topicsKey(OTHER_USER_ID))).not.toBeNull();
  });

  it("clears caches before it publishes the signed-out state", async () => {
    const backend = new FakeBackend().on("/api/auth/logout", () => new Response(null, { status: 204 }));
    const order: string[] = [];
    const { manager } = await signedInManager(backend, { clearCaches: () => order.push("clearCaches") });
    manager.subscribe((s) => order.push(s.status));

    await manager.logout();

    expect(order).toEqual(["clearCaches", "signedOut"]);
  });

  it.each([
    ["a 500 response", fail(500)],
    ["a 401 response", fail(401)],
    ["a network failure", networkDown],
  ])("clears everything even when the logout call ends with %s", async (_name, responder) => {
    const backend = new FakeBackend().on("/api/auth/logout", responder);
    const { manager, clearCaches } = await signedInManager(backend);

    await expect(manager.logout()).resolves.toBeUndefined();

    expect(manager.getState()).toEqual({ status: "signedOut" });
    expect(manager.getAccessToken()).toBeNull();
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBeNull();
    expect(clearCaches).toHaveBeenCalledWith(USER_ID);
  });

  it("still signs out when the clearCaches callback throws", async () => {
    const backend = new FakeBackend().on("/api/auth/logout", () => new Response(null, { status: 204 }));
    const { manager } = await signedInManager(backend, {
      clearCaches: () => {
        throw new Error("cache failure");
      },
    });

    await manager.logout();

    expect(manager.getState()).toEqual({ status: "signedOut" });
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBeNull();
  });

  it("on 503 rejects, stays signed in and keeps the refresh token, then retries with the same token", async () => {
    const backend = new FakeBackend().on(
      "/api/auth/logout",
      fail(503, "unavailable"),
      () => new Response(null, { status: 204 }),
    );
    const { manager, clearCaches } = await signedInManager(backend);
    const access = manager.getAccessToken();

    const error = await manager.logout().catch((e: unknown) => e);

    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(503);
    expect(manager.getState().status).toBe("signedIn");
    expect(signedInUser(manager).id).toBe(USER_ID);
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBe("refresh-1");
    expect(manager.getAccessToken()).toBe(access);
    expect(clearCaches).not.toHaveBeenCalled();

    await manager.logout();

    const calls = backend.callsTo("/api/auth/logout");
    expect(calls).toHaveLength(2);
    expect(calls[1]?.body).toEqual({ refresh_token: "refresh-1" });
    expect(manager.getState()).toEqual({ status: "signedOut" });
    expect(sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBeNull();
    expect(clearCaches).toHaveBeenCalledWith(USER_ID);
  });

  it("leaves no token anywhere after sign-out", async () => {
    const backend = new FakeBackend().on("/api/auth/logout", () => new Response(null, { status: 204 }));
    const { manager } = await signedInManager(backend);
    const access = manager.getAccessToken() as string;

    await manager.logout();

    expect(sessionStorage.length).toBe(0);
    expectNoTokenOutsideSessionStorage(access, "refresh-1");
  });
});
