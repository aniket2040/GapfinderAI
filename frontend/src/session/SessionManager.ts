/**
 * Session_Manager: a React-independent state machine around one `GapFinderClient`.
 *
 * - The access token lives in memory only. The refresh token is mirrored to
 *   `sessionStorage` only. Neither token, nor the password, is written anywhere
 *   else (Req 2.4, 18.9).
 * - States: `restoring` (load-time refresh in progress), `signedOut` and `signedIn`.
 * - On sign-out and on auth loss the manager clears the in-memory API cache (through
 *   the injected `clearCaches` callback) and the Topic_Registry of the user before it
 *   publishes the `signedOut` state (Req 18.7, 18.8).
 *
 * Failure contract:
 * - `login`, `registerAndSignIn` (registration step only), `logout` (503 only) and the
 *   API calls reject with the SDK's `ApiError`. The caller shows the message from the
 *   Error_Presenter (401 "Incorrect email or password", 409, 422, 503 with retry ...).
 * - Outcomes that are not API errors (undecodable token, unsupported role, expired
 *   session, account created but sign-in failed) are published as a `signedOut` state
 *   with a `message`, and the method resolves.
 *
 * Wiring: pass `clearCaches` when creating the manager in `main.tsx`, for example
 * `new SessionManager({ clearCaches: () => clearApiCache() })` using the clear function of
 * `requests/cache.ts`. The callback receives the id of the user who was signed in, or
 * `null` when no user was known (auth loss during the load-time refresh).
 *
 * Requirements: 1.5, 1.8, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.10, 2.11, 3.8, 3.10,
 * 18.7, 18.8, 18.9
 */
import { ApiError, type AuthTokens, type GapFinderClient, type RegisterRequest, type TokenResponse, type Uuid } from "@gapfinder/api-client";

import { createGapFinderClient } from "../api/client";
import { acceptSessionPayload, decodeTokenPayload, isUserRole, type UserRole } from "../logic/jwt/decodeTokenPayload";
import { REFRESH_TOKEN_KEY, sessionStorageAdapter, type StorageAdapter } from "../stores/storage";
import { clearTopicRegistry } from "../stores/topicRegistry";

/** Message shown after the session was lost or the load-time refresh returned 401 (Req 2.6, 2.11). */
export const SESSION_EXPIRED_MESSAGE = "Your session has expired. Please sign in again.";
/** Message for a 503 from sign-in, refresh or logout (Req 2.8). */
export const AUTH_UNAVAILABLE_MESSAGE = "Authentication service temporarily unavailable";
/** Message for a Token_Pair that cannot be decoded or lacks `sub` (Req 2.10). */
export const SIGN_IN_INCOMPLETE_MESSAGE = "Sign-in could not be completed.";
/** Message for a Token_Pair whose `role` is missing or unsupported (Req 2.10, 3.10). */
export const ROLE_UNSUPPORTED_MESSAGE = "Sign-in could not be completed: the account role is not supported.";
/** Message shown on the sign-in screen when registration worked but automatic sign-in failed (Req 1.8). */
export const ACCOUNT_CREATED_MESSAGE = "Your account was created. Please sign in.";
/** Message when the load-time refresh failed for a reason other than 401 or 503. */
export const RESTORE_FAILED_MESSAGE = "Your session could not be restored. Please try again.";

export interface CurrentUser {
  id: Uuid;
  role: UserRole;
  email?: string;
  fullName?: string;
}

export type SessionState =
  | { status: "restoring" }
  | {
      status: "signedOut";
      /** Message for the sign-in screen. */
      message?: string;
      /** Email to prefill on the sign-in screen (Req 1.8). */
      prefillEmail?: string;
      /** True when the refresh token is still stored and `restore()` can be called again (Req 2.8). */
      canRetryRestore?: boolean;
    }
  | { status: "signedIn"; user: CurrentUser };

export interface SessionManagerOptions {
  /**
   * Called on sign-out and on auth loss, before the `signedOut` state is published.
   * Must clear all in-memory cached API data (and any in-memory Topic_Registry state).
   * `userId` is the user who was signed in, or `null` when unknown.
   */
  clearCaches?: (userId: string | null) => void;
  /** Where the refresh token lives. Defaults to `sessionStorage`. */
  sessionStorage?: StorageAdapter;
  /** Where the persisted Topic_Registry lives. Defaults to `localStorage`. */
  topicStorage?: StorageAdapter;
  /** Overrides the API base URL. Meant for tests. */
  baseUrl?: string;
  /** Overrides the transport. Meant for tests. */
  fetch?: typeof fetch;
}

type Listener = (state: SessionState) => void;

type AuthenticateResult = { ok: true } | { ok: false; message: string };

export class SessionManager {
  private readonly storage: StorageAdapter;
  private readonly topicStorage: StorageAdapter | undefined;
  private readonly clearCaches: ((userId: string | null) => void) | undefined;
  private readonly client: GapFinderClient;
  private readonly listeners = new Set<Listener>();
  private accessToken: string | null = null;
  private restoreInFlight: Promise<void> | null = null;
  private state: SessionState;

  constructor(options: SessionManagerOptions = {}) {
    this.storage = options.sessionStorage ?? sessionStorageAdapter;
    this.topicStorage = options.topicStorage;
    this.clearCaches = options.clearCaches;

    const storedRefreshToken = this.readRefreshToken();
    this.client = createGapFinderClient({
      // Only the refresh token is available at startup; the empty access token means
      // the client sends no Authorization header until `refresh()` succeeds.
      tokens: storedRefreshToken === null ? null : { accessToken: "", refreshToken: storedRefreshToken },
      onTokensChanged: (tokens) => this.handleTokensChanged(tokens),
      onAuthLost: () => this.handleAuthLost(),
      ...(options.baseUrl !== undefined ? { baseUrl: options.baseUrl } : {}),
      ...(options.fetch !== undefined ? { fetch: options.fetch } : {}),
    });
    // Req 2.5, 3.2: protected screens wait while a stored refresh token is being restored.
    this.state = storedRefreshToken === null ? { status: "signedOut" } : { status: "restoring" };
  }

  // -------------------------------------------------------------------------
  // Observation
  // -------------------------------------------------------------------------

  getState(): SessionState {
    return this.state;
  }

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  /** The client used for every API call. Its token callbacks are owned by this manager. */
  getClient(): GapFinderClient {
    return this.client;
  }

  /** The in-memory access token, or `null` when signed out. */
  getAccessToken(): string | null {
    return this.accessToken;
  }

  // -------------------------------------------------------------------------
  // Commands
  // -------------------------------------------------------------------------

  /**
   * Restores the session from the refresh token in `sessionStorage` (Req 2.5).
   * Safe to call repeatedly: concurrent calls share one refresh, and the call is a no-op
   * while signed in or when no refresh token is stored.
   * Never rejects. Outcomes are published as state.
   */
  restore(): Promise<void> {
    if (this.restoreInFlight === null) {
      const attempt = this.doRestore().finally(() => {
        if (this.restoreInFlight === attempt) this.restoreInFlight = null;
      });
      this.restoreInFlight = attempt;
    }
    return this.restoreInFlight;
  }

  /**
   * Signs in (Req 2.2). Rejects with `ApiError` when the call fails (401, 503, ...).
   * A Token_Pair that cannot be accepted is discarded and published as a `signedOut`
   * state with a message (Req 2.10, 3.10); the promise resolves in that case.
   */
  async login(email: string, password: string): Promise<void> {
    const result = await this.authenticate(email, password, { email });
    if (!result.ok) this.setState({ status: "signedOut", message: result.message });
  }

  /**
   * Registers, then signs in with the same email and password (Req 1.5).
   * Rejects with `ApiError` when registration fails (409, 422, ...).
   * When registration succeeds but the sign-in that follows fails for any reason, the
   * state becomes `signedOut` with the "account created" message and `prefillEmail`,
   * and the promise resolves (Req 1.8).
   */
  async registerAndSignIn(body: RegisterRequest): Promise<void> {
    const created = await this.client.register(body);
    const identity: Partial<CurrentUser> = { email: body.email };
    const fullName = typeof created.full_name === "string" && created.full_name !== "" ? created.full_name : body.full_name;
    if (fullName !== "") identity.fullName = fullName;

    let signedIn = false;
    try {
      const result = await this.authenticate(body.email, body.password, identity);
      signedIn = result.ok;
    } catch {
      signedIn = false;
    }
    if (!signedIn) {
      this.setState({ status: "signedOut", message: ACCOUNT_CREATED_MESSAGE, prefillEmail: body.email });
    }
  }

  /**
   * Signs out (Req 2.7). The access token, refresh token and Current_User are cleared
   * whether or not the logout call succeeds, except for a 503: then the tokens stay in
   * place, the user stays signed in and the promise rejects with the `ApiError`, so the
   * caller can show the message with a retry control that calls `logout()` again (Req 2.8).
   */
  async logout(): Promise<void> {
    const userId = this.currentUserId();
    const savedTokens = this.client.getTokens();
    try {
      await this.client.logout();
    } catch (error) {
      if (error instanceof ApiError && error.status === 503) {
        // The SDK clears the tokens even when the call fails; put them back.
        if (savedTokens !== null && this.client.getTokens() === null) this.client.setTokens(savedTokens);
        throw error;
      }
    }
    this.endSession(userId, { status: "signedOut" });
  }

  // -------------------------------------------------------------------------
  // Internals
  // -------------------------------------------------------------------------

  private async doRestore(): Promise<void> {
    if (this.state.status === "signedIn") return;

    const stored = this.readRefreshToken();
    if (stored === null) {
      if (this.state.status === "restoring") this.setState({ status: "signedOut" });
      return;
    }
    if (this.client.getTokens()?.refreshToken !== stored) {
      this.client.setTokens({ accessToken: "", refreshToken: stored });
    }
    if (this.state.status !== "restoring") this.setState({ status: "restoring" });

    let pair: TokenResponse;
    try {
      pair = await this.client.refresh();
    } catch (error) {
      this.handleRestoreFailure(error);
      return;
    }

    const result = this.acceptPair(pair, {});
    if (!result.ok) this.setState({ status: "signedOut", message: result.message });
  }

  private handleRestoreFailure(error: unknown): void {
    if (error instanceof ApiError && error.status === 401) {
      // The client already ran `onAuthLost`. Make sure the outcome holds either way (Req 2.11).
      if (this.state.status !== "signedOut") this.handleAuthLost();
      return;
    }
    // Keep the refresh token so that the user can retry (Req 2.8).
    const message = error instanceof ApiError && error.status === 503 ? AUTH_UNAVAILABLE_MESSAGE : RESTORE_FAILED_MESSAGE;
    this.setState({ status: "signedOut", message, canRetryRestore: true });
  }

  /** Calls login and accepts the pair. Rejects with `ApiError` when the call fails. */
  private async authenticate(email: string, password: string, identity: Partial<CurrentUser>): Promise<AuthenticateResult> {
    const pair = await this.client.login({ email, password });
    return this.acceptPair(pair, identity);
  }

  /**
   * Validates the access token payload and, when valid, publishes `signedIn`.
   * Otherwise discards the pair, removes the refresh token and returns the message (Req 2.10, 3.10).
   */
  private acceptPair(pair: TokenResponse, identity: Partial<CurrentUser>): AuthenticateResult {
    const payload = decodeTokenPayload(pair.access_token);
    const accepted = acceptSessionPayload(payload);
    if (accepted === null) {
      this.client.clearTokens();
      this.accessToken = null;
      this.storage.remove(REFRESH_TOKEN_KEY);
      const roleProblem = payload !== null && payload.sub !== "" && !isUserRole(payload.role);
      return { ok: false, message: roleProblem ? ROLE_UNSUPPORTED_MESSAGE : SIGN_IN_INCOMPLETE_MESSAGE };
    }
    const user: CurrentUser = { id: accepted.id, role: accepted.role };
    if (identity.email !== undefined) user.email = identity.email;
    if (identity.fullName !== undefined) user.fullName = identity.fullName;
    this.setState({ status: "signedIn", user });
    return { ok: true };
  }

  /** SDK callback: mirrors the refresh token to sessionStorage and keeps the access token in memory (Req 2.4). */
  private handleTokensChanged(tokens: AuthTokens | null): void {
    if (tokens === null) {
      this.accessToken = null;
      this.storage.remove(REFRESH_TOKEN_KEY);
      return;
    }
    this.accessToken = tokens.accessToken === "" ? null : tokens.accessToken;
    this.storage.setString(REFRESH_TOKEN_KEY, tokens.refreshToken);
  }

  /** SDK callback: the refresh was rejected with 401 (Req 2.6, 18.8). */
  private handleAuthLost(): void {
    this.endSession(this.currentUserId(), { status: "signedOut", message: SESSION_EXPIRED_MESSAGE });
  }

  /** Clears tokens and per-user in-memory data, then publishes the signed-out state. */
  private endSession(userId: string | null, next: SessionState): void {
    if (this.client.getTokens() !== null) this.client.clearTokens();
    this.accessToken = null;
    this.storage.remove(REFRESH_TOKEN_KEY);
    this.clearUserData(userId);
    this.setState(next);
  }

  private clearUserData(userId: string | null): void {
    try {
      this.clearCaches?.(userId);
    } catch {
      // A failing cache callback must not keep the user signed in.
    }
    if (userId !== null) {
      if (this.topicStorage !== undefined) clearTopicRegistry(userId, this.topicStorage);
      else clearTopicRegistry(userId);
    }
  }

  private currentUserId(): string | null {
    return this.state.status === "signedIn" ? this.state.user.id : null;
  }

  private readRefreshToken(): string | null {
    const value = this.storage.getString(REFRESH_TOKEN_KEY);
    return value === null || value === "" ? null : value;
  }

  private setState(next: SessionState): void {
    this.state = next;
    for (const listener of Array.from(this.listeners)) listener(next);
  }
}
