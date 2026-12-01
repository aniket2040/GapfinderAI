/**
 * RequestRunner: the non-React core behind `useRequest`.
 *
 * Per request key it provides:
 * - single-flight: a run while one is in flight returns the in-flight promise and sends
 *   nothing (Req 5.4);
 * - a pending state set synchronously when the run starts (Req 5.1, 5.5);
 * - for Slow_Calls, the "up to a minute" message and a race against `SLOW_CALL_TIMEOUT_MS`
 *   (Req 5.2, 5.3, 5.6);
 * - errors turned into a `PresentedError`, with the last data kept (Req 4.8, 14.14);
 * - a live countdown for 429 (Req 4.3, 4.4) and for a 503 `Retry-After` (Req 4.5);
 * - retry with the input captured by the last run (Req 4.5, 4.6, 5.6);
 * - the previous error removed on a new run or when the screen is left (Req 4.10).
 *
 * No automatic retries and no refetch on focus happen here.
 */
import { SLOW_CALL_TIMEOUT_MS } from "../api/slowCalls";
import { withTimeout } from "../api/withTimeout";
import { rateLimitMessage } from "../errors/errorMessages";
import { presentError, type PresentedError } from "../errors/presentError";
import { cacheGet, cacheSet, onCacheCleared } from "./cache";

export type RequestStatus = "idle" | "pending" | "success" | "error";

export interface RequestState<T> {
  status: RequestStatus;
  /** Last successful value. Kept while pending and, unless `keepDataOnError` is false, on error. */
  data: T | null;
  /** At most one error per request key (Req 4.10). */
  error: PresentedError | null;
  /** Live countdown in whole seconds for a 429 or a 503 with `Retry-After`, else `null`. */
  retryAfterSeconds: number | null;
  /** Shown next to the Pending_Indicator while a Slow_Call runs (Req 5.2), else `null`. */
  slowCallMessage: string | null;
}

export interface RunOptions {
  /** The call is a Slow_Call: show the message and time out after `SLOW_CALL_TIMEOUT_MS`. */
  slowCall?: boolean;
  /** Default true: keep the last data when the request fails. */
  keepDataOnError?: boolean;
  /** Form field names that can show a 422 message (Req 4.2). */
  knownFields?: string[];
  /** Store each successful result in the per-user cache and use it as the initial data. */
  cache?: boolean;
}

/** Req 5.2. */
export const SLOW_CALL_MESSAGE = "This can take up to a minute.";

export const IDLE_STATE: RequestState<never> = Object.freeze({
  status: "idle",
  data: null,
  error: null,
  retryAfterSeconds: null,
  slowCallMessage: null,
});

/** Flags the UI needs to disable the submit and retry controls. */
export interface RequestFlags {
  pending: boolean;
  /** True while a request is in flight or a 429 countdown runs (Req 4.4, 5.4). */
  submitDisabled: boolean;
  /** True while a request is in flight or a 429 or 503 countdown runs (Req 4.4, 4.5). */
  retryDisabled: boolean;
}

export function deriveFlags(state: RequestState<unknown>): RequestFlags {
  const pending = state.status === "pending";
  const counting = state.retryAfterSeconds !== null && state.retryAfterSeconds > 0;
  const rateLimited = counting && state.error?.kind === "rateLimit";
  return { pending, submitDisabled: pending || rateLimited, retryDisabled: pending || counting };
}

export interface RequestRunnerDeps {
  now?: () => number;
}

interface Countdown {
  deadline: number;
  kind: "rateLimit" | "serviceUnavailable";
}

interface LastRun {
  fn: (signal: AbortSignal) => Promise<unknown>;
  opts: RunOptions;
}

interface Entry {
  state: RequestState<unknown>;
  inFlight: Promise<unknown> | null;
  controller: AbortController | null;
  /** Bumped when a run is abandoned, so its late result is ignored. */
  runId: number;
  last: LastRun | null;
  countdown: Countdown | null;
  timer: ReturnType<typeof setTimeout> | null;
}

export class RequestRunner {
  private readonly entries = new Map<string, Entry>();
  private readonly listeners = new Map<string, Set<() => void>>();
  private readonly now: () => number;

  constructor(deps: RequestRunnerDeps = {}) {
    this.now = deps.now ?? (() => Date.now());
  }

  /**
   * Current state for `key`. The returned object is stable until the state changes, so it
   * can be a `useSyncExternalStore` snapshot. With `cache`, a key that has no state yet
   * starts from the cached value of the current user.
   */
  getState<T>(key: string, options: { cache?: boolean } = {}): RequestState<T> {
    const existing = this.entries.get(key);
    if (existing !== undefined) return existing.state as RequestState<T>;
    if (options.cache === true) {
      const cached = cacheGet<T>(key);
      if (cached !== undefined) {
        const entry = this.createEntry(key);
        entry.state = { ...IDLE_STATE, status: "success", data: cached };
        return entry.state as RequestState<T>;
      }
    }
    return IDLE_STATE as RequestState<T>;
  }

  subscribe(key: string, listener: () => void): () => void {
    let set = this.listeners.get(key);
    if (set === undefined) {
      set = new Set();
      this.listeners.set(key, set);
    }
    set.add(listener);
    return () => {
      const current = this.listeners.get(key);
      if (current === undefined) return;
      current.delete(listener);
      if (current.size === 0) this.listeners.delete(key);
    };
  }

  /**
   * Starts the request unless one is already in flight for `key` (the in-flight promise is
   * returned instead) or a 429 countdown is running (nothing is sent). Resolves with the
   * data, or `undefined` when the request failed, was ignored or was abandoned.
   */
  run<T>(key: string, fn: (signal: AbortSignal) => Promise<T>, opts: RunOptions = {}): Promise<T | undefined> {
    const entry = this.entries.get(key) ?? this.createEntry(key);
    if (entry.inFlight !== null) return entry.inFlight as Promise<T | undefined>;
    if (entry.countdown?.kind === "rateLimit") return Promise.resolve(undefined);
    return this.start(key, entry, fn, opts);
  }

  /**
   * Resends the last request of `key` with the input captured by that run. Does nothing
   * when no run happened, a request is in flight (its promise is returned), or a 429 or
   * 503 countdown is running.
   */
  retry<T = unknown>(key: string): Promise<T | undefined> {
    const entry = this.entries.get(key);
    if (entry === undefined || entry.last === null) return Promise.resolve(undefined);
    if (entry.inFlight !== null) return entry.inFlight as Promise<T | undefined>;
    if (entry.countdown !== null) return Promise.resolve(undefined);
    return this.start(key, entry, entry.last.fn as (signal: AbortSignal) => Promise<T>, entry.last.opts);
  }

  /** Removes the error and any countdown of `key` (Req 4.10). */
  clearError(key: string): void {
    const entry = this.entries.get(key);
    if (entry === undefined) return;
    this.stopCountdown(entry);
    if (entry.state.error === null && entry.state.retryAfterSeconds === null) return;
    const { status } = entry.state;
    this.setState(key, entry, {
      ...entry.state,
      status: status === "error" ? (entry.state.data !== null ? "success" : "idle") : status,
      error: null,
      retryAfterSeconds: null,
    });
  }

  /**
   * The screen using `key` is left (Req 4.10): aborts a request in flight, stops the
   * countdown and drops the request state, including its error. Cached data stays in the
   * cache.
   */
  leave(key: string): void {
    const entry = this.entries.get(key);
    if (entry === undefined) return;
    this.abandon(entry);
    this.entries.delete(key);
    this.notify(key);
  }

  /** Drops the state of every key. Used when the user signs out or the session is lost. */
  resetAll(): void {
    const keys = Array.from(this.entries.keys());
    for (const key of keys) this.leave(key);
  }

  private createEntry(key: string): Entry {
    const entry: Entry = {
      state: IDLE_STATE,
      inFlight: null,
      controller: null,
      runId: 0,
      last: null,
      countdown: null,
      timer: null,
    };
    this.entries.set(key, entry);
    return entry;
  }

  private start<T>(
    key: string,
    entry: Entry,
    fn: (signal: AbortSignal) => Promise<T>,
    opts: RunOptions,
  ): Promise<T | undefined> {
    this.stopCountdown(entry);
    const controller = new AbortController();
    const runId = ++entry.runId;
    entry.controller = controller;
    entry.last = { fn, opts };

    // Pending is visible on the same tick (Req 5.1). The previous error is removed (Req 4.10).
    this.setState(key, entry, {
      status: "pending",
      data: entry.state.data,
      error: null,
      retryAfterSeconds: null,
      slowCallMessage: opts.slowCall === true ? SLOW_CALL_MESSAGE : null,
    });

    let call: Promise<T>;
    if (opts.slowCall === true) {
      call = withTimeout((options) => fn(options.signal ?? controller.signal), {
        signal: controller.signal,
        timeoutMs: SLOW_CALL_TIMEOUT_MS,
      });
    } else {
      call = new Promise<T>((resolve) => resolve(fn(controller.signal)));
    }

    const promise: Promise<T | undefined> = call.then(
      (data) => {
        if (entry.runId !== runId) return undefined;
        this.finish(entry);
        if (opts.cache === true) cacheSet(key, data);
        this.setState(key, entry, {
          status: "success",
          data,
          error: null,
          retryAfterSeconds: null,
          slowCallMessage: null,
        });
        return data;
      },
      (err: unknown) => {
        if (entry.runId !== runId) return undefined;
        this.finish(entry);
        this.fail(key, entry, err, opts);
        return undefined;
      },
    );
    entry.inFlight = promise;
    return promise;
  }

  private fail(key: string, entry: Entry, err: unknown, opts: RunOptions): void {
    const error = presentError(err, { knownFields: opts.knownFields ?? [] });
    const data = opts.keepDataOnError === false ? null : entry.state.data;
    const seconds = error.retryAfterSeconds;
    const counts =
      (error.kind === "rateLimit" || error.kind === "serviceUnavailable") && seconds !== null;

    if (error.kind === "rateLimit" && seconds !== null && seconds <= 0) {
      // Nothing to wait for: the message and the disabled control are removed at once.
      this.setState(key, entry, {
        status: data !== null ? "success" : "idle",
        data,
        error: null,
        retryAfterSeconds: null,
        slowCallMessage: null,
      });
      return;
    }

    this.setState(key, entry, {
      status: "error",
      data,
      error,
      retryAfterSeconds: counts ? seconds : null,
      slowCallMessage: null,
    });
    if (counts && seconds !== null && seconds > 0) {
      entry.countdown = {
        deadline: this.now() + seconds * 1000,
        kind: error.kind === "rateLimit" ? "rateLimit" : "serviceUnavailable",
      };
      this.scheduleTick(key, entry);
    }
  }

  private scheduleTick(key: string, entry: Entry): void {
    entry.timer = setTimeout(() => {
      entry.timer = null;
      this.tick(key, entry);
    }, 1000);
  }

  private tick(key: string, entry: Entry): void {
    const countdown = entry.countdown;
    if (countdown === null || this.entries.get(key) !== entry) return;
    const remaining = Math.max(0, Math.ceil((countdown.deadline - this.now()) / 1000));
    const current = entry.state.error;

    if (remaining <= 0) {
      entry.countdown = null;
      if (countdown.kind === "rateLimit") {
        // Re-enable the control and remove the message (Req 4.4).
        this.setState(key, entry, {
          ...entry.state,
          status: entry.state.data !== null ? "success" : "idle",
          error: null,
          retryAfterSeconds: null,
        });
      } else {
        // The retry control is enabled again, the message stays (Req 4.5).
        this.setState(key, entry, {
          ...entry.state,
          error: current === null ? null : { ...current, retryAfterSeconds: null },
          retryAfterSeconds: null,
        });
      }
      return;
    }

    this.setState(key, entry, {
      ...entry.state,
      error:
        current === null
          ? null
          : {
              ...current,
              retryAfterSeconds: remaining,
              message: countdown.kind === "rateLimit" ? rateLimitMessage(remaining) : current.message,
            },
      retryAfterSeconds: remaining,
    });
    this.scheduleTick(key, entry);
  }

  private stopCountdown(entry: Entry): void {
    if (entry.timer !== null) clearTimeout(entry.timer);
    entry.timer = null;
    entry.countdown = null;
  }

  private finish(entry: Entry): void {
    entry.inFlight = null;
    entry.controller = null;
  }

  private abandon(entry: Entry): void {
    entry.runId += 1;
    entry.controller?.abort();
    this.finish(entry);
    this.stopCountdown(entry);
  }

  private setState(key: string, entry: Entry, state: RequestState<unknown>): void {
    entry.state = state;
    this.notify(key);
  }

  private notify(key: string): void {
    const set = this.listeners.get(key);
    if (set === undefined) return;
    for (const listener of Array.from(set)) listener();
  }
}

/** The runner shared by every `useRequest` call. */
export const defaultRequestRunner = new RequestRunner();

// Sign-out and auth loss clear the cache; request state must not outlive it (Req 18.7, 18.8).
onCacheCleared(() => defaultRequestRunner.resetAll());
