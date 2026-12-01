import { ApiError, type GapFinderClient } from "./client";
import type { TaskStatus } from "./types";

const FIRST_POLL_DELAY_MS = 1_000;
const MAX_POLL_DELAY_MS = 5_000;
const BACKOFF_FACTOR = 1.5;
/** The Celery soft time limit is 600 s, so polling stops after the same period. */
const GIVE_UP_AFTER_MS = 10 * 60 * 1_000;

/** Thrown by `pollTask` when the task is not ready after 10 minutes. */
export class TaskTimeoutError extends Error {
  readonly taskId: string;

  constructor(taskId: string) {
    super(`Task ${taskId} did not finish within ${GIVE_UP_AFTER_MS / 1_000} seconds`);
    this.name = "TaskTimeoutError";
    this.taskId = taskId;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export interface PollTaskOptions {
  /** Called with every status received, including the final one. */
  onUpdate?: (status: TaskStatus) => void;
  /** Stops polling. `pollTask` then rejects with the platform `AbortError`. */
  signal?: AbortSignal;
}

function abortError(): Error {
  return new DOMException("Polling was aborted", "AbortError");
}

function sleep(ms: number, signal: AbortSignal | undefined): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortError());
      return;
    }
    const onAbort = (): void => {
      clearTimeout(timer);
      reject(abortError());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/** Errors worth another attempt: no response, rate limited, or service unavailable. */
function isRetryable(error: unknown): error is ApiError {
  return error instanceof ApiError && (error.status === 0 || error.status === 429 || error.status === 503);
}

/**
 * Polls `GET /api/tasks/{id}` until the task is `ready`.
 *
 * The first poll runs after 1 s and the interval grows by 1.5x up to 5 s. Network
 * errors, 429 and 503 are retried (a `Retry-After` value replaces the next delay).
 * Any other error is thrown. Rejects with `TaskTimeoutError` after 10 minutes.
 */
export async function pollTask(
  client: GapFinderClient,
  taskId: string,
  options: PollTaskOptions = {},
): Promise<TaskStatus> {
  const { onUpdate, signal } = options;
  const startedAt = Date.now();
  let delay = FIRST_POLL_DELAY_MS;

  for (;;) {
    await sleep(delay, signal);
    if (Date.now() - startedAt >= GIVE_UP_AFTER_MS) throw new TaskTimeoutError(taskId);

    let retryAfterMs: number | undefined;
    try {
      const status = await client.getTask(taskId, signal ? { signal } : {});
      onUpdate?.(status);
      if (status.ready) return status;
    } catch (error) {
      if (signal?.aborted) throw error;
      if (!isRetryable(error)) throw error;
      if (error.retryAfterSeconds !== undefined) retryAfterMs = error.retryAfterSeconds * 1_000;
    }

    delay = retryAfterMs ?? Math.min(delay * BACKOFF_FACTOR, MAX_POLL_DELAY_MS);
  }
}
