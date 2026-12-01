/**
 * Slow_Call timeout wrapper (Req 5.3, 5.6).
 *
 * `withTimeout` runs an SDK call with a timeout. When the timeout elapses first, the
 * request is aborted and the promise rejects with `SlowCallTimeoutError`, which
 * `errors/presentError.ts` recognises through `isTimeoutError` (status 0, code
 * `REQUEST_TIMEOUT`, error name containing "Timeout"). The SDK's own per-call
 * `timeoutMs` is passed as well and its timeout error is converted to the same dedicated
 * error, so callers see one error type.
 *
 * A caller abort (`signal`) is not a timeout: the platform `AbortError` is passed through.
 */
import { ApiError, REQUEST_TIMEOUT_CODE, type RequestOptions } from "@gapfinder/api-client";

import { SLOW_CALL_TIMEOUT_MS } from "./slowCalls";

export class SlowCallTimeoutError extends Error {
  /** No HTTP response arrived. */
  readonly status = 0;
  readonly code = REQUEST_TIMEOUT_CODE;
  readonly timeoutMs: number;

  constructor(timeoutMs: number) {
    super("The operation took too long and may still finish on the server.");
    this.name = "SlowCallTimeoutError";
    this.timeoutMs = timeoutMs;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export interface WithTimeoutOptions {
  /** Caller cancellation, for example when the screen unmounts. */
  signal?: AbortSignal;
  /** Defaults to `SLOW_CALL_TIMEOUT_MS`. */
  timeoutMs?: number;
}

function abortError(): Error {
  const error = new Error("The operation was aborted.");
  error.name = "AbortError";
  return error;
}

/**
 * Runs `call` with the options to hand to the SDK method (`signal`, `timeoutMs`).
 *
 * @example
 * withTimeout((o) => client.generateQuiz(body, o))
 */
export function withTimeout<T>(
  call: (options: RequestOptions) => Promise<T>,
  options: WithTimeoutOptions = {},
): Promise<T> {
  const timeoutMs = options.timeoutMs ?? SLOW_CALL_TIMEOUT_MS;
  const callerSignal = options.signal;

  return new Promise<T>((resolve, reject) => {
    if (callerSignal?.aborted) {
      reject(abortError());
      return;
    }

    const controller = new AbortController();
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const onCallerAbort = (): void => {
      controller.abort();
      settle(() => reject(abortError()));
    };

    function settle(finish: () => void): void {
      if (settled) return;
      settled = true;
      if (timer !== undefined) clearTimeout(timer);
      callerSignal?.removeEventListener("abort", onCallerAbort);
      finish();
    }

    callerSignal?.addEventListener("abort", onCallerAbort, { once: true });

    timer = setTimeout(() => {
      controller.abort();
      settle(() => reject(new SlowCallTimeoutError(timeoutMs)));
    }, timeoutMs);

    let pending: Promise<T>;
    try {
      pending = call({ signal: controller.signal, timeoutMs });
    } catch (error) {
      settle(() => reject(error));
      return;
    }

    pending.then(
      (value) => settle(() => resolve(value)),
      (error: unknown) => {
        if (error instanceof ApiError && error.isTimeout) {
          settle(() => reject(new SlowCallTimeoutError(timeoutMs)));
        } else {
          settle(() => reject(error));
        }
      },
    );
  });
}
