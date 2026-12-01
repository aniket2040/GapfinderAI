/**
 * Error_Presenter: turns a thrown `ApiError` (or a Slow_Call timeout error) into a
 * `PresentedError`.
 *
 * Priority order (design, "Error Handling"). Screen-specific codes and the 404 resource
 * screen are handled by the caller before this function:
 *   timeout, 422 field errors, 429, 503, status 0, 403, code table / server message, generic.
 */
import {
  type ApiErrorLike,
  countFieldMessages,
  deriveRetryCountdown,
  distributeFieldErrors,
  mapCodeToMessage,
  MAX_RETRY_SECONDS,
} from "../logic/errors/errorMapping";
import {
  genericFailureMessage,
  MSG_FIELD_ERRORS,
  MSG_FORBIDDEN,
  MSG_NETWORK,
  MSG_SERVICE_UNAVAILABLE,
  MSG_TIMEOUT,
  MSG_UNKNOWN_FAILURE,
  rateLimitMessage,
} from "./errorMessages";

export interface PresentedError {
  message: string;
  /** Keyed by the last path segment of the error location (Req 4.2). */
  fieldErrors: Record<string, string>;
  /** 422 messages that match no known field (Req 4.2). */
  unmatchedMessages: string[];
  /** Countdown for 429, and the wait for a 503 that carries `Retry-After` (Req 4.3, 4.5). */
  retryAfterSeconds: number | null;
  /**
   * `network` also covers a Slow_Call timeout (Req 5.6): both offer a retry control and
   * keep the form input. `notFound` is any 404 status; screens decide whether to show
   * the "not found" screen (Req 4.7).
   */
  kind: "field" | "rateLimit" | "serviceUnavailable" | "network" | "notFound" | "forbidden" | "generic";
}

export interface PresentContext {
  /** Names of the form fields that can show a 422 message (Req 4.2). */
  knownFields: string[];
  now?: () => number;
}

function present(
  kind: PresentedError["kind"],
  message: string,
  extra: Partial<Pick<PresentedError, "fieldErrors" | "unmatchedMessages" | "retryAfterSeconds">> = {},
): PresentedError {
  return {
    message,
    fieldErrors: extra.fieldErrors ?? {},
    unmatchedMessages: extra.unmatchedMessages ?? [],
    retryAfterSeconds: extra.retryAfterSeconds ?? null,
    kind,
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isApiErrorLike(err: unknown): err is ApiErrorLike {
  return isRecord(err) && typeof err.status === "number" && typeof err.message === "string";
}

/**
 * True for the SDK's per-call timeout (`status` 0, code `REQUEST_TIMEOUT`) and for the
 * dedicated Slow_Call timeout error raised by `api/withTimeout.ts`, recognised by a
 * `*Timeout*` error name or a `*TIMEOUT*` code on an error that has no HTTP response.
 */
export function isTimeoutError(err: unknown): boolean {
  if (!isRecord(err)) return false;
  const name = typeof err.name === "string" ? err.name : "";
  if (name !== "ApiError" && /timeout/i.test(name)) return true;
  const hasHttpResponse = typeof err.status === "number" && err.status !== 0;
  return !hasHttpResponse && typeof err.code === "string" && /timeout/i.test(err.code);
}

/** Wait for a 503 `Retry-After`: rounded up, at most 3600, `null` when absent or not positive. */
function serviceRetryAfter(value: number | undefined): number | null {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return null;
  return Math.min(MAX_RETRY_SECONDS, Math.ceil(value));
}

export function presentError(err: unknown, ctx: PresentContext = { knownFields: [] }): PresentedError {
  if (isTimeoutError(err)) return present("network", MSG_TIMEOUT);
  if (!isApiErrorLike(err)) return present("generic", MSG_UNKNOWN_FAILURE);

  const { status, code, message } = err;

  if (status === 422 && countFieldMessages(err.fieldErrors) > 0) {
    const { fieldErrors, unmatchedMessages } = distributeFieldErrors(err.fieldErrors ?? {}, ctx.knownFields);
    return present("field", MSG_FIELD_ERRORS, { fieldErrors, unmatchedMessages });
  }

  if (status === 429) {
    const seconds = deriveRetryCountdown(err.retryAfterSeconds, message);
    return present("rateLimit", rateLimitMessage(seconds), { retryAfterSeconds: seconds });
  }

  if (status === 503) {
    return present("serviceUnavailable", MSG_SERVICE_UNAVAILABLE, {
      retryAfterSeconds: serviceRetryAfter(err.retryAfterSeconds),
    });
  }

  if (status === 0) return present("network", MSG_NETWORK);

  if (status === 403) return present("forbidden", MSG_FORBIDDEN);

  // Code table, then the server message for unknown codes, then the generic fallback (Req 4.1, 4.9).
  const text = mapCodeToMessage(status, code, message);
  return present(status === 404 ? "notFound" : "generic", text === "" ? genericFailureMessage(status) : text);
}
