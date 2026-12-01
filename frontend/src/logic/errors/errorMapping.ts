/**
 * Pure error mapping: status/code to message, 422 field distribution and the 429
 * countdown derivation (Req 3.7, 4.1, 4.2, 4.3, 4.9). No React, no SDK runtime imports.
 */
import { genericFailureMessage, lookupCodeMessage } from "../../errors/errorMessages";

/** Structural shape of the SDK's `ApiError` (also matches test doubles). */
export interface ApiErrorLike {
  status: number;
  message: string;
  code?: string | undefined;
  retryAfterSeconds?: number | undefined;
  fieldErrors?: Record<string, string[]> | undefined;
}

/** Countdown used when neither `retryAfterSeconds` nor the message carries a number (Req 4.3). */
export const DEFAULT_RETRY_SECONDS = 60;
/** Upper bound of the 429 countdown (Req 4.3). */
export const MAX_RETRY_SECONDS = 3600;
/** Joins several messages that land on the same form field. */
export const FIELD_MESSAGE_SEPARATOR = "\n";

export interface DistributedFieldErrors {
  /** Messages keyed by the matching known field name (several messages joined by `FIELD_MESSAGE_SEPARATOR`). */
  fieldErrors: Record<string, string>;
  /** Messages whose location matches no known field, in input order. */
  unmatchedMessages: string[];
}

/** Last segment of a dotted error location: `body.title` gives `title`. */
export function lastPathSegment(location: string): string {
  const index = location.lastIndexOf(".");
  return index === -1 ? location : location.slice(index + 1);
}

/**
 * Splits 422 validation messages into per-field messages and unmatched messages.
 * Every input message ends up in exactly one place (Req 4.2).
 */
export function distributeFieldErrors(
  errors: Record<string, string[]>,
  knownFields: readonly string[],
): DistributedFieldErrors {
  const known = new Set(knownFields);
  const byField = new Map<string, string[]>();
  const unmatchedMessages: string[] = [];

  for (const [location, messages] of Object.entries(errors)) {
    const field = lastPathSegment(location);
    for (const message of messages) {
      if (known.has(field)) {
        const list = byField.get(field);
        if (list) list.push(message);
        else byField.set(field, [message]);
      } else {
        unmatchedMessages.push(message);
      }
    }
  }

  const fieldErrors = Object.fromEntries(
    [...byField].map(([field, messages]) => [field, messages.join(FIELD_MESSAGE_SEPARATOR)]),
  );
  return { fieldErrors, unmatchedMessages };
}

/** Number of validation messages in a `fieldErrors` record. */
export function countFieldMessages(errors: Record<string, string[]> | undefined): number {
  if (!errors) return 0;
  let total = 0;
  for (const messages of Object.values(errors)) total += messages.length;
  return total;
}

/**
 * Countdown N for a 429 (Req 4.3): `retryAfterSeconds` rounded up when present, else
 * the first whole number in the message, else 60. The result is clamped to [1, 3600].
 */
export function deriveRetryCountdown(
  retryAfterSeconds: number | null | undefined,
  message: string | null | undefined,
): number {
  let seconds: number;
  if (typeof retryAfterSeconds === "number" && Number.isFinite(retryAfterSeconds)) {
    seconds = Math.ceil(retryAfterSeconds);
  } else {
    const match = typeof message === "string" ? /\d+/.exec(message) : null;
    seconds = match ? Number(match[0]) : DEFAULT_RETRY_SECONDS;
  }
  return Math.min(MAX_RETRY_SECONDS, Math.max(1, seconds));
}

/**
 * Code-to-message lookup (Req 4.1, 4.9): the table message when the code is known, the
 * server message when the code is unknown, and the generic status message when there is
 * no code (or no server text to show). Never returns an empty string.
 */
export function mapCodeToMessage(status: number, code: string | undefined, serverMessage: string): string {
  if (typeof code === "string" && code !== "") {
    const mapped = lookupCodeMessage(code);
    if (mapped !== undefined) return mapped;
    if (serverMessage.trim() !== "") return serverMessage;
  }
  return genericFailureMessage(status);
}
