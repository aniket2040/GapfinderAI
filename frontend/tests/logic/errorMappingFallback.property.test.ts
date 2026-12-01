import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { presentError } from "../../src/errors/presentError";
import { ERROR_CODE_MESSAGES, lookupCodeMessage } from "../../src/errors/errorMessages";
import type { ApiErrorLike } from "../../src/logic/errors/errorMapping";

// Feature: gapfinder-frontend, Property 7: Error-mapping fallback never loses information
// **Validates: Requirements 4.1**

const NUM_RUNS = 300;

/**
 * Statuses that reach the code-table / server-message step of `presentError`.
 * Earlier steps take 422 with field errors, 429, 503, 0 and 403 (Req 4.2, 4.3, 4.5, 4.6, 3.7),
 * so those statuses are excluded here. 422 stays in because it falls through
 * when `fieldErrors` is absent or holds no messages.
 */
const TABLE_STATUSES = fc
  .integer({ min: 100, max: 599 })
  .filter((status) => status !== 0 && status !== 403 && status !== 429 && status !== 503);

const TABLE_CODES = Object.keys(ERROR_CODE_MESSAGES);

/** A domain code that is not an own key of the code-to-message table. */
const UNKNOWN_CODE = fc
  .oneof(
    fc.stringMatching(/^[A-Z][A-Z_]{0,23}$/),
    fc.string({ minLength: 1, maxLength: 16 }),
    fc.constantFrom("constructor", "toString", "__proto__", "hasOwnProperty", "UNKNOWN_CODE"),
  )
  .filter((code) => code !== "" && lookupCodeMessage(code) === undefined);

/** Server text with at least one visible character; surrounding whitespace must survive. */
const SERVER_MESSAGE = fc.string({ minLength: 1, maxLength: 60 }).filter((m) => m.trim() !== "");

/** `fieldErrors` that do not trigger the 422 branch: absent or without messages. */
const NO_FIELD_MESSAGES = fc.oneof(
  fc.constant(undefined),
  fc.constant({} as Record<string, string[]>),
  fc.constant({ "body.title": [] } as Record<string, string[]>),
);

describe("Property 7: Error-mapping fallback never loses information", () => {
  it("shows the ApiError's own server message when the code is absent from the table", () => {
    fc.assert(
      fc.property(
        TABLE_STATUSES,
        UNKNOWN_CODE,
        SERVER_MESSAGE,
        NO_FIELD_MESSAGES,
        fc.option(fc.integer({ min: 0, max: 7200 }), { nil: undefined }),
        (status, code, message, fieldErrors, retryAfterSeconds) => {
          const err: ApiErrorLike = { status, code, message, fieldErrors, retryAfterSeconds };
          const presented = presentError(err, { knownFields: [] });
          expect(presented.message).toBe(message);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("shows the table message when the code is in the table", () => {
    fc.assert(
      fc.property(
        TABLE_STATUSES,
        fc.constantFrom(...TABLE_CODES),
        fc.string({ maxLength: 60 }),
        (status, code, message) => {
          const presented = presentError({ status, code, message }, { knownFields: [] });
          expect(presented.message).toBe(ERROR_CODE_MESSAGES[code]);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("always returns a non-empty message for any status, optional code and any server message", () => {
    fc.assert(
      fc.property(
        fc.oneof(fc.integer({ min: 0, max: 599 }), fc.constantFrom(0, 400, 401, 403, 404, 422, 429, 500, 502, 503)),
        fc.option(fc.oneof(UNKNOWN_CODE, fc.constantFrom(...TABLE_CODES), fc.constant("")), { nil: undefined }),
        fc.string({ maxLength: 60 }),
        fc.option(fc.double({ min: -10, max: 10000, noNaN: true }), { nil: undefined }),
        (status, code, message, retryAfterSeconds) => {
          const presented = presentError({ status, code, message, retryAfterSeconds }, { knownFields: [] });
          expect(presented.message.trim()).not.toBe("");
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });
});
