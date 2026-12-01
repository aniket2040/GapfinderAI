import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  DEFAULT_RETRY_SECONDS,
  MAX_RETRY_SECONDS,
  deriveRetryCountdown,
} from "../../src/logic/errors/errorMapping";

// Feature: gapfinder-frontend, Property 6: 429 countdown value is derived with the stated priority and bounds
// **Validates: Requirements 4.3**

const NUM_RUNS = 300;

const clamp = (n: number): number => Math.min(3600, Math.max(1, n));

/** retryAfterSeconds values: absent, null, whole, fractional, zero, negative and very large. */
const retryAfterArb = fc.oneof(
  { weight: 1, arbitrary: fc.constant(undefined) },
  { weight: 1, arbitrary: fc.constant(null) },
  { weight: 3, arbitrary: fc.integer({ min: -100, max: 10_000 }) },
  { weight: 3, arbitrary: fc.double({ min: -100, max: 10_000, noNaN: true }) },
  { weight: 1, arbitrary: fc.double({ min: 1e6, max: 1e15, noNaN: true }) },
);

/** Messages that mix free text with digit runs, plus digit-free and empty/absent messages. */
const messageArb = fc.oneof(
  { weight: 1, arbitrary: fc.constant(undefined) },
  { weight: 1, arbitrary: fc.constant(null) },
  { weight: 1, arbitrary: fc.constant("") },
  { weight: 2, arbitrary: fc.stringMatching(/^[A-Za-z .,:!-]{0,30}$/) },
  {
    weight: 4,
    arbitrary: fc
      .tuple(
        fc.stringMatching(/^[A-Za-z .,:!-]{0,20}$/),
        fc.integer({ min: 0, max: 100_000 }),
        fc.string({ maxLength: 20 }),
      )
      .map(([before, n, after]) => `${before}${n}${after}`),
  },
  { weight: 2, arbitrary: fc.string({ maxLength: 40 }) },
);

/** Independent oracle for the first run of ASCII digits in a message. */
function firstWholeNumber(message: string | null | undefined): number | undefined {
  if (typeof message !== "string") return undefined;
  const match = message.match(/[0-9]+/);
  return match ? Number(match[0]) : undefined;
}

describe("Property 6: 429 countdown value is derived with the stated priority and bounds", () => {
  it("uses retryAfterSeconds (rounded up) first, then the first whole number in the message, then 60, clamped to [1, 3600]", () => {
    fc.assert(
      fc.property(retryAfterArb, messageArb, (retryAfter, message) => {
        let expected: number;
        if (typeof retryAfter === "number") {
          expected = clamp(Math.ceil(retryAfter));
        } else {
          const parsed = firstWholeNumber(message);
          expected = clamp(parsed ?? 60);
        }

        const n = deriveRetryCountdown(retryAfter, message);

        expect(n).toBe(expected);
        expect(Number.isInteger(n)).toBe(true);
        expect(n).toBeGreaterThanOrEqual(1);
        expect(n).toBeLessThanOrEqual(3600);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("prefers retryAfterSeconds over a number in the message", () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 1, max: 3600 }),
        fc.integer({ min: 1, max: 3600 }),
        (retryAfter, inMessage) => {
          const n = deriveRetryCountdown(retryAfter, `Rate limit exceeded. Try again in ${inMessage} seconds.`);
          expect(n).toBe(retryAfter);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("falls back to the message number when retryAfterSeconds is absent", () => {
    fc.assert(
      fc.property(fc.integer({ min: 1, max: 3600 }), fc.constantFrom(undefined, null), (inMessage, absent) => {
        const n = deriveRetryCountdown(absent, `Rate limit exceeded. Try again in ${inMessage} seconds.`);
        expect(n).toBe(inMessage);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("rounds fractional retryAfterSeconds up (examples)", () => {
    expect(deriveRetryCountdown(1.2, "")).toBe(2);
    expect(deriveRetryCountdown(0.1, "")).toBe(1);
    expect(deriveRetryCountdown(30, "")).toBe(30);
  });

  it("uses the default and the bounds (examples)", () => {
    expect(DEFAULT_RETRY_SECONDS).toBe(60);
    expect(MAX_RETRY_SECONDS).toBe(3600);
    expect(deriveRetryCountdown(undefined, "Too many requests")).toBe(60);
    expect(deriveRetryCountdown(undefined, undefined)).toBe(60);
    expect(deriveRetryCountdown(0, "")).toBe(1);
    expect(deriveRetryCountdown(-5, "")).toBe(1);
    expect(deriveRetryCountdown(99999, "")).toBe(3600);
    expect(deriveRetryCountdown(undefined, "Try again in 0 seconds")).toBe(1);
    expect(deriveRetryCountdown(undefined, "Try again in 7200 seconds")).toBe(3600);
    expect(deriveRetryCountdown(undefined, "retry in 12 or 30 seconds")).toBe(12);
  });
});
