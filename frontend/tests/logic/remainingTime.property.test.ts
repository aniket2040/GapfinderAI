import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { hasExpired, remainingMinutes } from "../../src/logic/quiz/remainingTime";

// Feature: gapfinder-frontend, Property 18: Remaining-time computation is non-negative and matches the ceiling-minutes rule
// **Validates: Requirements 9.12**

const NUM_RUNS = 300;
const MS_PER_MINUTE = 60_000;

/** Independent oracle using integer arithmetic only (no Math.ceil). */
function expectedMinutes(deltaMs: number): number {
  if (deltaMs <= 0) return 0;
  return Math.floor((deltaMs + MS_PER_MINUTE - 1) / MS_PER_MINUTE);
}

// Epoch ms range that keeps Date values valid (|t| <= 8.64e15) with plenty of headroom.
const nowArb = fc.integer({ min: 0, max: 4_000_000_000_000 });

/** Offsets in ms, biased toward minute boundaries and the zero crossing. */
const deltaArb = fc.oneof(
  { weight: 3, arbitrary: fc.integer({ min: -10 * 3_600_000, max: 10 * 3_600_000 }) },
  {
    weight: 2,
    arbitrary: fc
      .tuple(fc.integer({ min: -200, max: 200 }), fc.constantFrom(-1, 0, 1))
      .map(([minutes, off]) => minutes * MS_PER_MINUTE + off),
  },
  { weight: 1, arbitrary: fc.integer({ min: -1_000, max: 1_000 }) },
);

describe("Property 18: Remaining-time computation is non-negative and matches the ceiling-minutes rule", () => {
  it("equals the ceiling of remaining minutes, and 0 when expiry is at or before now", () => {
    fc.assert(
      fc.property(nowArb, deltaArb, (now, delta) => {
        const expiresAt = now + delta;
        const result = remainingMinutes(expiresAt, now);
        expect(result).toBe(expectedMinutes(delta));
        expect(result).toBeGreaterThanOrEqual(0);
        expect(Number.isInteger(result)).toBe(true);
        if (delta <= 0) expect(result).toBe(0);
        if (delta > 0) expect(result).toBeGreaterThanOrEqual(1);
        expect(hasExpired(expiresAt, now)).toBe(delta <= 0);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("gives the same result for number, Date and ISO string inputs", () => {
    fc.assert(
      fc.property(nowArb, deltaArb, (now, delta) => {
        const expiresAt = now + delta;
        const expected = expectedMinutes(delta);
        expect(remainingMinutes(new Date(expiresAt), new Date(now))).toBe(expected);
        expect(remainingMinutes(new Date(expiresAt).toISOString(), now)).toBe(expected);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("never returns a negative value, including for unparseable input", () => {
    fc.assert(
      fc.property(fc.string({ maxLength: 10 }), nowArb, (text, now) => {
        const result = remainingMinutes(text, now);
        expect(result).toBeGreaterThanOrEqual(0);
        expect(Number.isNaN(result)).toBe(false);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("handles exact boundaries", () => {
    const now = 1_700_000_000_000;
    expect(remainingMinutes(now, now)).toBe(0);
    expect(remainingMinutes(now - 1, now)).toBe(0);
    expect(remainingMinutes(now + 1, now)).toBe(1);
    expect(remainingMinutes(now + MS_PER_MINUTE, now)).toBe(1);
    expect(remainingMinutes(now + MS_PER_MINUTE + 1, now)).toBe(2);
    expect(remainingMinutes(now + 30 * MS_PER_MINUTE, now)).toBe(30);
  });
});
