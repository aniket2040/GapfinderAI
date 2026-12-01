import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { isValidFullName, validateFullName } from "../../src/logic/validators/fullName";

// Feature: gapfinder-frontend, Property 3: Full name validator matches the stated rule
// **Validates: Requirements 1.4**

const NUM_RUNS = 200;
const MAX_LENGTH = 255;

/** Reference rule: after trimming, non-empty and at most 255 characters (code points). */
function expectedAccepts(value: string): boolean {
  const length = Array.from(value.trim()).length;
  return length >= 1 && length <= MAX_LENGTH;
}

const whitespace = fc.stringOf(fc.constantFrom(" ", "\t", "\n", "\r", "\u00a0", "\u2003", "\u3000"), {
  maxLength: 6,
});

/** Strings concentrated around the 0 / 1 / 255 / 256 boundaries, with whitespace padding. */
const boundaryName = fc
  .tuple(
    whitespace,
    fc.constantFrom(0, 1, 2, 254, 255, 256, 257).chain((len) =>
      fc
        .array(fc.constantFrom("a", "Z", "é", "漢", "😀", " "), { minLength: len, maxLength: len })
        .map((chars) => chars.join("")),
    ),
    whitespace,
  )
  .map(([lead, body, trail]) => `${lead}${body}${trail}`);

const anyName = fc.oneof(
  fc.string({ maxLength: 300 }),
  fc.fullUnicodeString({ maxLength: 300 }),
  fc.stringOf(fc.constantFrom(" ", "\t", "\n", "\u00a0", "\u3000"), { maxLength: 20 }),
  boundaryName,
  fc.integer({ min: 250, max: 260 }).map((n) => "x".repeat(n)),
  fc.integer({ min: 250, max: 260 }).map((n) => `  ${"y".repeat(n)}  `),
  fc.integer({ min: 250, max: 260 }).map((n) => "😀".repeat(n)),
);

describe("Property 3: Full name validator matches the stated rule", () => {
  it("accepts a string iff, after trimming, it is non-empty and at most 255 characters", () => {
    fc.assert(
      fc.property(anyName, (value) => {
        const expected = expectedAccepts(value);
        expect(isValidFullName(value)).toBe(expected);
        expect(validateFullName(value).ok).toBe(expected);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("handles the boundaries explicitly", () => {
    expect(isValidFullName("")).toBe(false);
    expect(isValidFullName("   \t\n")).toBe(false);
    expect(isValidFullName("a")).toBe(true);
    expect(isValidFullName("a".repeat(255))).toBe(true);
    expect(isValidFullName("a".repeat(256))).toBe(false);
    expect(isValidFullName(`  ${"a".repeat(255)}  `)).toBe(true);
  });
});
