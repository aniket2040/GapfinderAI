import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { isValidPassword, validatePassword } from "../../src/logic/validators/password";

// Feature: gapfinder-frontend, Property 2: Password validator matches the stated length rule
// **Validates: Requirements 1.3**

const NUM_RUNS = 300;

/** Independent oracle: code point count and UTF-8 byte length computed without the validator's code. */
function codePointCount(value: string): number {
  return Array.from(value).length;
}

function utf8ByteLength(value: string): number {
  return Buffer.byteLength(value, "utf-8");
}

function oracle(value: string): boolean {
  return codePointCount(value) >= 8 && utf8ByteLength(value) <= 72;
}

// One code point of each UTF-8 width (1, 2, 3 and 4 bytes), including whitespace.
const oneByteChar = fc.oneof(
  fc.integer({ min: 0x20, max: 0x7e }).map((cp) => String.fromCodePoint(cp)),
  fc.constantFrom(" ", "\t", "\n"),
);
const twoByteChar = fc.integer({ min: 0x80, max: 0x7ff }).map((cp) => String.fromCodePoint(cp));
const threeByteChar = fc
  .oneof(fc.integer({ min: 0x800, max: 0xd7ff }), fc.integer({ min: 0xe000, max: 0xffff }))
  .map((cp) => String.fromCodePoint(cp));
const fourByteChar = fc.integer({ min: 0x10000, max: 0x10ffff }).map((cp) => String.fromCodePoint(cp));

const anyChar = fc.oneof(
  { arbitrary: oneByteChar, weight: 4 },
  { arbitrary: twoByteChar, weight: 2 },
  { arbitrary: threeByteChar, weight: 2 },
  { arbitrary: fourByteChar, weight: 2 },
);

/** Mixed-width strings from 0 to 80 code points, so both limits are crossed frequently. */
const mixedPassword = fc.array(anyChar, { maxLength: 80 }).map((chars) => chars.join(""));

/** Strings built from a single width, to sit on or near the byte limit (72 / width) and the 8 code point floor. */
const singleWidthPassword = fc
  .tuple(fc.constantFrom(oneByteChar, twoByteChar, threeByteChar, fourByteChar), fc.integer({ min: 0, max: 40 }))
  .chain(([charArb, count]) =>
    fc.array(charArb, { minLength: count, maxLength: count }).map((chars) => chars.join("")),
  );

/** Boundary strings: 6..10 code points and 17..19 four-byte code points (68..76 bytes). */
const boundaryPassword = fc.oneof(
  fc.array(anyChar, { minLength: 6, maxLength: 10 }).map((chars) => chars.join("")),
  fc.array(fourByteChar, { minLength: 17, maxLength: 19 }).map((chars) => chars.join("")),
  fc.integer({ min: 70, max: 74 }).map((n) => "a".repeat(n)),
);

const arbitraryPassword = fc.oneof(mixedPassword, singleWidthPassword, boundaryPassword);

describe("Property 2: Password validator matches the stated length rule", () => {
  it("accepts iff at least 8 code points and at most 72 UTF-8 bytes", () => {
    fc.assert(
      fc.property(arbitraryPassword, (value) => {
        expect(isValidPassword(value)).toBe(oracle(value));
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("validatePassword result agrees with isValidPassword and carries a message on rejection", () => {
    fc.assert(
      fc.property(arbitraryPassword, (value) => {
        const result = validatePassword(value);
        expect(result.ok).toBe(oracle(value));
        if (!result.ok) {
          expect(result.message).toContain("8");
          expect(result.message).toContain("72");
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("generators exercise both accepted and rejected inputs", () => {
    const samples = fc.sample(arbitraryPassword, 500);
    const accepted = samples.filter(oracle).length;
    expect(accepted).toBeGreaterThan(50);
    expect(samples.length - accepted).toBeGreaterThan(50);
  });

  it("matches the boundary examples", () => {
    expect(isValidPassword("a".repeat(7))).toBe(false);
    expect(isValidPassword("a".repeat(8))).toBe(true);
    expect(isValidPassword("a".repeat(72))).toBe(true);
    expect(isValidPassword("a".repeat(73))).toBe(false);
    // 8 code points counted as code points, not UTF-16 units: 4 astral = 8 units but 4 code points
    expect(isValidPassword("😀".repeat(4))).toBe(false);
    expect(isValidPassword("😀".repeat(8))).toBe(true);
    // 18 four-byte code points = 72 bytes accepted, 19 = 76 bytes rejected
    expect(isValidPassword("😀".repeat(18))).toBe(true);
    expect(isValidPassword("😀".repeat(19))).toBe(false);
    // 36 two-byte code points = 72 bytes accepted, 37 = 74 bytes rejected
    expect(isValidPassword("é".repeat(36))).toBe(true);
    expect(isValidPassword("é".repeat(37))).toBe(false);
    // whitespace is counted, not trimmed
    expect(isValidPassword(" ".repeat(8))).toBe(true);
  });
});
