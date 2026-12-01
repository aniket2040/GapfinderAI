import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { EMAIL_MAX_LENGTH, isValidEmail, validateEmail } from "../../src/logic/validators/email";

// Feature: gapfinder-frontend, Property 1: Email validator matches the stated grammar
// **Validates: Requirements 1.2**

const NUM_RUNS = 300;

/**
 * Independent oracle written from the stated grammar: at most 255 characters,
 * a non-empty local part, exactly one "@", and a domain with at least one "."
 * where every label between dots is non-empty.
 */
function matchesGrammar(value: string): boolean {
  return value.length <= 255 && /^[^@]+@[^@.]+(\.[^@.]+)+$/.test(value);
}

/** Small alphabet so that "@", "." and empty parts show up often. */
const grammarChar = fc.constantFrom("a", "b", "Z", "0", "-", "_", "+", "@", ".", "@", ".", " ");
const grammarString = fc.array(grammarChar, { maxLength: 24 }).map((chars) => chars.join(""));

/** Strings assembled from local@label.label parts, with parts that may be empty. */
const structuredString = fc
  .tuple(
    fc.array(fc.constantFrom("a", "b", "1", "+", "-"), { maxLength: 6 }).map((c) => c.join("")),
    fc.integer({ min: 0, max: 2 }),
    fc.array(
      fc.array(fc.constantFrom("a", "b", "1", "-"), { maxLength: 4 }).map((c) => c.join("")),
      { maxLength: 4 },
    ),
  )
  .map(([local, atCount, labels]) => `${local}${"@".repeat(atCount)}${labels.join(".")}`);

/** Valid-shaped emails padded to lengths around the 255 limit. */
const boundaryLengthString = fc
  .tuple(fc.integer({ min: 250, max: 260 }), fc.boolean())
  .map(([total, breakIt]) => {
    const suffix = "@example.com";
    const local = "a".repeat(Math.max(1, total - suffix.length));
    const email = `${local}${suffix}`;
    return breakIt ? email.replace("@example.com", "@example..com") : email;
  });

describe("Property 1: Email validator matches the stated grammar", () => {
  it("accepts a string iff it satisfies the stated grammar (small alphabet)", () => {
    fc.assert(
      fc.property(grammarString, (value) => {
        expect(isValidEmail(value)).toBe(matchesGrammar(value));
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("accepts a string iff it satisfies the stated grammar (structured candidates)", () => {
    fc.assert(
      fc.property(structuredString, (value) => {
        expect(isValidEmail(value)).toBe(matchesGrammar(value));
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("accepts a string iff it satisfies the stated grammar (arbitrary strings)", () => {
    fc.assert(
      fc.property(fc.string({ maxLength: 40 }), (value) => {
        expect(isValidEmail(value)).toBe(matchesGrammar(value));
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("applies the 255-character limit exactly at the boundary", () => {
    fc.assert(
      fc.property(boundaryLengthString, (value) => {
        expect(isValidEmail(value)).toBe(matchesGrammar(value));
      }),
      { numRuns: NUM_RUNS },
    );
    expect(EMAIL_MAX_LENGTH).toBe(255);
    expect(isValidEmail("a".repeat(243) + "@example.com")).toBe(true); // 255 chars
    expect(isValidEmail("a".repeat(244) + "@example.com")).toBe(false); // 256 chars
  });

  it("validateEmail agrees with isValidEmail", () => {
    fc.assert(
      fc.property(grammarString, (value) => {
        expect(validateEmail(value).ok).toBe(isValidEmail(value));
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("rejects the empty string and well-known malformed examples", () => {
    for (const bad of ["", "@", "a@", "@b.com", "a@b", "a@b.", "a@.com", "a@b..com", "a@@b.com", "a@b@c.com"]) {
      expect(isValidEmail(bad)).toBe(false);
    }
    expect(isValidEmail("a@b.com")).toBe(true);
  });
});
