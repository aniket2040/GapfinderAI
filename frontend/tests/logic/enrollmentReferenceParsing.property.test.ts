import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { parseReferences } from "../../src/logic/enrollment/enrollmentParser";

// Feature: gapfinder-frontend, Property 28: Enrollment reference parsing is a deduplicating, order-preserving, classifying partition
// **Validates: Requirements 15.6, 15.7**

const NUM_RUNS = 200;

/** Characters that never act as separators (no comma, no whitespace), mixed case and with "@". */
const tokenChar = fc.constantFrom(
  ..."abcXYZ019-_.@+".split(""),
  "A",
  "b",
  "C",
  "é",
  "É",
);
const tokenArb = fc.stringOf(tokenChar, { minLength: 1, maxLength: 12 });

/** Separator runs made of commas and whitespace, at least one character long. */
const separatorArb = fc.stringOf(fc.constantFrom(",", " ", "\t", "\n", "\r", ", ", "\u00a0", "\u2003"), {
  minLength: 1,
  maxLength: 4,
});
/** Optional leading/trailing separator runs (may be empty). */
const edgeArb = fc.oneof(fc.constant(""), separatorArb);

/** A token list joined by separator runs, with optional leading/trailing separators. */
const inputArb = fc
  .tuple(
    fc.array(tokenArb, { maxLength: 15 }),
    fc.array(separatorArb, { minLength: 16, maxLength: 16 }),
    edgeArb,
    edgeArb,
  )
  .map(([tokens, seps, lead, trail]) => {
    let body = "";
    tokens.forEach((t, i) => {
      body += (i === 0 ? "" : seps[i]) + t;
    });
    return { tokens, input: `${lead}${body}${trail}` };
  });

/** Duplicate-heavy variant: tokens drawn from a tiny pool with random casing. */
const duplicateHeavyArb = fc
  .tuple(
    fc.array(
      fc.tuple(fc.constantFrom("a@b.c", "x", "Y@z.org", "123", "abc"), fc.boolean()),
      { maxLength: 15 },
    ),
    separatorArb,
  )
  .map(([picks, sep]) => {
    const tokens = picks.map(([base, upper]) => (upper ? base.toUpperCase() : base));
    return { tokens, input: tokens.join(sep) };
  });

/** Independent oracle: first occurrence of each case-insensitive token, in order. */
function expectedFrom(tokens: string[]): string[] {
  const out: string[] = [];
  for (const t of tokens) {
    if (!out.some((o) => o.toLowerCase() === t.toLowerCase())) out.push(t);
  }
  return out;
}

describe("Property 28: Enrollment reference parsing is a deduplicating, order-preserving, classifying partition", () => {
  it("returns each token once, keeping first occurrence casing and input order", () => {
    fc.assert(
      fc.property(fc.oneof(inputArb, duplicateHeavyArb), ({ tokens, input }) => {
        const result = parseReferences(input);
        expect(result.map((r) => r.raw)).toEqual(expectedFrom(tokens));
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("classifies each reference as email if and only if it contains '@'", () => {
    fc.assert(
      fc.property(fc.oneof(inputArb, duplicateHeavyArb), ({ input }) => {
        for (const ref of parseReferences(input)) {
          expect(ref.kind).toBe(ref.raw.includes("@") ? "email" : "studentId");
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("holds for arbitrary strings: no empty or separator-containing refs, no case-insensitive duplicates", () => {
    fc.assert(
      fc.property(fc.string({ maxLength: 60 }), fc.fullUnicodeString({ maxLength: 40 }), (a, b) => {
        for (const input of [a, b, `${a},${b}`]) {
          const result = parseReferences(input);
          const lowered = result.map((r) => r.raw.toLowerCase());
          expect(new Set(lowered).size).toBe(lowered.length);
          for (const ref of result) {
            expect(ref.raw).not.toBe("");
            expect(ref.raw).toBe(ref.raw.trim());
            expect(/[,\s]/.test(ref.raw)).toBe(false);
            expect(ref.kind).toBe(ref.raw.includes("@") ? "email" : "studentId");
          }
          // every reference is a token of the input
          const inputTokens = input.split(/[,\s]+/).filter((t) => t !== "");
          for (const ref of result) expect(inputTokens).toContain(ref.raw);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("returns an empty list for empty or separator-only input", () => {
    fc.assert(
      fc.property(fc.oneof(fc.constant(""), separatorArb), (input) => {
        expect(parseReferences(input)).toEqual([]);
      }),
      { numRuns: NUM_RUNS },
    );
  });
});
