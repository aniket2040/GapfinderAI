import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  assistantInputState,
  canSendQuestion,
  remainingCharacters,
} from "../../src/logic/validators/assistantInput";

// Feature: gapfinder-frontend, Property 26: Assistant input length and whitespace rule matches the stated limit
// **Validates: Requirements 13.5**

const NUM_RUNS = 200;
const LIMIT = 2000;

/** Independent oracle for "holds only whitespace characters" (empty counts as whitespace-only). */
const WHITESPACE_ONLY = /^\s*$/;

function expectedDisabled(question: string): boolean {
  return question.length > LIMIT || WHITESPACE_ONLY.test(question);
}

const wsChar = fc.constantFrom(" ", "\t", "\n", "\r", "\u00a0", "\u2003", "\u3000", "\ufeff");

const questionArb = fc.oneof(
  fc.string({ maxLength: 50 }),
  fc.constant(""),
  // whitespace-only of varying length, including over the limit
  fc.stringOf(wsChar, { maxLength: 30 }),
  fc.stringOf(wsChar, { minLength: LIMIT - 2, maxLength: LIMIT + 3 }),
  // boundary lengths around 2000 with real content
  fc.integer({ min: LIMIT - 3, max: LIMIT + 3 }).map((n) => "a".repeat(n)),
  // whitespace padding around a single visible character, at the boundary
  fc
    .tuple(fc.integer({ min: 0, max: LIMIT + 2 }), fc.nat(LIMIT + 2))
    .map(([len, pos]) => {
      const chars = Array.from({ length: Math.max(len, 1) }, () => " ");
      chars[Math.min(pos, chars.length - 1)] = "x";
      return chars.join("");
    }),
  fc.string({ minLength: LIMIT - 5, maxLength: LIMIT + 5 }),
);

describe("Property 26: Assistant input length and whitespace rule matches the stated limit", () => {
  it("remaining count is 2000 minus the length, and sending is disabled iff over 2000 or whitespace-only", () => {
    fc.assert(
      fc.property(questionArb, (question) => {
        expect(remainingCharacters(question)).toBe(LIMIT - question.length);
        expect(canSendQuestion(question)).toBe(!expectedDisabled(question));
        expect(assistantInputState(question)).toEqual({
          remaining: LIMIT - question.length,
          sendDisabled: expectedDisabled(question),
        });
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("handles the boundary examples", () => {
    expect(assistantInputState("")).toEqual({ remaining: 2000, sendDisabled: true });
    expect(assistantInputState(" \n\t")).toEqual({ remaining: 1997, sendDisabled: true });
    expect(assistantInputState("a".repeat(2000))).toEqual({ remaining: 0, sendDisabled: false });
    expect(assistantInputState("a".repeat(2001))).toEqual({ remaining: -1, sendDisabled: true });
    expect(assistantInputState(`${" ".repeat(1999)}x`).sendDisabled).toBe(false);
  });
});
