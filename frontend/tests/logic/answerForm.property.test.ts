import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  validateAnswer,
  type AnswerInput,
  type AnswerQuestionType,
} from "../../src/logic/validators/answerForm";

// Feature: gapfinder-frontend, Property 19: Answer input validator matches the stated per-type rules
// **Validates: Requirements 9.16**

const NUM_RUNS = 200;
const LIMIT = 5000;

const choiceType = fc.constantFrom<AnswerQuestionType>("multiple_choice", "true_false");

/** "No choice selected" values versus real selections. */
const noChoice = fc.constantFrom<string | null | undefined>(null, undefined, "");
const someChoice = fc.oneof(
  fc.constantFrom("A", "B", "C", "D", "true", "false"),
  fc.string({ minLength: 1, maxLength: 20 }),
);
const anyChoice = fc.oneof(noChoice, someChoice);

const whitespace = fc.stringOf(fc.constantFrom(" ", "\t", "\n", "\r", "\u00a0", "\u2003"), { maxLength: 30 });

/** Text whose trimmed length is exactly `n`, padded with arbitrary whitespace. */
const textWithTrimmedLength = (n: number) =>
  fc
    .tuple(whitespace, fc.string({ unit: fc.constantFrom("a", "Z", "7", "é", "-", "?"), minLength: n, maxLength: n }), whitespace)
    .map(([lead, body, trail]) => lead + body + trail);

/** Texts biased toward the empty and 5000-character boundaries. */
const anyText = fc.oneof(
  fc.constantFrom<string | null | undefined>(null, undefined, ""),
  whitespace,
  fc.string({ maxLength: 50 }),
  fc.fullUnicodeString({ maxLength: 50 }),
  fc.constantFrom(0, 1, LIMIT - 1, LIMIT, LIMIT + 1, LIMIT + 2).chain(textWithTrimmedLength),
);

describe("Property 19: Answer input validator matches the stated per-type rules", () => {
  it("multiple_choice / true_false: accepted iff a choice is selected, regardless of text", () => {
    fc.assert(
      fc.property(choiceType, anyChoice, anyText, (questionType, choice, text) => {
        const input: AnswerInput = { questionType, choice, text };
        const result = validateAnswer(input);
        const expectedOk = choice !== null && choice !== undefined && choice !== "";
        expect(result.ok).toBe(expectedOk);
        if (!result.ok) expect(result.message.length).toBeGreaterThan(0);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("short_answer: accepted iff trimmed text is non-empty and at most 5000 characters, regardless of choice", () => {
    fc.assert(
      fc.property(anyText, anyChoice, (text, choice) => {
        const result = validateAnswer({ questionType: "short_answer", choice, text });
        const trimmedLength = (text ?? "").trim().length;
        const expectedOk = trimmedLength > 0 && trimmedLength <= LIMIT;
        expect(result.ok).toBe(expectedOk);
        if (!result.ok) expect(result.message.length).toBeGreaterThan(0);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("short_answer: padding whitespace never counts toward the 5000 limit", () => {
    fc.assert(
      fc.property(
        fc.constantFrom(1, 2, LIMIT - 1, LIMIT),
        whitespace,
        whitespace,
        (n, lead, trail) => {
          const text = lead + "x".repeat(n) + trail;
          expect(validateAnswer({ questionType: "short_answer", text }).ok).toBe(true);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("boundary examples", () => {
    expect(validateAnswer({ questionType: "short_answer", text: "x".repeat(LIMIT) }).ok).toBe(true);
    expect(validateAnswer({ questionType: "short_answer", text: "x".repeat(LIMIT + 1) }).ok).toBe(false);
    expect(validateAnswer({ questionType: "short_answer", text: "   \n\t " }).ok).toBe(false);
    expect(validateAnswer({ questionType: "short_answer", text: "" }).ok).toBe(false);
    expect(validateAnswer({ questionType: "short_answer" }).ok).toBe(false);
    expect(validateAnswer({ questionType: "multiple_choice", choice: null }).ok).toBe(false);
    expect(validateAnswer({ questionType: "true_false" }).ok).toBe(false);
    expect(validateAnswer({ questionType: "true_false", choice: "false" }).ok).toBe(true);
    expect(validateAnswer({ questionType: "multiple_choice", choice: "B" }).ok).toBe(true);
  });
});
