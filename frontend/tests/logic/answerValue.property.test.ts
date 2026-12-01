import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { buildAnswerValue } from "../../src/logic/quiz/answerValue";

// Feature: gapfinder-frontend, Property 17: Answer value construction matches the question type's expected format
// **Validates: Requirements 9.4**

const NUM_RUNS = 200;

const anyText = fc.oneof(fc.string(), fc.fullUnicodeString(), fc.constantFrom("", " ", "  x  ", "true", "false", "\n\t"));

describe("Property 17: Answer value construction matches the question type's expected format", () => {
  it("multiple_choice: equals the selected option key", () => {
    fc.assert(
      fc.property(
        fc.oneof(fc.constantFrom("A", "B", "C", "D"), fc.string({ minLength: 1 })),
        (selectedKey) => {
          expect(buildAnswerValue({ type: "multiple_choice", selectedKey })).toBe(selectedKey);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("true_false: is exactly \"true\" or \"false\" matching the selected choice", () => {
    fc.assert(
      fc.property(fc.boolean(), fc.boolean(), (value, asString) => {
        const choice = asString ? (value ? "true" : "false") : value;
        const result = buildAnswerValue({ type: "true_false", choice });
        expect(result).toBe(value ? "true" : "false");
        expect(["true", "false"]).toContain(result);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("short_answer: returns the entered text unchanged", () => {
    fc.assert(
      fc.property(anyText, (text) => {
        expect(buildAnswerValue({ type: "short_answer", text })).toBe(text);
      }),
      { numRuns: NUM_RUNS },
    );
  });
});
