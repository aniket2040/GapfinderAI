import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { nextUnansweredQuestion } from "../../src/logic/quiz/nextQuestion";

// Feature: gapfinder-frontend, Property 16: Next-unanswered-question selection is order-preserving and total
// **Validates: Requirements 9.1, 9.2, 9.6, 9.11**

const NUM_RUNS = 300;

interface Q {
  id: string;
  text: string;
}

/** Questions in quiz order with unique ids. */
const questionsArb = fc
  .uniqueArray(fc.string({ minLength: 1, maxLength: 8 }), { maxLength: 15 })
  .map((ids): Q[] => ids.map((id, i) => ({ id, text: `question ${i}` })));

/** Questions plus an answered set that mixes ids from the quiz and unrelated ids. */
const scenarioArb = questionsArb.chain((questions) =>
  fc
    .tuple(
      fc.subarray(questions.map((q) => q.id)),
      fc.array(fc.string({ minLength: 1, maxLength: 8 }), { maxLength: 5 }),
      fc.boolean(),
    )
    .map(([fromQuiz, extra, asSet]) => {
      const answered = [...fromQuiz, ...extra];
      return { questions, answered: asSet ? new Set(answered) : answered };
    }),
);

describe("Property 16: Next-unanswered-question selection is order-preserving and total", () => {
  it("returns the first question in quiz order whose id is not answered, else null", () => {
    fc.assert(
      fc.property(scenarioArb, ({ questions, answered }) => {
        const answeredSet = new Set(answered);
        const expected = questions.find((q) => !answeredSet.has(q.id)) ?? null;
        const actual = nextUnansweredQuestion(questions, answered);
        expect(actual).toBe(expected);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("signals none remaining exactly when every question id is answered", () => {
    fc.assert(
      fc.property(scenarioArb, ({ questions, answered }) => {
        const answeredSet = new Set(answered);
        const allAnswered = questions.every((q) => answeredSet.has(q.id));
        const actual = nextUnansweredQuestion(questions, answered);
        expect(actual === null).toBe(allAnswered);
        if (actual !== null) {
          expect(answeredSet.has(actual.id)).toBe(false);
          // Every question before the returned one is answered (order preserving).
          const idx = questions.indexOf(actual);
          for (const earlier of questions.slice(0, idx)) {
            expect(answeredSet.has(earlier.id)).toBe(true);
          }
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("returns the first question for an empty answered set and null once all ids are answered", () => {
    fc.assert(
      fc.property(questionsArb, (questions) => {
        expect(nextUnansweredQuestion(questions, [])).toBe(questions[0] ?? null);
        expect(nextUnansweredQuestion(questions, questions.map((q) => q.id))).toBeNull();
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("returns null for an empty quiz", () => {
    expect(nextUnansweredQuestion([], [])).toBeNull();
    expect(nextUnansweredQuestion([], ["x"])).toBeNull();
  });
});
