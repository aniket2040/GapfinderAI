import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { validateQuizForm, type QuizFormValues } from "../../src/logic/validators/quizForm";

// Feature: gapfinder-frontend, Property 14: Quiz form validity matches every stated numeric and share rule
// **Validates: Requirements 8.3, 8.9**

const NUM_RUNS = 300;

/** Independent oracle for the question count: whole number 1..100. */
function countOk(raw: string | number | null | undefined): boolean {
  if (raw === null || raw === undefined) return false;
  if (typeof raw === "number") return Number.isInteger(raw) && raw >= 1 && raw <= 100;
  const t = raw.trim();
  if (!/^[0-9]+$/.test(t)) return false;
  const n = Number(t);
  return n >= 1 && n <= 100;
}

function expectedValidity(v: QuizFormValues) {
  const topics = Number.isInteger(v.topicCount) && v.topicCount >= 1 && v.topicCount <= 50;
  const count = countOk(v.questionCount);
  const title = v.title.length <= 255;
  const d = v.difficultyShares.easy + v.difficultyShares.medium + v.difficultyShares.hard === 100;
  const t =
    v.typeShares.multiple_choice + v.typeShares.short_answer + v.typeShares.true_false === 100;
  return { topics, count, title, d, t, valid: topics && count && title && d && t };
}

/** Three non-negative integers that sum to exactly 100. */
const splitOf100 = fc
  .tuple(fc.integer({ min: 0, max: 100 }), fc.integer({ min: 0, max: 100 }))
  .map(([a, b]) => {
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    return [lo, hi - lo, 100 - hi] as const;
  });

/** Three integers that mostly do not sum to 100, including near misses. */
const nearSplit = fc.oneof(
  splitOf100.chain(([a, b, c]) =>
    fc.constantFrom(-2, -1, 1, 2).map((delta) => [a + delta, b, c] as const),
  ),
  fc.tuple(
    fc.integer({ min: 0, max: 100 }),
    fc.integer({ min: 0, max: 100 }),
    fc.integer({ min: 0, max: 100 }),
  ),
);

const sharesTriple = fc.oneof({ weight: 3, arbitrary: splitOf100 }, { weight: 2, arbitrary: nearSplit });

const topicCountArb = fc.oneof(
  { weight: 3, arbitrary: fc.integer({ min: 1, max: 50 }) },
  { weight: 2, arbitrary: fc.constantFrom(-1, 0, 51, 52, 100) },
  { weight: 1, arbitrary: fc.integer({ min: -5, max: 120 }) },
);

const questionCountArb: fc.Arbitrary<string | number | null | undefined> = fc.oneof(
  { weight: 3, arbitrary: fc.integer({ min: 1, max: 100 }) },
  { weight: 3, arbitrary: fc.integer({ min: 1, max: 100 }).map(String) },
  { weight: 2, arbitrary: fc.constantFrom(0, 101, 102, -1, 1000) },
  { weight: 2, arbitrary: fc.constantFrom("0", "101", "-1", "1.5", "1e1", "abc", "", "  ", "+5", " 7 ") },
  { weight: 1, arbitrary: fc.double({ noNaN: true, noDefaultInfinity: true, min: -10, max: 150 }) },
  { weight: 1, arbitrary: fc.string({ maxLength: 6 }) },
  { weight: 1, arbitrary: fc.constantFrom(null, undefined) },
);

const titleArb = fc.oneof(
  { weight: 2, arbitrary: fc.constant("") },
  { weight: 2, arbitrary: fc.string({ maxLength: 40 }) },
  {
    weight: 3,
    arbitrary: fc.integer({ min: 250, max: 260 }).map((n) => "t".repeat(n)),
  },
);

const formArb: fc.Arbitrary<QuizFormValues> = fc
  .record({
    topicCount: topicCountArb,
    questionCount: questionCountArb,
    title: titleArb,
    difficulty: sharesTriple,
    types: sharesTriple,
  })
  .map(({ topicCount, questionCount, title, difficulty, types }) => ({
    topicCount,
    questionCount,
    title,
    difficultyShares: { easy: difficulty[0], medium: difficulty[1], hard: difficulty[2] },
    typeShares: { multiple_choice: types[0], short_answer: types[1], true_false: types[2] },
  }));

describe("Property 14: Quiz form validity matches every stated numeric and share rule", () => {
  it("is valid iff topics, question count, title length and both share sums all satisfy their rules", () => {
    fc.assert(
      fc.property(formArb, (values) => {
        const expected = expectedValidity(values);
        const result = validateQuizForm(values);
        expect(result.valid).toBe(expected.valid);
        // One error per failing control, none for passing controls.
        expect(result.errors.topics !== undefined).toBe(!expected.topics);
        expect(result.errors.questionCount !== undefined).toBe(!expected.count);
        expect(result.errors.title !== undefined).toBe(!expected.title);
        expect(result.errors.difficultyShares !== undefined).toBe(!expected.d);
        expect(result.errors.typeShares !== undefined).toBe(!expected.t);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("accepts the boundary values 1 and 50 topics, 1 and 100 questions, and a 255-character title", () => {
    const base: QuizFormValues = {
      topicCount: 1,
      questionCount: "1",
      title: "a".repeat(255),
      difficultyShares: { easy: 100, medium: 0, hard: 0 },
      typeShares: { multiple_choice: 0, short_answer: 0, true_false: 100 },
    };
    expect(validateQuizForm(base).valid).toBe(true);
    expect(validateQuizForm({ ...base, topicCount: 50, questionCount: 100 }).valid).toBe(true);
    expect(validateQuizForm({ ...base, topicCount: 0 }).valid).toBe(false);
    expect(validateQuizForm({ ...base, topicCount: 51 }).valid).toBe(false);
    expect(validateQuizForm({ ...base, questionCount: "101" }).valid).toBe(false);
    expect(validateQuizForm({ ...base, questionCount: "2.5" }).valid).toBe(false);
    expect(validateQuizForm({ ...base, title: "a".repeat(256) }).valid).toBe(false);
  });
});
