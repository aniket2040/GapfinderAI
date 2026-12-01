import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  buildGenerateRequest,
  type QuizFormValues,
} from "../../src/logic/quiz/buildGenerateRequest";

// Feature: gapfinder-frontend, Property 15: Quiz generation request construction preserves and normalizes a valid form
// **Validates: Requirements 8.10**

const NUM_RUNS = 200;

/** Three non-negative integers that sum to exactly 100. */
const splitOf100 = fc
  .tuple(fc.integer({ min: 0, max: 100 }), fc.integer({ min: 0, max: 100 }))
  .map(([a, b]) => {
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    return [lo, hi - lo, 100 - hi] as const;
  });

/** Titles of at most 255 characters: empty, whitespace-only, padded and plain. */
const WHITESPACE = [" ", "\t", "\n", "\u00a0", "\u2003"] as const;
const whitespace = fc.array(fc.constantFrom(...WHITESPACE), { maxLength: 6 }).map((a) => a.join(""));
const titleArb = fc.oneof(
  { weight: 2, arbitrary: fc.constant("") },
  { weight: 3, arbitrary: whitespace },
  { weight: 3, arbitrary: fc.string({ maxLength: 40 }) },
  {
    weight: 3,
    arbitrary: fc
      .tuple(whitespace, fc.string({ minLength: 1, maxLength: 40 }), whitespace)
      .map(([l, m, r]) => l + m + r),
  },
);

/** 1..50 distinct topic ids in arbitrary order. */
const topicIdsArb = fc.uniqueArray(fc.uuid(), { minLength: 1, maxLength: 50 });

const validFormArb: fc.Arbitrary<QuizFormValues> = fc
  .record({
    topicIds: topicIdsArb,
    questionCount: fc.integer({ min: 1, max: 100 }),
    title: titleArb,
    difficulty: splitOf100,
    types: splitOf100,
    proportionalCoverage: fc.boolean(),
    excludeSeenQuestions: fc.boolean(),
  })
  .map(({ difficulty, types, ...rest }) => ({
    ...rest,
    difficultyShares: { easy: difficulty[0], medium: difficulty[1], hard: difficulty[2] },
    questionTypeShares: { multiple_choice: types[0], short_answer: types[1], true_false: types[2] },
  }));

describe("Property 15: Quiz generation request construction preserves and normalizes a valid form", () => {
  it("divides each share by 100, carries topic ids and count unchanged, and includes the title only when non-empty after trim", () => {
    fc.assert(
      fc.property(validFormArb, (form) => {
        const req = buildGenerateRequest(form);

        // Each share is exactly the entered percentage divided by 100.
        expect(req.difficulty_distribution).toEqual({
          easy: form.difficultyShares.easy / 100,
          medium: form.difficultyShares.medium / 100,
          hard: form.difficultyShares.hard / 100,
        });
        expect(req.question_type_distribution).toEqual({
          multiple_choice: form.questionTypeShares.multiple_choice / 100,
          short_answer: form.questionTypeShares.short_answer / 100,
          true_false: form.questionTypeShares.true_false / 100,
        });

        // Each group sums to 1.0 (within floating point tolerance).
        const d = req.difficulty_distribution;
        const t = req.question_type_distribution;
        expect(d.easy + d.medium + d.hard).toBeCloseTo(1.0, 9);
        expect(t.multiple_choice + t.short_answer + t.true_false).toBeCloseTo(1.0, 9);

        // Exactly the selected topic ids (same order, no additions) and count.
        expect(req.topic_ids).toEqual([...form.topicIds]);
        expect(req.question_count).toBe(form.questionCount);

        // Toggles are carried through.
        expect(req.proportional_coverage).toBe(form.proportionalCoverage);
        expect(req.exclude_seen_questions).toBe(form.excludeSeenQuestions);

        // Title is present only when non-empty after trimming.
        const trimmed = form.title.trim();
        if (trimmed === "") {
          expect("title" in req).toBe(false);
          expect(req.title).toBeUndefined();
        } else {
          expect(req.title).toBe(trimmed);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("omits the title for empty and whitespace-only input and trims a padded title", () => {
    const base: QuizFormValues = {
      topicIds: ["a", "b"],
      questionCount: 5,
      title: "",
      difficultyShares: { easy: 20, medium: 50, hard: 30 },
      questionTypeShares: { multiple_choice: 60, short_answer: 30, true_false: 10 },
      proportionalCoverage: true,
      excludeSeenQuestions: false,
    };
    expect("title" in buildGenerateRequest(base)).toBe(false);
    expect("title" in buildGenerateRequest({ ...base, title: "  \t " })).toBe(false);
    expect(buildGenerateRequest({ ...base, title: "  Week 3 quiz " }).title).toBe("Week 3 quiz");
    expect(buildGenerateRequest(base).difficulty_distribution).toEqual({
      easy: 0.2,
      medium: 0.5,
      hard: 0.3,
    });
  });
});
