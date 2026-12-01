import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { orderClassTopics } from "../../src/logic/classes/orderClassTopics";

// Feature: gapfinder-frontend, Property 31: Class topic ordering places suppressed topics last
// **Validates: Requirements 16.2**

const NUM_RUNS = 200;

interface TestTopic {
  id: number;
  suppressed: boolean;
  mean_score_pct: number | null;
}

/** Topics with distinct ids; scores are drawn from a small range so ties occur. */
function topicList(meanArb: fc.Arbitrary<number | null>): fc.Arbitrary<TestTopic[]> {
  return fc
    .array(fc.record({ suppressed: fc.boolean(), mean_score_pct: meanArb }), { maxLength: 30 })
    .map((items) => items.map((item, id) => ({ id, ...item })));
}

const numericMean = fc.integer({ min: 0, max: 100 });
const optionalMean = fc.option(numericMean, { nil: null });

describe("Property 31: Class topic ordering places suppressed topics last", () => {
  it("sorts non-suppressed topics ascending by mean and puts every suppressed topic last", () => {
    fc.assert(
      fc.property(topicList(numericMean), (topics) => {
        const snapshot = topics.map((t) => ({ ...t }));
        const result = orderClassTopics(topics);

        // Input is not mutated.
        expect(topics).toEqual(snapshot);

        // Permutation of the input (same object references, same length).
        expect(result).toHaveLength(topics.length);
        expect([...result].sort((a, b) => a.id - b.id)).toEqual(topics);
        for (const item of result) expect(topics).toContain(item);

        // Every suppressed topic comes after every non-suppressed topic.
        const firstSuppressed = result.findIndex((t) => t.suppressed);
        if (firstSuppressed !== -1) {
          for (let i = firstSuppressed; i < result.length; i++) {
            expect(result[i].suppressed).toBe(true);
          }
        }

        // Non-suppressed topics are ascending by mean score percentage.
        const visible = result.filter((t) => !t.suppressed);
        for (let i = 1; i < visible.length; i++) {
          expect(visible[i - 1].mean_score_pct as number).toBeLessThanOrEqual(
            visible[i].mean_score_pct as number,
          );
        }

        // The non-suppressed prefix has exactly the non-suppressed input topics.
        expect(visible).toHaveLength(topics.filter((t) => !t.suppressed).length);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("keeps suppressed topics last and the result a permutation even when means are missing", () => {
    fc.assert(
      fc.property(topicList(optionalMean), (topics) => {
        const result = orderClassTopics(topics);

        expect(result).toHaveLength(topics.length);
        expect([...result].sort((a, b) => a.id - b.id)).toEqual(topics);

        const firstSuppressed = result.findIndex((t) => t.suppressed);
        if (firstSuppressed !== -1) {
          for (let i = firstSuppressed; i < result.length; i++) {
            expect(result[i].suppressed).toBe(true);
          }
        }

        // Among non-suppressed topics that have a mean, the order is ascending.
        const withMean = result.filter((t) => !t.suppressed && t.mean_score_pct !== null);
        for (let i = 1; i < withMean.length; i++) {
          expect(withMean[i - 1].mean_score_pct as number).toBeLessThanOrEqual(
            withMean[i].mean_score_pct as number,
          );
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("orders a concrete example", () => {
    const topics = [
      { id: 0, suppressed: true, mean_score_pct: 10 },
      { id: 1, suppressed: false, mean_score_pct: 80 },
      { id: 2, suppressed: false, mean_score_pct: 30 },
    ];
    expect(orderClassTopics(topics).map((t) => t.id)).toEqual([2, 1, 0]);
  });
});
