import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  compareCaseInsensitive,
  sortByKeyCaseInsensitive,
  sortTopicsByLabel,
} from "../../src/logic/format/sort";

// Feature: gapfinder-frontend, Property 30: Case-insensitive alphabetical sorters are stable, total-order-respecting permutations
// **Validates: Requirements 7.10, 15.1, 15.9**

const NUM_RUNS = 200;

/** Mixed-case text with many collisions ignoring case, so stability is actually exercised. */
const key = fc.stringOf(fc.constantFrom(..."aAbBcC0 _-Éé".split("")), { maxLength: 4 });

interface Item {
  key: string;
  seq: number;
}

/** Items with distinct object identity and a unique input position (`seq`). */
const items: fc.Arbitrary<Item[]> = fc
  .array(key, { maxLength: 40 })
  .map((keys) => keys.map((k, seq) => ({ key: k, seq })));

describe("Property 30: Case-insensitive alphabetical sorters are stable, total-order-respecting permutations", () => {
  it("returns a new array holding exactly the input items, leaving the input untouched", () => {
    fc.assert(
      fc.property(items, (input) => {
        const snapshot = input.slice();
        const sorted = sortByKeyCaseInsensitive(input, (i) => i.key);

        expect(sorted).not.toBe(input);
        expect(input).toEqual(snapshot);
        expect(sorted).toHaveLength(input.length);
        expect(new Set(sorted).size).toBe(input.length);
        for (const item of input) expect(sorted).toContain(item);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("is non-decreasing under case-insensitive comparison of the key", () => {
    fc.assert(
      fc.property(items, (input) => {
        const sorted = sortByKeyCaseInsensitive(input, (i) => i.key);
        for (let i = 1; i < sorted.length; i++) {
          expect(sorted[i - 1].key.toLowerCase() <= sorted[i].key.toLowerCase()).toBe(true);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("is stable: items with keys equal ignoring case keep their input order", () => {
    fc.assert(
      fc.property(items, (input) => {
        const sorted = sortByKeyCaseInsensitive(input, (i) => i.key);
        for (let i = 1; i < sorted.length; i++) {
          if (sorted[i - 1].key.toLowerCase() === sorted[i].key.toLowerCase()) {
            expect(sorted[i - 1].seq).toBeLessThan(sorted[i].seq);
          }
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("is idempotent, and sorting a shuffled copy yields the same key sequence", () => {
    fc.assert(
      fc.property(items, fc.infiniteStream(fc.nat()), (input, rnd) => {
        const sorted = sortByKeyCaseInsensitive(input, (i) => i.key);
        expect(sortByKeyCaseInsensitive(sorted, (i) => i.key)).toEqual(sorted);

        const shuffled = input.slice();
        const it = rnd[Symbol.iterator]();
        for (let i = shuffled.length - 1; i > 0; i--) {
          const j = (it.next().value as number) % (i + 1);
          [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
        }
        const keysOf = (list: Item[]) => list.map((i) => i.key.toLowerCase());
        expect(keysOf(sortByKeyCaseInsensitive(shuffled, (i) => i.key))).toEqual(keysOf(sorted));
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("compareCaseInsensitive is a total preorder: antisymmetric, reflexive and transitive", () => {
    fc.assert(
      fc.property(key, key, key, (a, b, c) => {
        expect(compareCaseInsensitive(a, a)).toBe(0);
        expect(Math.sign(compareCaseInsensitive(a, b)) + Math.sign(compareCaseInsensitive(b, a))).toBe(0);
        if (compareCaseInsensitive(a, b) <= 0 && compareCaseInsensitive(b, c) <= 0) {
          expect(compareCaseInsensitive(a, c)).toBeLessThanOrEqual(0);
        }
        expect(compareCaseInsensitive(a, b) === 0).toBe(a.toLowerCase() === b.toLowerCase());
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("sortTopicsByLabel (topic, class and student listings) is stable and non-decreasing by label", () => {
    const topic = fc.record({ id: key.filter((s) => s !== ""), name: fc.option(key, { nil: null }) });
    fc.assert(
      fc.property(fc.array(topic, { maxLength: 30 }), (topics) => {
        const input = topics.map((t, seq) => ({ ...t, seq }));
        const label = (t: { id: string; name: string | null }) =>
          t.name !== null && t.name.trim() !== "" ? t.name : t.id;
        const sorted = sortTopicsByLabel(input);

        expect(sorted).toHaveLength(input.length);
        expect(new Set(sorted).size).toBe(input.length);
        for (let i = 1; i < sorted.length; i++) {
          const prev = label(sorted[i - 1]).toLowerCase();
          const next = label(sorted[i]).toLowerCase();
          expect(prev <= next).toBe(true);
          if (prev === next) expect(sorted[i - 1].seq).toBeLessThan(sorted[i].seq);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("orders a concrete mixed-case example with ties kept in input order", () => {
    const sorted = sortByKeyCaseInsensitive(
      [{ n: "beta" }, { n: "Alpha" }, { n: "ALPHA" }, { n: "alpha" }, { n: "Beta" }],
      (x) => x.n,
    );
    expect(sorted.map((x) => x.n)).toEqual(["Alpha", "ALPHA", "alpha", "beta", "Beta"]);
  });
});
