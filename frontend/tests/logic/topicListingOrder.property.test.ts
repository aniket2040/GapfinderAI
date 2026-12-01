import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { sortTopicsByLabel } from "../../src/logic/format/sort";
import {
  addManual,
  emptyRegistry,
  listSorted,
  upsertFromResponse,
  type TopicEntry,
  type TopicRegistryState,
} from "../../src/stores/topicRegistry";

// Feature: gapfinder-frontend, Property 13: Topic and Filter_Panel listings are sorted case-insensitively by label
// **Validates: Requirements 7.10**

const NUM_RUNS = 200;

/** Independent oracle for the display label: the name, or the id when the name is absent. */
function label(entry: { id: string; name: string | null }): string {
  return entry.name !== null && entry.name.trim() !== "" ? entry.name : entry.id;
}

/** Mixed-case text, so that case-insensitive ordering differs from code-unit ordering. */
const text = fc.stringOf(fc.constantFrom(..."aAbBcCzZ09 _-Éé".split("")), { minLength: 1, maxLength: 6 });

const topicEntry: fc.Arbitrary<TopicEntry> = fc.record({
  id: text,
  name: fc.option(text, { nil: null }),
  source: fc.constantFrom("response" as const, "manual" as const),
});

const topicEntries = fc.array(topicEntry, { maxLength: 30 });

function expectNonDecreasing(list: readonly TopicEntry[]): void {
  for (let i = 1; i < list.length; i++) {
    const prev = label(list[i - 1]).toLowerCase();
    const next = label(list[i]).toLowerCase();
    expect(prev <= next).toBe(true);
  }
}

function buildRegistry(entries: readonly TopicEntry[]): TopicRegistryState {
  let state = emptyRegistry();
  for (const e of entries) {
    if (e.source === "response" && e.name !== null) {
      state = upsertFromResponse(state, e.id, e.name);
    } else {
      const result = addManual(state, e.id, e.name ?? "");
      if (result.ok) state = result.value;
    }
  }
  return state;
}

describe("Property 13: Topic and Filter_Panel listings are sorted case-insensitively by label", () => {
  it("sortTopicsByLabel is non-decreasing by lowercase label and a permutation of the input", () => {
    fc.assert(
      fc.property(topicEntries, (entries) => {
        const input = entries.map((e) => ({ ...e })); // distinct object identities
        const snapshot = input.slice();
        const sorted = sortTopicsByLabel(input);

        expect(input).toEqual(snapshot); // input order untouched
        expect(sorted).toHaveLength(input.length);
        expectNonDecreasing(sorted);

        // Permutation: every input object appears exactly once in the output.
        const seen = new Set(sorted);
        expect(seen.size).toBe(input.length);
        for (const e of input) expect(seen.has(e)).toBe(true);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("listSorted (Quiz_Builder / Filter_Panel source) is non-decreasing and returns every registry entry once", () => {
    fc.assert(
      fc.property(topicEntries, (entries) => {
        const state = buildRegistry(entries);
        const stored = Array.from(state.entries.values());
        const listed = listSorted(state);

        expect(listed).toHaveLength(stored.length);
        expectNonDecreasing(listed);

        const seen = new Set(listed);
        expect(seen.size).toBe(stored.length);
        for (const e of stored) expect(seen.has(e)).toBe(true);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("orders mixed-case labels ignoring case, and falls back to the id when the name is absent", () => {
    const sorted = sortTopicsByLabel([
      { id: "zzz", name: "banana", source: "manual" as const },
      { id: "Apple-id", name: null, source: "manual" as const },
      { id: "m", name: "Cherry", source: "response" as const },
    ]);
    expect(sorted.map((e) => e.id)).toEqual(["Apple-id", "zzz", "m"]);
  });
});
