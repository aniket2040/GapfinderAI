import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  addManual,
  emptyRegistry,
  getEntry,
  listSorted,
  remove,
  upsertFromResponse,
  type TopicRegistryState,
} from "../../src/stores/topicRegistry";

// Feature: gapfinder-frontend, Property 10: Topic registry holds exactly one entry per id across any operation sequence
// **Validates: Requirements 7.1, 7.6**

const NUM_RUNS = 200;

/** Short mixed-case ids over a tiny alphabet, so that ids differing only by letter case collide often. */
const topicId = fc.stringOf(fc.constantFrom("a", "A", "b", "B", "1"), { minLength: 1, maxLength: 2 });

/** Non-empty, non-blank names. */
const topicName = fc.stringOf(fc.constantFrom("x", "Y", "z", "7", "-"), { minLength: 1, maxLength: 5 });

type Op =
  | { kind: "upsert"; id: string; name: string }
  | { kind: "addManual"; id: string; name: string }
  | { kind: "remove"; id: string };

const operation: fc.Arbitrary<Op> = fc.oneof(
  fc.record({ kind: fc.constant("upsert" as const), id: topicId, name: topicName }),
  fc.record({ kind: fc.constant("addManual" as const), id: topicId, name: fc.oneof(topicName, fc.constant("")) }),
  fc.record({ kind: fc.constant("remove" as const), id: topicId }),
);

const operations = fc.array(operation, { maxLength: 40 });

function expectOneEntryPerId(state: TopicRegistryState): void {
  const listed = listSorted(state);
  const lowerIds = listed.map((e) => e.id.toLowerCase());
  // At most one entry per id, compared case-insensitively.
  expect(new Set(lowerIds).size).toBe(lowerIds.length);
  expect(listed).toHaveLength(state.entries.size);
  // Each map key is the lowercased id of its entry.
  for (const [key, entry] of state.entries) expect(key).toBe(entry.id.toLowerCase());
}

describe("Property 10: Topic registry holds exactly one entry per id across any operation sequence", () => {
  it("keeps at most one entry per case-insensitive id, and upsertFromResponse marks the entry response-sourced with the given name", () => {
    fc.assert(
      fc.property(operations, (ops) => {
        let state = emptyRegistry();
        for (const op of ops) {
          const before = state;
          if (op.kind === "upsert") {
            state = upsertFromResponse(state, op.id, op.name);
            const entry = getEntry(state, op.id);
            expect(entry).toBeDefined();
            expect(entry?.source).toBe("response");
            expect(entry?.name).toBe(op.name);
          } else if (op.kind === "addManual") {
            const result = addManual(state, op.id, op.name);
            if (result.ok) state = result.value;
            else expect(getEntry(before, op.id)).toBeDefined(); // rejected only as a duplicate
          } else {
            state = remove(state, op.id);
            expect(getEntry(state, op.id)).toBeUndefined();
          }
          expectOneEntryPerId(state);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("matches a case-insensitive model of the operation sequence", () => {
    fc.assert(
      fc.property(operations, (ops) => {
        let state = emptyRegistry();
        const model = new Map<string, { name: string | null; source: "response" | "manual" }>();
        for (const op of ops) {
          const key = op.id.toLowerCase();
          if (op.kind === "upsert") {
            state = upsertFromResponse(state, op.id, op.name);
            model.set(key, { name: op.name, source: "response" });
          } else if (op.kind === "addManual") {
            const result = addManual(state, op.id, op.name);
            if (result.ok) {
              state = result.value;
              model.set(key, { name: op.name === "" ? null : op.name, source: "manual" });
            }
          } else {
            state = remove(state, op.id);
            model.delete(key);
          }
        }
        expect(state.entries.size).toBe(model.size);
        for (const [key, expected] of model) {
          const entry = state.entries.get(key);
          expect(entry?.name).toBe(expected.name);
          expect(entry?.source).toBe(expected.source);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("upserting an id that differs only by letter case replaces the existing entry instead of adding one", () => {
    const first = upsertFromResponse(emptyRegistry(), "AbC", "First");
    const second = upsertFromResponse(first, "aBc", "Second");
    expect(second.entries.size).toBe(1);
    expect(getEntry(second, "ABC")).toEqual({ id: "aBc", name: "Second", source: "response" });
  });
});
