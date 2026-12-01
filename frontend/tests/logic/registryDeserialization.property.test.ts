import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  deserialize,
  registryKey,
  serialize,
  type TopicRegistryState,
} from "../../src/stores/topicRegistry";

// Feature: gapfinder-frontend, Property 12: Topic registry persistence never throws on malformed stored data
// **Validates: Requirements 7.9**

const NUM_RUNS = 200;

/** A state is usable when it has a Map of well-formed entries keyed by their lowercased id. */
function expectUsable(state: TopicRegistryState): void {
  expect(state.entries).toBeInstanceOf(Map);
  for (const [key, entry] of state.entries) {
    expect(typeof entry.id).toBe("string");
    expect(entry.id.trim()).not.toBe("");
    expect(key).toBe(registryKey(entry.id));
    expect(entry.name === null || typeof entry.name === "string").toBe(true);
    expect(["response", "manual"]).toContain(entry.source);
  }
  // The state must be serializable and stable under another round trip.
  const again = deserialize(serialize(state));
  expect(Array.from(again.entries.keys()).sort()).toEqual(Array.from(state.entries.keys()).sort());
}

/** Arbitrary JSON-ish values, including registry-like shapes with bad entries. */
const looseEntry = fc.oneof(
  fc.jsonValue(),
  fc.record(
    {
      id: fc.oneof(fc.string(), fc.integer(), fc.constant(null)),
      name: fc.oneof(fc.string(), fc.integer(), fc.constant(null)),
      source: fc.oneof(fc.constantFrom("response", "manual", "other"), fc.integer()),
    },
    { requiredKeys: [] },
  ),
);

const registryLike = fc
  .record(
    {
      version: fc.oneof(fc.integer(), fc.string()),
      entries: fc.oneof(fc.array(looseEntry, { maxLength: 8 }), fc.jsonValue()),
    },
    { requiredKeys: [] },
  )
  .map((v) => JSON.stringify(v));

const anyStoredText = fc.oneof(
  fc.string(),
  fc.fullUnicodeString(),
  fc.jsonValue().map((v) => JSON.stringify(v)),
  registryLike,
  fc.constantFrom("", "null", "undefined", "{", "[", "{}", "[]", '{"entries":null}', '{"entries":"x"}'),
);

describe("Property 12: Topic registry persistence never throws on malformed stored data", () => {
  it("deserialize returns a usable state and never throws for any stored string", () => {
    fc.assert(
      fc.property(anyStoredText, (text) => {
        let state: TopicRegistryState | undefined;
        expect(() => {
          state = deserialize(text);
        }).not.toThrow();
        expectUsable(state as TopicRegistryState);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("returns an empty registry for null and for text that is not a registry shape", () => {
    expect(deserialize(null).entries.size).toBe(0);
    fc.assert(
      fc.property(
        fc.oneof(
          fc.jsonValue().filter((v) => typeof v !== "object" || v === null || Array.isArray(v)),
          fc.constant("not json {"),
        ),
        (value) => {
          const text = typeof value === "string" ? value : JSON.stringify(value);
          expect(deserialize(text).entries.size).toBe(0);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("round-trips a valid registry through serialize and deserialize", () => {
    const entry = fc.record({
      id: fc.string({ minLength: 1, maxLength: 12 }).filter((s) => s.trim() !== ""),
      name: fc.option(fc.string({ maxLength: 12 }), { nil: null }),
      source: fc.constantFrom("response" as const, "manual" as const),
    });
    fc.assert(
      fc.property(fc.array(entry, { maxLength: 8 }), (list) => {
        const entries = new Map(list.map((e) => [registryKey(e.id), e] as const));
        const restored = deserialize(serialize({ entries }));
        expect(Array.from(restored.entries.entries())).toEqual(Array.from(entries.entries()));
      }),
      { numRuns: NUM_RUNS },
    );
  });
});
