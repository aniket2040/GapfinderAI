import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { decode, encode, type FilterSelection } from "../../src/logic/filters/filterCodec";

// Feature: gapfinder-frontend, Property 23: Filter encode/decode round trip
// **Validates: Requirements 11.10**

const NUM_RUNS = 200;

const pad = (n: number, width: number): string => String(n).padStart(width, "0");

/** A real calendar date as YYYY-MM-DD (year 1971-2100, including month ends and leap days). */
const dateArb: fc.Arbitrary<string> = fc
  .tuple(fc.integer({ min: 1971, max: 2100 }), fc.integer({ min: 1, max: 12 }), fc.integer({ min: 1, max: 31 }))
  .map(([y, m, d]) => {
    const daysInMonth = new Date(Date.UTC(y, m, 0)).getUTCDate();
    return `${pad(y, 4)}-${pad(m, 2)}-${pad(Math.min(d, daysInMonth), 2)}`;
  });

/** Optional start/end dates with start <= end whenever both are present. */
const dateRangeArb = fc
  .tuple(fc.option(dateArb, { nil: null }), fc.option(dateArb, { nil: null }))
  .map(([a, b]): { since: string | null; until: string | null } => {
    if (a !== null && b !== null && a > b) return { since: b, until: a };
    return { since: a, until: b };
  });

/** 0..50 distinct topic ids. */
const topicIdsArb = fc.uniqueArray(fc.uuid(), { minLength: 0, maxLength: 50 });

const selectionArb: fc.Arbitrary<FilterSelection> = fc
  .record({ topicIds: topicIdsArb, range: dateRangeArb, completedOnly: fc.boolean() })
  .map(({ topicIds, range, completedOnly }) => ({
    topicIds,
    since: range.since,
    until: range.until,
    completedOnly,
  }));

const sortedIds = (ids: readonly string[]): string[] => ids.map((id) => id.toLowerCase()).sort();

function expectEqualSelections(actual: FilterSelection, expected: FilterSelection): void {
  expect(sortedIds(actual.topicIds)).toEqual(sortedIds(expected.topicIds));
  expect(actual.since).toBe(expected.since);
  expect(actual.until).toBe(expected.until);
  expect(actual.completedOnly).toBe(expected.completedOnly);
}

describe("Property 23: Filter encode/decode round trip", () => {
  it("decode(encode(selection)) equals the selection (topic ids as an unordered set) with no dropped keys", () => {
    fc.assert(
      fc.property(selectionArb, (selection) => {
        const result = decode(new URLSearchParams(encode(selection)));
        expectEqualSelections(result.selection, selection);
        expect(result.droppedKeys).toEqual([]);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("survives serialization to a query string and back", () => {
    fc.assert(
      fc.property(selectionArb, (selection) => {
        const query = new URLSearchParams(encode(selection)).toString();
        const result = decode(new URLSearchParams(query));
        expectEqualSelections(result.selection, selection);
        expect(result.droppedKeys).toEqual([]);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("round-trips the empty selection to an empty address", () => {
    const empty: FilterSelection = { topicIds: [], since: null, until: null, completedOnly: false };
    expect(encode(empty)).toEqual({});
    const result = decode(new URLSearchParams(encode(empty)));
    expect(result.selection).toEqual(empty);
    expect(result.droppedKeys).toEqual([]);
  });
});
