import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  MAX_FILTER_TOPICS,
  addTopic,
  isSelectionValid,
  setDates,
  validateDateRange,
  type FilterSelection,
} from "../../src/logic/filters/filterCodec";

// Feature: gapfinder-frontend, Property 20: Filter selection validators match the stated topic-count and date-order rules
// **Validates: Requirements 11.2, 11.3**

const NUM_RUNS = 200;

const DAY_MS = 86_400_000;
const MIN_DAY = Date.UTC(1990, 0, 1) / DAY_MS;
const MAX_DAY = Date.UTC(2100, 11, 31) / DAY_MS;

/** Day number (days since epoch) -> YYYY-MM-DD, formatted independently of the codec. */
function formatDay(day: number): string {
  return new Date(day * DAY_MS).toISOString().slice(0, 10);
}

/** A date as a (day number, text) pair so the oracle compares numbers, not strings. */
const dayArb = fc.integer({ min: MIN_DAY, max: MAX_DAY });

const nullableDay = fc.option(dayArb, { nil: null });

/** Distinct (case-insensitively) valid topic ids, count within [min, max]. */
const topicIdsArb = (min: number, max: number): fc.Arbitrary<string[]> =>
  fc.uniqueArray(fc.uuid(), { minLength: min, maxLength: max, selector: (id) => id.toLowerCase() });

const selectionArb = (ids: fc.Arbitrary<string[]>): fc.Arbitrary<FilterSelection> =>
  fc.record({
    topicIds: ids,
    since: nullableDay.map((d) => (d === null ? null : formatDay(d))),
    until: nullableDay.map((d) => (d === null ? null : formatDay(d))),
    completedOnly: fc.boolean(),
  });

/** Valid selections: ids distinct, dates in order (so the selection is "previously valid"). */
const validSelectionArb = (ids: fc.Arbitrary<string[]>): fc.Arbitrary<FilterSelection> =>
  fc
    .record({ topicIds: ids, a: nullableDay, b: nullableDay, completedOnly: fc.boolean() })
    .map(({ topicIds, a, b, completedOnly }) => {
      let since = a;
      let until = b;
      if (since !== null && until !== null && since > until) [since, until] = [until, since];
      return {
        topicIds,
        since: since === null ? null : formatDay(since),
        until: until === null ? null : formatDay(until),
        completedOnly,
      };
    });

describe("Property 20: filter selection guards", () => {
  it("rejects adding a topic when 50 are already selected and leaves the selection unchanged", () => {
    fc.assert(
      fc.property(
        validSelectionArb(topicIdsArb(MAX_FILTER_TOPICS, MAX_FILTER_TOPICS)),
        fc.uuid(),
        (selection, candidate) => {
          fc.pre(!selection.topicIds.some((id) => id.toLowerCase() === candidate.toLowerCase()));
          expect(isSelectionValid(selection)).toBe(true);
          const before = structuredClone(selection);

          const result = addTopic(selection, candidate);

          expect(result.ok).toBe(false);
          if (!result.ok) {
            expect(result.reason).toBe("max_topics");
            expect(result.message.length).toBeGreaterThan(0);
          }
          expect(result.selection).toEqual(before);
          expect(selection).toEqual(before);
          expect(result.selection.topicIds).toHaveLength(MAX_FILTER_TOPICS);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("accepts adding a new topic when fewer than 50 are selected", () => {
    fc.assert(
      fc.property(
        validSelectionArb(topicIdsArb(0, MAX_FILTER_TOPICS - 1)),
        fc.uuid(),
        (selection, candidate) => {
          fc.pre(!selection.topicIds.some((id) => id.toLowerCase() === candidate.toLowerCase()));
          const before = structuredClone(selection);

          const result = addTopic(selection, candidate);

          expect(result.ok).toBe(true);
          expect(result.selection.topicIds).toEqual([...before.topicIds, candidate]);
          expect(result.selection.since).toBe(before.since);
          expect(result.selection.until).toBe(before.until);
          expect(result.selection.completedOnly).toBe(before.completedOnly);
          expect(selection).toEqual(before);
          expect(isSelectionValid(result.selection)).toBe(true);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("rejects a start date later than the end date with an end-date error and leaves the selection unchanged", () => {
    fc.assert(
      fc.property(
        validSelectionArb(topicIdsArb(0, MAX_FILTER_TOPICS)),
        dayArb,
        dayArb,
        (selection, d1, d2) => {
          fc.pre(d1 !== d2);
          const startDay = Math.max(d1, d2);
          const endDay = Math.min(d1, d2);
          const since = formatDay(startDay);
          const until = formatDay(endDay);
          const before = structuredClone(selection);

          const error = validateDateRange(since, until);
          expect(typeof error).toBe("string");
          expect((error as string).length).toBeGreaterThan(0);

          const result = setDates(selection, since, until);
          expect(result.ok).toBe(false);
          if (!result.ok) {
            expect(result.endDateError).toBe(error);
            expect(result.endDateError.length).toBeGreaterThan(0);
          }
          expect(result.selection).toEqual(before);
          expect(selection).toEqual(before);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("accepts every date pair that is in order or has an open end, applying exactly those dates", () => {
    fc.assert(
      fc.property(
        validSelectionArb(topicIdsArb(0, MAX_FILTER_TOPICS)),
        nullableDay,
        nullableDay,
        (selection, d1, d2) => {
          fc.pre(d1 === null || d2 === null || d1 <= d2);
          const since = d1 === null ? null : formatDay(d1);
          const until = d2 === null ? null : formatDay(d2);

          expect(validateDateRange(since, until)).toBeNull();
          const result = setDates(selection, since, until);

          expect(result.ok).toBe(true);
          expect(result.selection.since).toBe(since);
          expect(result.selection.until).toBe(until);
          expect(result.selection.topicIds).toEqual(selection.topicIds);
          expect(result.selection.completedOnly).toBe(selection.completedOnly);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("agrees with a numeric oracle for arbitrary date pairs (equal dates and open ends are valid)", () => {
    fc.assert(
      fc.property(
        selectionArb(topicIdsArb(0, 5)),
        nullableDay,
        nullableDay,
        (selection, d1, d2) => {
          const since = d1 === null ? null : formatDay(d1);
          const until = d2 === null ? null : formatDay(d2);
          const shouldReject = d1 !== null && d2 !== null && d1 > d2;

          const error = validateDateRange(since, until);
          const result = setDates(selection, since, until);

          expect(error !== null).toBe(shouldReject);
          expect(result.ok).toBe(!shouldReject);
          if (shouldReject) expect(result.selection).toEqual(selection);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });
});
