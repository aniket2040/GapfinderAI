import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { toRequestParams, type FilterSelection } from "../../src/logic/filters/filterCodec";

// Feature: gapfinder-frontend, Property 21: Filter-to-request-params construction is correct for every valid selection
// **Validates: Requirements 11.5**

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

/** Independent oracle: local-time boundaries of a YYYY-MM-DD date. */
function localBoundary(date: string, end: boolean): string {
  const [y, m, d] = date.split("-").map(Number);
  return end
    ? new Date(y, m - 1, d, 23, 59, 59, 999).toISOString()
    : new Date(y, m - 1, d, 0, 0, 0, 0).toISOString();
}

describe("Property 21: Filter-to-request-params construction is correct for every valid selection", () => {
  it("maps dates to start/end of day, omits empty fields, and always carries completed_only", () => {
    fc.assert(
      fc.property(selectionArb, (selection) => {
        const params = toRequestParams(selection);

        // completed_only is always present and equals the toggle.
        expect("completed_only" in params).toBe(true);
        expect(params.completed_only).toBe(selection.completedOnly);

        // since = start of the start date; omitted when empty.
        if (selection.since === null) {
          expect("since" in params).toBe(false);
        } else {
          expect(params.since).toBe(localBoundary(selection.since, false));
        }

        // until = end of the end date; omitted when empty.
        if (selection.until === null) {
          expect("until" in params).toBe(false);
        } else {
          expect(params.until).toBe(localBoundary(selection.until, true));
        }

        // topic_ids carries exactly the selected ids; omitted when none.
        if (selection.topicIds.length === 0) {
          expect("topic_ids" in params).toBe(false);
        } else {
          expect(params.topic_ids).toEqual([...selection.topicIds]);
        }

        // The window is never inverted when both ends are present.
        if (params.since !== undefined && params.until !== undefined) {
          expect(params.since <= params.until).toBe(true);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("omits since, until and topic_ids for the empty selection", () => {
    const params = toRequestParams({ topicIds: [], since: null, until: null, completedOnly: false });
    expect(params).toEqual({ completed_only: false });
  });

  it("uses the same date for start and end of a single-day range", () => {
    const params = toRequestParams({ topicIds: [], since: "2024-02-29", until: "2024-02-29", completedOnly: true });
    expect(params.since).toBe(new Date(2024, 1, 29, 0, 0, 0, 0).toISOString());
    expect(params.until).toBe(new Date(2024, 1, 29, 23, 59, 59, 999).toISOString());
    expect(params.completed_only).toBe(true);
  });
});
