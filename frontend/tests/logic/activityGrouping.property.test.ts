import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { groupActivities, UNSCHEDULED_LABEL } from "../../src/logic/plans/groupActivities";

// Feature: gapfinder-frontend, Property 25: Activity grouping is date-ordered with unscheduled last
// **Validates: Requirements 12.7**

const NUM_RUNS = 200;

interface TestActivity {
  id: number;
  scheduled_date?: string | null;
}

/** ISO calendar dates from a small pool so that several activities share a date. */
const isoDate = fc
  .record({
    year: fc.integer({ min: 2024, max: 2026 }),
    month: fc.integer({ min: 1, max: 12 }),
    day: fc.integer({ min: 1, max: 28 }),
  })
  .map(
    ({ year, month, day }) =>
      `${year}-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`,
  );

/** Scheduled date, or one of the "no date" forms: null, undefined, empty string. */
const maybeDate = fc.oneof(
  { weight: 3, arbitrary: isoDate },
  { weight: 1, arbitrary: fc.constantFrom<string | null | undefined>(null, undefined, "") },
);

/** Activities with unique `id`s (so identity checks are unambiguous). */
const activities: fc.Arbitrary<TestActivity[]> = fc
  .array(maybeDate, { maxLength: 40 })
  .map((dates) =>
    dates.map((scheduled_date, id) => {
      const a: TestActivity = { id };
      if (scheduled_date !== undefined) a.scheduled_date = scheduled_date;
      return a;
    }),
  );

const hasDate = (a: TestActivity): boolean =>
  typeof a.scheduled_date === "string" && a.scheduled_date !== "";

describe("Property 25: Activity grouping is date-ordered with unscheduled last", () => {
  it("groups ascend by date, Unscheduled is one trailing group, and the output is a permutation of the input", () => {
    fc.assert(
      fc.property(activities, (input) => {
        const snapshot = input.slice();
        const groups = groupActivities(input);

        expect(input).toEqual(snapshot); // input untouched

        const scheduledGroups = groups.filter((g) => g.date !== null);
        const unscheduledGroups = groups.filter((g) => g.date === null);

        // Scheduled groups come first, in strictly ascending date order (one group per date).
        expect(groups.slice(0, scheduledGroups.length)).toEqual(scheduledGroups);
        for (let i = 1; i < scheduledGroups.length; i++) {
          expect((scheduledGroups[i - 1].date as string) < (scheduledGroups[i].date as string)).toBe(true);
        }

        // Every activity in a scheduled group carries that group's date.
        for (const g of scheduledGroups) {
          expect(g.activities.length).toBeGreaterThan(0);
          for (const a of g.activities) expect(a.scheduled_date).toBe(g.date);
        }

        // Exactly one Unscheduled group iff some activity has no date; it is last and holds all of them.
        const undated = input.filter((a) => !hasDate(a));
        if (undated.length === 0) {
          expect(unscheduledGroups).toHaveLength(0);
        } else {
          expect(unscheduledGroups).toHaveLength(1);
          const last = groups[groups.length - 1];
          expect(last.date).toBeNull();
          expect(last.label).toBe(UNSCHEDULED_LABEL);
          expect(last.activities.map((a) => a.id).sort((x, y) => x - y)).toEqual(
            undated.map((a) => a.id).sort((x, y) => x - y),
          );
        }

        // Permutation: every input activity appears exactly once across all groups.
        const flattened = groups.flatMap((g) => g.activities);
        expect(flattened).toHaveLength(input.length);
        expect(new Set(flattened).size).toBe(input.length);
        for (const a of input) expect(flattened.includes(a)).toBe(true);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("puts undated activities in a trailing Unscheduled group after ascending dates (example)", () => {
    const input: TestActivity[] = [
      { id: 0, scheduled_date: null },
      { id: 1, scheduled_date: "2025-03-02" },
      { id: 2 },
      { id: 3, scheduled_date: "2025-03-01" },
      { id: 4, scheduled_date: "2025-03-02" },
    ];
    const groups = groupActivities(input);
    expect(groups.map((g) => g.date)).toEqual(["2025-03-01", "2025-03-02", null]);
    expect(groups[2].label).toBe("Unscheduled");
    expect(groups.map((g) => g.activities.map((a) => a.id))).toEqual([[3], [1, 4], [0, 2]]);
  });

  it("returns no groups for an empty list", () => {
    expect(groupActivities([])).toEqual([]);
  });
});
