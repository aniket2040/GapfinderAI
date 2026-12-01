import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { decode, isValidCalendarDate } from "../../src/logic/filters/filterCodec";

// Feature: gapfinder-frontend, Property 22: Filter decoding drops only the invalid parts of an address
// **Validates: Requirements 11.8, 11.9**

const NUM_RUNS = 200;

const DAY_MS = 86_400_000;
const MIN_DAY = Date.UTC(1990, 0, 1) / DAY_MS;
const MAX_DAY = Date.UTC(2100, 11, 31) / DAY_MS;

/** Day number (days since epoch) -> YYYY-MM-DD, formatted independently of the codec. */
function formatDay(day: number): string {
  return new Date(day * DAY_MS).toISOString().slice(0, 10);
}

const UUID_ORACLE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const DATE_SHAPE = /^\d{4}-\d{2}-\d{2}$/;

const pad = (n: number, width: number): string => String(n).padStart(width, "0");

// ---------------------------------------------------------------------------
// Generators for each filter key: absent, valid or invalid.
// ---------------------------------------------------------------------------

/** A token that is non-empty, comma-free, and not a UUID. */
const invalidTopicTokenArb = fc
  .oneof(
    fc.constantFrom(
      "not-a-uuid",
      "123",
      "abc-def",
      "00000000-0000-0000-0000-00000000000", // one hex digit short
      "00000000-0000-0000-0000-0000000000000", // one hex digit long
      "zzzzzzzz-zzzz-zzzz-zzzz-zzzzzzzzzzzz",
    ),
    fc.string({ minLength: 1, maxLength: 20 }),
  )
  .filter((s) => !s.includes(",") && s.trim() !== "" && !UUID_ORACLE.test(s.trim()));

type TopicToken = { valid: true; id: string } | { valid: false; text: string };

const topicTokenArb: fc.Arbitrary<TopicToken> = fc.oneof(
  { weight: 3, arbitrary: fc.uuid().map((id): TopicToken => ({ valid: true, id })) },
  { weight: 2, arbitrary: invalidTopicTokenArb.map((text): TopicToken => ({ valid: false, text })) },
);

/** Mixed token lists from 0 to 12 entries (valid and invalid interleaved). */
const smallTopicTokensArb = fc.array(topicTokenArb, { minLength: 0, maxLength: 12 });

/** 45-55 distinct valid ids (straddling the 50-id limit) with a few invalid tokens mixed in. */
const largeTopicTokensArb = fc
  .tuple(
    fc.uniqueArray(fc.uuid(), { minLength: 45, maxLength: 55, selector: (id) => id.toLowerCase() }),
    fc.array(invalidTopicTokenArb, { minLength: 0, maxLength: 3 }),
  )
  .map(([ids, bad]): TopicToken[] => [
    ...ids.map((id): TopicToken => ({ valid: true, id })),
    ...bad.map((text): TopicToken => ({ valid: false, text })),
  ]);

const topicTokensArb = fc.oneof({ weight: 3, arbitrary: smallTopicTokensArb }, { weight: 1, arbitrary: largeTopicTokensArb });

/** Strings that are not real calendar dates. */
const invalidDateArb = fc
  .oneof(
    fc.constantFrom(
      "2023-02-30",
      "2023-02-29", // not a leap year
      "2023-13-01",
      "2023-00-10",
      "2023-04-31",
      "0000-01-01",
      "2023-1-1",
      "23-01-01",
      "not-a-date",
      "2023/01/01",
      "2023-01-01T00:00:00Z",
    ),
    fc
      .record({
        year: fc.integer({ min: 1990, max: 2100 }),
        // February 30 or 31 never exists.
        day: fc.integer({ min: 30, max: 31 }),
      })
      .map(({ year, day }) => `${pad(year, 4)}-02-${pad(day, 2)}`),
    fc
      .record({
        year: fc.integer({ min: 1990, max: 2100 }),
        month: fc.integer({ min: 13, max: 99 }),
        day: fc.integer({ min: 1, max: 28 }),
      })
      .map(({ year, month, day }) => `${pad(year, 4)}-${pad(month, 2)}-${pad(day, 2)}`),
    fc.string({ minLength: 1, maxLength: 15 }),
  )
  .filter((s) => s.trim() !== "" && !(DATE_SHAPE.test(s.trim()) && isValidCalendarDate(s.trim())));

type DateInput = { kind: "absent" } | { kind: "valid"; day: number } | { kind: "invalid"; text: string };

const dateInputArb: fc.Arbitrary<DateInput> = fc.oneof(
  fc.constant<DateInput>({ kind: "absent" }),
  fc.integer({ min: MIN_DAY, max: MAX_DAY }).map((day): DateInput => ({ kind: "valid", day })),
  invalidDateArb.map((text): DateInput => ({ kind: "invalid", text })),
);

type CompletedInput = { kind: "absent" } | { kind: "bool"; value: boolean } | { kind: "invalid"; text: string };

const invalidBooleanArb = fc
  .oneof(
    fc.constantFrom("yes", "no", "1", "0", "TRUE", "False", "on", "null", "truee"),
    fc.string({ minLength: 1, maxLength: 10 }),
  )
  .filter((s) => s.trim() !== "" && s.trim() !== "true" && s.trim() !== "false");

const completedInputArb: fc.Arbitrary<CompletedInput> = fc.oneof(
  fc.constant<CompletedInput>({ kind: "absent" }),
  fc.boolean().map((value): CompletedInput => ({ kind: "bool", value })),
  invalidBooleanArb.map((text): CompletedInput => ({ kind: "invalid", text })),
);

const unknownParamsArb = fc.array(
  fc.tuple(
    fc.constantFrom("page", "sort", "tab", "utm_source", "x"),
    fc.string({ maxLength: 8 }),
  ),
  { maxLength: 3 },
);

// ---------------------------------------------------------------------------
// Address construction and the oracle (independent of the codec)
// ---------------------------------------------------------------------------

interface Scenario {
  tokens: TopicToken[];
  repeated: boolean;
  since: DateInput;
  until: DateInput;
  completed: CompletedInput;
  unknown: [string, string][];
}

const scenarioArb: fc.Arbitrary<Scenario> = fc.record({
  tokens: topicTokensArb,
  repeated: fc.boolean(),
  since: dateInputArb,
  until: dateInputArb,
  completed: completedInputArb,
  unknown: unknownParamsArb,
});

function buildParams(s: Scenario): URLSearchParams {
  const params = new URLSearchParams();
  const texts = s.tokens.map((t) => (t.valid ? t.id : t.text));
  if (texts.length > 0) {
    if (s.repeated) texts.forEach((t) => params.append("topic_ids", t));
    else params.append("topic_ids", texts.join(","));
  }
  if (s.since.kind === "valid") params.append("since", formatDay(s.since.day));
  if (s.since.kind === "invalid") params.append("since", s.since.text);
  if (s.until.kind === "valid") params.append("until", formatDay(s.until.day));
  if (s.until.kind === "invalid") params.append("until", s.until.text);
  if (s.completed.kind === "bool") params.append("completed_only", String(s.completed.value));
  if (s.completed.kind === "invalid") params.append("completed_only", s.completed.text);
  for (const [k, v] of s.unknown) params.append(k, v);
  return params;
}

function expected(s: Scenario) {
  const dropped = new Set<string>();

  // topic_ids
  const seen = new Set<string>();
  const validIds: string[] = [];
  let sawInvalid = false;
  for (const t of s.tokens) {
    if (!t.valid) {
      sawInvalid = true;
    } else if (!seen.has(t.id.toLowerCase())) {
      seen.add(t.id.toLowerCase());
      validIds.push(t.id);
    }
  }
  if (sawInvalid) dropped.add("topic_ids");
  let topicIds = validIds;
  if (validIds.length > 50) {
    topicIds = [];
    dropped.add("topic_ids");
  }

  // dates
  let since: string | null = null;
  let until: string | null = null;
  let sinceDay: number | null = null;
  let untilDay: number | null = null;
  if (s.since.kind === "valid") {
    since = formatDay(s.since.day);
    sinceDay = s.since.day;
  } else if (s.since.kind === "invalid") dropped.add("since");
  if (s.until.kind === "valid") {
    until = formatDay(s.until.day);
    untilDay = s.until.day;
  } else if (s.until.kind === "invalid") dropped.add("until");
  if (sinceDay !== null && untilDay !== null && sinceDay > untilDay) {
    until = null;
    dropped.add("until");
  }

  // completed_only
  let completedOnly = false;
  if (s.completed.kind === "bool") completedOnly = s.completed.value;
  else if (s.completed.kind === "invalid") dropped.add("completed_only");

  return { selection: { topicIds, since, until, completedOnly }, dropped: [...dropped].sort() };
}

describe("Property 22: filter decoding drops only the invalid parts of an address", () => {
  it("keeps every valid value, drops only the invalid parts, and lists exactly the dropped keys", () => {
    fc.assert(
      fc.property(scenarioArb, (scenario) => {
        const result = decode(buildParams(scenario));
        const want = expected(scenario);

        expect(result.selection).toEqual(want.selection);
        expect([...result.droppedKeys].sort()).toEqual(want.dropped);
        expect(new Set(result.droppedKeys).size).toBe(result.droppedKeys.length);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("never returns an invalid value in the selection", () => {
    fc.assert(
      fc.property(scenarioArb, (scenario) => {
        const { selection } = decode(buildParams(scenario));

        expect(selection.topicIds.length).toBeLessThanOrEqual(50);
        expect(selection.topicIds.every((id) => UUID_ORACLE.test(id))).toBe(true);
        expect(new Set(selection.topicIds.map((id) => id.toLowerCase())).size).toBe(selection.topicIds.length);
        for (const d of [selection.since, selection.until]) {
          expect(d === null || (DATE_SHAPE.test(d) && isValidCalendarDate(d))).toBe(true);
        }
        if (selection.since !== null && selection.until !== null) {
          expect(selection.since <= selection.until).toBe(true);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("reports no dropped keys when every value in the address is valid", () => {
    const validScenarioArb = scenarioArb.filter(
      (s) =>
        s.tokens.every((t) => t.valid) &&
        new Set(s.tokens.map((t) => (t.valid ? t.id.toLowerCase() : ""))).size <= 50 &&
        s.since.kind !== "invalid" &&
        s.until.kind !== "invalid" &&
        s.completed.kind !== "invalid" &&
        !(s.since.kind === "valid" && s.until.kind === "valid" && s.since.day > s.until.day),
    );
    fc.assert(
      fc.property(validScenarioArb, (scenario) => {
        const result = decode(buildParams(scenario));
        expect(result.droppedKeys).toEqual([]);
        expect(result.selection).toEqual(expected(scenario).selection);
      }),
      { numRuns: NUM_RUNS },
    );
  });
});
