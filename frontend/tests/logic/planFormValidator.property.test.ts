import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { validatePlanForm, validateReplanForm } from "../../src/logic/validators/planForm";

// Feature: gapfinder-frontend, Property 24: Plan form validator matches the stated ranges and date rule
// **Validates: Requirements 12.2, 12.10, 12.12**

const NUM_RUNS = 200;

type Raw = string | number | null | undefined;

/** Independent oracle: is the raw value a set whole number, and what is it? */
function interpret(raw: Raw): { set: false } | { set: true; whole: boolean; value: number } {
  if (raw === null || raw === undefined) return { set: false };
  if (typeof raw === "number") return { set: true, whole: Number.isInteger(raw), value: raw };
  const t = raw.trim();
  if (t === "") return { set: false };
  if (/^[0-9]+$/.test(t)) return { set: true, whole: true, value: Number(t) };
  return { set: true, whole: false, value: NaN };
}

function numberOk(raw: Raw, min: number, max: number, required: boolean): boolean {
  const r = interpret(raw);
  if (!r.set) return !required;
  return r.whole && r.value >= min && r.value <= max;
}

function datesOk(exam: string | null | undefined, start: string | null | undefined): boolean {
  const e = (exam ?? "").trim();
  const s = (start ?? "").trim();
  if (e === "" || s === "") return true;
  return Date.parse(e + "T00:00:00Z") >= Date.parse(s + "T00:00:00Z");
}

const pad = fc.constantFrom("", "", " ", "\t");

/** Numeric raw values concentrated around the range boundaries plus malformed input. */
const rawNumber = (min: number, max: number): fc.Arbitrary<Raw> => {
  const edges = [min - 1, min, min + 1, max - 1, max, max + 1, 0, -1, 1440, 1441, 100000, 100001];
  const boundaryInt = fc.oneof(
    fc.constantFrom(...edges),
    fc.integer({ min: -5, max: 100_005 }),
  );
  return fc.oneof(
    fc.constantFrom<Raw>(null, undefined, "", "   "),
    boundaryInt,
    fc.tuple(pad, boundaryInt, pad).map(([a, n, b]) => `${a}${n}${b}`),
    fc.double({ noNaN: true, min: -10, max: 100_010 }).map((d) => (Number.isInteger(d) ? d + 0.5 : d)),
    fc.integer({ min: 0, max: 2000 }).map((n) => `${n}.5`),
    fc.constantFrom("abc", "1e3", "+5", "-5", "0x10", "12a", "1 2", "NaN", "Infinity", "--"),
    fc.string({ maxLength: 6 }),
  );
};

const day = fc.integer({ min: 0, max: 400 }).map((n) =>
  new Date(Date.UTC(2025, 0, 1 + n)).toISOString().slice(0, 10),
);
const rawDate: fc.Arbitrary<string | null | undefined> = fc.oneof(
  fc.constantFrom<string | null | undefined>(null, undefined, ""),
  day,
  day,
  day,
);

describe("Property 24: plan form validator matches the stated ranges and date rule", () => {
  it("validatePlanForm accepts iff total 1..100000 (required), daily 1..1440 (optional), exam >= start", () => {
    fc.assert(
      fc.property(
        rawNumber(1, 100_000),
        rawNumber(1, 1440),
        rawDate,
        rawDate,
        (totalMinutes, dailyMinutes, examDate, startDate) => {
          const totalOk = numberOk(totalMinutes, 1, 100_000, true);
          const dailyOk = numberOk(dailyMinutes, 1, 1440, false);
          const dateOk = datesOk(examDate, startDate);

          const result = validatePlanForm({ totalMinutes, dailyMinutes, examDate, startDate });

          expect(result.valid).toBe(totalOk && dailyOk && dateOk);
          expect("totalMinutes" in result.errors).toBe(!totalOk);
          expect("dailyMinutes" in result.errors).toBe(!dailyOk);
          expect("examDate" in result.errors).toBe(!dateOk);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("validateReplanForm accepts iff remaining 0..100000 (optional), daily 1..1440 (optional), exam >= start", () => {
    fc.assert(
      fc.property(
        rawNumber(0, 100_000),
        rawNumber(1, 1440),
        rawDate,
        rawDate,
        (remainingMinutes, dailyMinutes, examDate, startDate) => {
          const remainingOk = numberOk(remainingMinutes, 0, 100_000, false);
          const dailyOk = numberOk(dailyMinutes, 1, 1440, false);
          const dateOk = datesOk(examDate, startDate);

          const result = validateReplanForm({ remainingMinutes, dailyMinutes, examDate, startDate });

          expect(result.valid).toBe(remainingOk && dailyOk && dateOk);
          expect("remainingMinutes" in result.errors).toBe(!remainingOk);
          expect("dailyMinutes" in result.errors).toBe(!dailyOk);
          expect("examDate" in result.errors).toBe(!dateOk);
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("shared fields agree between the plan form and the re-plan form", () => {
    fc.assert(
      fc.property(rawNumber(1, 1440), rawDate, rawDate, (dailyMinutes, examDate, startDate) => {
        const plan = validatePlanForm({ totalMinutes: 60, dailyMinutes, examDate, startDate });
        const replan = validateReplanForm({ dailyMinutes, examDate, startDate });
        expect(replan.valid).toBe(plan.valid);
        expect(replan.errors.dailyMinutes).toBe(plan.errors.dailyMinutes);
        expect(replan.errors.examDate).toBe(plan.errors.examDate);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("matches the boundary examples", () => {
    expect(validatePlanForm({ totalMinutes: "" }).valid).toBe(false);
    expect(validatePlanForm({ totalMinutes: 0 }).valid).toBe(false);
    expect(validatePlanForm({ totalMinutes: 1 }).valid).toBe(true);
    expect(validatePlanForm({ totalMinutes: 100000 }).valid).toBe(true);
    expect(validatePlanForm({ totalMinutes: 100001 }).valid).toBe(false);
    expect(validatePlanForm({ totalMinutes: 60, dailyMinutes: 1440 }).valid).toBe(true);
    expect(validatePlanForm({ totalMinutes: 60, dailyMinutes: 1441 }).valid).toBe(false);
    expect(validatePlanForm({ totalMinutes: 60, dailyMinutes: 0 }).valid).toBe(false);
    expect(
      validatePlanForm({ totalMinutes: 60, examDate: "2025-03-01", startDate: "2025-03-01" }).valid,
    ).toBe(true);
    expect(
      validatePlanForm({ totalMinutes: 60, examDate: "2025-02-28", startDate: "2025-03-01" }).valid,
    ).toBe(false);
    expect(validateReplanForm({}).valid).toBe(true);
    expect(validateReplanForm({ remainingMinutes: 0 }).valid).toBe(true);
    expect(validateReplanForm({ remainingMinutes: 100001 }).valid).toBe(false);
  });
});
