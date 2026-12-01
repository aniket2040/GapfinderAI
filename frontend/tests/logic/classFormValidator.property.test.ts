import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { validateClassForm } from "../../src/logic/validators/classForm";

// Feature: gapfinder-frontend, Property 27: Class name and description validator matches the stated length rules
// **Validates: Requirements 15.5, 15.10**

const NUM_RUNS = 200;

/** Independent oracle for the stated rules: name 1..200 after trim, description <= 2000 when present. */
function nameOk(name: string): boolean {
  const n = name.trim().length;
  return n >= 1 && n <= 200;
}
function descriptionOk(description: string | null | undefined): boolean {
  return (description ?? "").length <= 2000;
}

const padding = fc.stringOf(fc.constantFrom(" ", "\t", "\n", "\r", "\u00a0", "\u2003"), { maxLength: 4 });

const nameArb = fc.oneof(
  fc.string({ maxLength: 40 }),
  fc.constant(""),
  // boundary lengths around 1 and 200, with optional surrounding whitespace
  fc
    .tuple(padding, fc.integer({ min: 198, max: 203 }), padding)
    .map(([a, n, b]) => `${a}${"n".repeat(n)}${b}`),
  // whitespace-only strings that trim to nothing, including long ones
  fc.stringOf(fc.constantFrom(" ", "\t", "\n"), { maxLength: 250 }),
  fc.tuple(padding, fc.constantFrom("a", "Z", "1"), padding).map(([a, c, b]) => `${a}${c}${b}`),
  fc.string({ minLength: 150, maxLength: 260 }),
);

const descriptionArb = fc.oneof(
  fc.string({ maxLength: 40 }),
  fc.constant(""),
  fc.constant(undefined),
  fc.constant(null),
  // boundary lengths around 2000
  fc.integer({ min: 1998, max: 2003 }).map((n) => "d".repeat(n)),
  // leading/trailing whitespace counts toward the description length
  fc
    .tuple(fc.integer({ min: 1996, max: 2000 }), fc.integer({ min: 0, max: 5 }))
    .map(([n, pad]) => " ".repeat(pad) + "d".repeat(n)),
  fc.string({ minLength: 1900, maxLength: 2100 }),
);

describe("Property 27: Class name and description validator matches the stated length rules", () => {
  it("accepts iff the trimmed name is 1 to 200 characters and the description is at most 2000 characters", () => {
    fc.assert(
      fc.property(nameArb, descriptionArb, (name, description) => {
        const result = validateClassForm(name, description);
        const nOk = nameOk(name);
        const dOk = descriptionOk(description);
        expect(result.ok).toBe(nOk && dOk);
        if (result.ok) {
          expect(result.name).toBe(name.trim());
          expect(result.description).toBe(description ?? "");
        } else {
          expect(result.errors.name !== undefined).toBe(!nOk);
          expect(result.errors.description !== undefined).toBe(!dOk);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("applies the boundary lengths exactly", () => {
    expect(validateClassForm("a").ok).toBe(true);
    expect(validateClassForm("   ").ok).toBe(false);
    expect(validateClassForm("").ok).toBe(false);
    expect(validateClassForm(` ${"a".repeat(200)} `).ok).toBe(true);
    expect(validateClassForm("a".repeat(201)).ok).toBe(false);
    expect(validateClassForm("a", "d".repeat(2000)).ok).toBe(true);
    expect(validateClassForm("a", "d".repeat(2001)).ok).toBe(false);
    expect(validateClassForm("a", undefined).ok).toBe(true);
    expect(validateClassForm("a", null).ok).toBe(true);
  });
});
