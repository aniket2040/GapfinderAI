import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { FIELD_MESSAGE_SEPARATOR } from "../../src/logic/errors/errorMapping";
import { presentError } from "../../src/errors/presentError";

// Feature: gapfinder-frontend, Property 5: Field-error distribution partitions every validation error exactly once
// **Validates: Requirements 4.2**

const NUM_RUNS = 300;

/** Small pool so generated locations often hit a known field, plus free-form names. */
const POOL = ["title", "name", "email", "password", "body", "query", "items", "0", "1"];
const segmentArb = fc.oneof(
  { weight: 3, arbitrary: fc.constantFrom(...POOL) },
  { weight: 1, arbitrary: fc.stringMatching(/^[A-Za-z0-9]{1,6}$/) },
);

/** Dotted location such as `body.items.0.title` (one to four segments). */
const locationArb = fc
  .array(segmentArb, { minLength: 1, maxLength: 4 })
  .map((segments) => segments.join("."));

/** Messages never contain the join separator so per-field text can be split back apart. */
const messageArb = fc
  .string({ maxLength: 12 })
  .filter((m) => !m.includes(FIELD_MESSAGE_SEPARATOR));

/** Record keyed by unique location; duplicates of the same message are allowed. */
const fieldErrorsArb = fc
  .uniqueArray(fc.tuple(locationArb, fc.array(messageArb, { maxLength: 4 })), {
    selector: ([location]) => location,
    maxLength: 8,
  })
  .map((entries) => Object.fromEntries(entries) as Record<string, string[]>)
  .filter((errors) => Object.values(errors).some((messages) => messages.length > 0));

const knownFieldsArb = fc
  .tuple(fc.subarray(POOL), fc.array(fc.stringMatching(/^[A-Za-z0-9]{1,6}$/), { maxLength: 3 }))
  .map(([fromPool, extra]) => [...fromPool, ...extra]);

function lastSegment(location: string): string {
  const parts = location.split(".");
  return parts[parts.length - 1] as string;
}

function splitField(text: string): string[] {
  return text.split(FIELD_MESSAGE_SEPARATOR);
}

describe("Property 5: Field-error distribution partitions every validation error exactly once", () => {
  it("places each 422 message in exactly one of fieldErrors or unmatchedMessages", () => {
    fc.assert(
      fc.property(fieldErrorsArb, knownFieldsArb, (errors, knownFields) => {
        const presented = presentError(
          { status: 422, message: "Validation failed", fieldErrors: errors },
          { knownFields },
        );

        // Independent oracle built straight from the input, in input order.
        const known = new Set(knownFields);
        const expectedByField = new Map<string, string[]>();
        const expectedUnmatched: string[] = [];
        let inputCount = 0;
        for (const [location, messages] of Object.entries(errors)) {
          const field = lastSegment(location);
          for (const message of messages) {
            inputCount += 1;
            if (known.has(field)) {
              expectedByField.set(field, [...(expectedByField.get(field) ?? []), message]);
            } else {
              expectedUnmatched.push(message);
            }
          }
        }

        expect(presented.kind).toBe("field");

        // Unmatched list: exactly the messages whose last segment is not a known field.
        expect(presented.unmatchedMessages).toEqual(expectedUnmatched);

        // Field map: only known fields, each holding exactly its own messages (duplicates kept).
        expect(Object.keys(presented.fieldErrors).sort()).toEqual([...expectedByField.keys()].sort());
        for (const [field, expected] of expectedByField) {
          expect(splitField(presented.fieldErrors[field] as string)).toEqual(expected);
        }
        for (const field of Object.keys(presented.fieldErrors)) {
          expect(known.has(field)).toBe(true);
        }

        // Total messages shown equals the number of input errors.
        const shown =
          Object.values(presented.fieldErrors).reduce((sum, text) => sum + splitField(text).length, 0) +
          presented.unmatchedMessages.length;
        expect(shown).toBe(inputCount);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("sends every message to unmatchedMessages when no field is known", () => {
    fc.assert(
      fc.property(fieldErrorsArb, (errors) => {
        const presented = presentError(
          { status: 422, message: "Validation failed", fieldErrors: errors },
          { knownFields: [] },
        );
        const total = Object.values(errors).reduce((sum, messages) => sum + messages.length, 0);
        expect(presented.fieldErrors).toEqual({});
        expect(presented.unmatchedMessages).toHaveLength(total);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("matches on the last location segment only (example)", () => {
    const presented = presentError(
      { status: 422, message: "bad", fieldErrors: { "body.title": ["required"], "body.title.extra": ["nope"] } },
      { knownFields: ["title"] },
    );
    expect(presented.fieldErrors).toEqual({ title: "required" });
    expect(presented.unmatchedMessages).toEqual(["nope"]);
  });
});
