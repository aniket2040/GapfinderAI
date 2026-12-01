import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  findMalformedStudentIds,
  isWellFormedUuid,
  parseReferences,
} from "../../src/logic/enrollment/enrollmentParser";

// Feature: gapfinder-frontend, Property 29: Enrollment student-id references are validated as UUIDs
// **Validates: Requirements 15.12**

const NUM_RUNS = 300;

const HEX = "0123456789abcdefABCDEF";
const GROUP_LENGTHS = [8, 4, 4, 4, 12];

/** Independent oracle: five hyphen-separated hex groups of lengths 8-4-4-4-12. */
function isUuidOracle(value: string): boolean {
  const groups = value.split("-");
  if (groups.length !== GROUP_LENGTHS.length) return false;
  return groups.every(
    (group, i) => group.length === GROUP_LENGTHS[i] && [...group].every((ch) => HEX.includes(ch)),
  );
}

const hexChar = fc.constantFrom(...HEX.split(""));
const hexGroup = (length: number) =>
  fc.array(hexChar, { minLength: length, maxLength: length }).map((c) => c.join(""));

/** A well-formed UUID (mixed-case hex). */
const validUuid = fc
  .tuple(hexGroup(8), hexGroup(4), hexGroup(4), hexGroup(4), hexGroup(12))
  .map((groups) => groups.join("-"));

/** UUID-like strings with wrong group sizes, group counts, or non-hex characters. */
const nearMissUuid = fc.oneof(
  // wrong group lengths
  fc
    .tuple(...GROUP_LENGTHS.map((n) => fc.integer({ min: Math.max(0, n - 2), max: n + 2 })))
    .chain((lengths) =>
      fc.tuple(...lengths.map((n) => hexGroup(n))).map((groups) => groups.join("-")),
    ),
  // a non-hex character injected into a valid UUID
  fc
    .tuple(validUuid, fc.nat(35), fc.constantFrom("g", "G", "z", "x", "_", ".", "!", "é"))
    .map(([uuid, idx, bad]) => {
      const positions = [...uuid].map((ch, i) => (ch === "-" ? -1 : i)).filter((i) => i >= 0);
      const pos = positions[idx % positions.length];
      return uuid.slice(0, pos) + bad + uuid.slice(pos + 1);
    }),
  // hyphen dropped, extra hyphen added, or surrounding junk
  validUuid.map((uuid) => uuid.replace("-", "")),
  validUuid.map((uuid) => `${uuid}-0`),
  validUuid.map((uuid) => `{${uuid}}`),
  validUuid.map((uuid) => uuid.replace(/-/g, "")),
).filter((value) => !isUuidOracle(value));

/** Tokens without separators ("," or whitespace) and without "@": student-id references. */
const plainToken = fc
  .string({ minLength: 1, maxLength: 12 })
  .filter((s) => !/[,\s@]/.test(s));

const studentIdToken = fc.oneof(
  { weight: 3, arbitrary: validUuid },
  { weight: 3, arbitrary: nearMissUuid.filter((s) => !/[,\s@]/.test(s)) },
  { weight: 2, arbitrary: plainToken },
);

const emailToken = fc
  .tuple(hexGroup(4), hexGroup(3))
  .map(([local, domain]) => `${local}@${domain}.com`);

const referenceToken = fc.oneof(
  { weight: 4, arbitrary: studentIdToken },
  { weight: 1, arbitrary: emailToken },
  // "@" can appear anywhere, including inside a UUID-shaped token
  { weight: 1, arbitrary: validUuid.map((uuid) => `${uuid}@x`) },
);

const separator = fc.constantFrom(",", " ", ", ", "\n", "\t", " , ", ",,");

const referenceInput = fc
  .array(fc.tuple(referenceToken, separator), { maxLength: 15 })
  .map((pairs) => pairs.map(([token, sep]) => token + sep).join(""));

describe("Property 29: Enrollment student-id references are validated as UUIDs", () => {
  it("isWellFormedUuid is true iff the value is an 8-4-4-4-12 hex UUID (arbitrary strings)", () => {
    fc.assert(
      fc.property(fc.string({ maxLength: 40 }), (value) => {
        expect(isWellFormedUuid(value)).toBe(isUuidOracle(value));
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("accepts every generated well-formed UUID and rejects every near-miss", () => {
    fc.assert(
      fc.property(validUuid, (uuid) => {
        expect(isWellFormedUuid(uuid)).toBe(true);
      }),
      { numRuns: NUM_RUNS },
    );
    fc.assert(
      fc.property(nearMissUuid, (value) => {
        expect(isWellFormedUuid(value)).toBe(isUuidOracle(value));
        expect(isWellFormedUuid(value)).toBe(false);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("flags a student-id reference as malformed iff it is not a UUID; references with '@' are never flagged", () => {
    fc.assert(
      fc.property(referenceInput, (input) => {
        const references = parseReferences(input);
        const malformed = findMalformedStudentIds(references);

        const expected = references
          .filter((ref) => !ref.raw.includes("@") && !isUuidOracle(ref.raw))
          .map((ref) => ref.raw);
        expect(malformed).toEqual(expected);

        for (const ref of references) {
          const isStudentId = !ref.raw.includes("@");
          expect(ref.kind).toBe(isStudentId ? "studentId" : "email");
          expect(malformed.includes(ref.raw)).toBe(isStudentId && !isUuidOracle(ref.raw));
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("handles concrete examples", () => {
    const uuid = "123e4567-e89b-12d3-a456-426614174000";
    expect(isWellFormedUuid(uuid)).toBe(true);
    expect(isWellFormedUuid(uuid.toUpperCase())).toBe(true);
    expect(isWellFormedUuid("123e4567-e89b-12d3-a456-42661417400")).toBe(false);
    expect(isWellFormedUuid("123e4567e89b12d3a456426614174000")).toBe(false);
    expect(isWellFormedUuid(`${uuid}\n`)).toBe(false);
    expect(findMalformedStudentIds(parseReferences(`${uuid}, abc, a@b.com`))).toEqual(["abc"]);
  });
});
