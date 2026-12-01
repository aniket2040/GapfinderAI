import fc from "fast-check";
import { describe, expect, it } from "vitest";
import { validateManualTopic } from "../../src/logic/validators/topicId";

// Feature: gapfinder-frontend, Property 11: Manual topic id validator matches the UUID-shape and length rules
// **Validates: Requirements 7.3**

const NUM_RUNS = 200;

/** Independent oracle: 8-4-4-4-12 hexadecimal groups, nothing else. */
const UUID_ORACLE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function expectedAccept(topicId: string, name: string): boolean {
  return UUID_ORACLE.test(topicId.trim()) && name.trim().length <= 255;
}

const hexChar = fc.constantFrom(..."0123456789abcdefABCDEF".split(""));
const hex = (n: number) => fc.array(hexChar, { minLength: n, maxLength: n }).map((c) => c.join(""));

const validUuid = fc
  .tuple(hex(8), hex(4), hex(4), hex(4), hex(12))
  .map((parts) => parts.join("-"));

const padding = fc.stringOf(fc.constantFrom(" ", "\t", "\n", "\r", "\u00a0", "\u2003"), { maxLength: 4 });

/** Near-valid ids: valid UUIDs with one mutation, wrong group sizes, non-hex chars, or noise. */
const topicIdArb = fc.oneof(
  validUuid,
  fc.tuple(padding, validUuid, padding).map(([a, u, b]) => `${a}${u}${b}`),
  // drop one character
  fc
    .tuple(validUuid, fc.nat(35))
    .map(([u, i]) => u.slice(0, i) + u.slice(i + 1)),
  // insert a character at a random position
  fc
    .tuple(validUuid, fc.nat(36), fc.string({ minLength: 1, maxLength: 1 }))
    .map(([u, i, ch]) => u.slice(0, i) + ch + u.slice(i)),
  // replace one character with a non-hex letter
  fc
    .tuple(validUuid, fc.nat(35), fc.constantFrom("g", "G", "z", "x", " ", "_"))
    .map(([u, i, ch]) => u.slice(0, i) + ch + u.slice(i + 1)),
  // hyphens removed or swapped for other separators
  validUuid.map((u) => u.replace(/-/g, "")),
  validUuid.map((u) => u.replace(/-/g, "_")),
  // braces / urn prefix
  validUuid.map((u) => `{${u}}`),
  validUuid.map((u) => `urn:uuid:${u}`),
  // wrong group sizes with only hex and hyphens
  fc
    .array(fc.array(hexChar, { minLength: 1, maxLength: 13 }).map((c) => c.join("")), { minLength: 1, maxLength: 6 })
    .map((groups) => groups.join("-")),
  fc.string(),
  fc.constant(""),
);

const nameArb = fc.oneof(
  fc.string({ maxLength: 40 }),
  // boundary lengths around 255, with optional surrounding whitespace
  fc
    .tuple(padding, fc.integer({ min: 250, max: 260 }), padding)
    .map(([a, n, b]) => `${a}${"n".repeat(n)}${b}`),
  // long strings of whitespace that trim to nothing
  fc.stringOf(fc.constantFrom(" ", "\t", "\n"), { minLength: 250, maxLength: 300 }),
  fc.string({ minLength: 200, maxLength: 300 }),
  fc.constant(""),
);

describe("Property 11: Manual topic id validator matches the UUID-shape and length rules", () => {
  it("accepts iff the trimmed id is an 8-4-4-4-12 hex UUID and the trimmed name is at most 255 characters", () => {
    fc.assert(
      fc.property(topicIdArb, nameArb, (topicId, name) => {
        const result = validateManualTopic(topicId, name);
        expect(result.ok).toBe(expectedAccept(topicId, name));
        if (result.ok) {
          expect(result.topicId).toBe(topicId.trim());
          expect(result.name).toBe(name.trim());
        } else {
          const idBad = !UUID_ORACLE.test(topicId.trim());
          const nameBad = name.trim().length > 255;
          expect(result.errors.topicId !== undefined).toBe(idBad);
          expect(result.errors.name !== undefined).toBe(nameBad);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("accepts a padded valid UUID with a 255-character name and rejects 256 characters", () => {
    const id = "123e4567-e89b-12d3-a456-426614174000";
    expect(validateManualTopic(`  ${id}\n`, ` ${"a".repeat(255)} `).ok).toBe(true);
    expect(validateManualTopic(id, "a".repeat(256)).ok).toBe(false);
    expect(validateManualTopic(id.slice(1), "").ok).toBe(false);
  });
});
