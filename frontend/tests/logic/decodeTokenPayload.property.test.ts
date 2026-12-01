import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  USER_ROLES,
  acceptSessionPayload,
  decodeTokenPayload,
} from "../../src/logic/jwt/decodeTokenPayload";

// Feature: gapfinder-frontend, Property 4: Token payload decoding is total and validates role
// **Validates: Requirements 2.2, 2.10, 3.10**

const NUM_RUNS = 200;

function b64url(text: string): string {
  return Buffer.from(text, "utf-8").toString("base64url");
}

function makeToken(payloadJson: string): string {
  return `${b64url('{"alg":"HS256","typ":"JWT"}')}.${b64url(payloadJson)}.signature`;
}

/** Strings that range from pure noise to near-valid JWT shapes. */
const arbitraryTokenString = fc.oneof(
  fc.string(),
  fc.fullUnicodeString(),
  // wrong segment counts
  fc.array(fc.string({ maxLength: 12 }), { maxLength: 6 }).map((parts) => parts.join(".")),
  // three segments with arbitrary (usually invalid) base64url / non-base64 middle
  fc
    .tuple(fc.string({ maxLength: 12 }), fc.string({ maxLength: 40 }), fc.string({ maxLength: 12 }))
    .map(([a, b, c]) => `${a}.${b}.${c}`),
  // valid base64url middle containing arbitrary (usually invalid) JSON text
  fc.string().map((text) => makeToken(text)),
  // valid base64url middle containing valid JSON of any shape (arrays, scalars, objects)
  fc.jsonValue().map((value) => makeToken(JSON.stringify(value))),
  // valid base64 middle of non-UTF-8 bytes
  fc
    .uint8Array({ minLength: 1, maxLength: 24 })
    .map((bytes) => `h.${Buffer.from(bytes).toString("base64url")}.s`),
);

const validRole = fc.constantFrom(...USER_ROLES);
const invalidRole = fc.oneof(
  fc.string().filter((s) => !(USER_ROLES as readonly string[]).includes(s)),
  fc.constantFrom("Student", "TEACHER", "Admin", "", " student", "superuser", "guest"),
);

type Field = { present: boolean; value?: unknown };

const subField: fc.Arbitrary<Field> = fc.oneof(
  fc.constant<Field>({ present: false }),
  fc.string().map<Field>((value) => ({ present: true, value })),
  fc.oneof(fc.integer(), fc.boolean(), fc.constant(null), fc.array(fc.string(), { maxLength: 2 }), fc.dictionary(fc.string(), fc.string(), { maxKeys: 2 })).map<Field>((value) => ({
    present: true,
    value,
  })),
);

const roleField: fc.Arbitrary<Field> = fc.oneof(
  fc.constant<Field>({ present: false }),
  validRole.map<Field>((value) => ({ present: true, value })),
  invalidRole.map<Field>((value) => ({ present: true, value })),
  fc.oneof(fc.integer(), fc.boolean(), fc.constant(null), fc.array(fc.string(), { maxLength: 2 })).map<Field>((value) => ({
    present: true,
    value,
  })),
);

const extraClaims = fc.dictionary(
  fc.string({ maxLength: 8 }).filter((k) => k !== "sub" && k !== "role" && k !== "__proto__"),
  fc.jsonValue(),
  { maxKeys: 4 },
);

describe("Feature: gapfinder-frontend, Property 4: Token payload decoding is total and validates role", () => {
  it("never throws and returns null or an object with a sub string for arbitrary strings", () => {
    fc.assert(
      fc.property(arbitraryTokenString, (token) => {
        const result = decodeTokenPayload(token);
        if (result !== null) {
          expect(typeof result).toBe("object");
          expect(typeof result.sub).toBe("string");
        }
        // The acceptance check is total over whatever decoding returned.
        const accepted = acceptSessionPayload(result);
        if (accepted !== null) {
          expect(result).not.toBeNull();
          expect(accepted.id).toBe(result!.sub);
          expect(USER_ROLES).toContain(accepted.role);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("accepts a well-formed JWT iff sub is present and role is student, teacher or admin", () => {
    fc.assert(
      fc.property(subField, roleField, extraClaims, (sub, role, extras) => {
        const claims: Record<string, unknown> = { ...extras };
        if (sub.present) claims.sub = sub.value;
        if (role.present) claims.role = role.value;

        const decoded = decodeTokenPayload(makeToken(JSON.stringify(claims)));
        const accepted = acceptSessionPayload(decoded);

        // "sub present" means a non-empty string subject.
        const subPresent = typeof sub.value === "string" && sub.value !== "" && sub.present;
        const roleValid =
          role.present &&
          typeof role.value === "string" &&
          (USER_ROLES as readonly string[]).includes(role.value);

        // Decoding itself only depends on sub being a string.
        if (sub.present && typeof sub.value === "string") {
          expect(decoded).not.toBeNull();
          expect(decoded!.sub).toBe(sub.value);
        } else {
          expect(decoded).toBeNull();
        }

        if (subPresent && roleValid) {
          expect(accepted).toEqual({ id: sub.value, role: role.value });
        } else {
          expect(accepted).toBeNull();
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("rejects a null payload", () => {
    expect(acceptSessionPayload(null)).toBeNull();
  });
});
