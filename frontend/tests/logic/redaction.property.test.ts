import fc from "fast-check";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "@gapfinder/api-client";
import { REDACTION_PLACEHOLDER, isSensitiveKey, redact } from "../../src/stores/redactor";
import { SafeLogger, type LogLevel } from "../../src/stores/safeLogger";

// Feature: gapfinder-frontend, Property 33: Redaction removes every token and password value before logging
// **Validates: Requirements 18.6**

const NUM_RUNS = 200;
const LEVELS: LogLevel[] = ["debug", "info", "log", "warn", "error"];

const ALNUM = [..."abcdefghijklmnopqrstuvwxyz0123456789"];
const PRINTABLE = [...Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i))];

/** Lowercase words and digits. Cannot contain "_", so it never overlaps a secret prefix. */
const safeText = fc.stringOf(fc.constantFrom(...ALNUM, " "), { maxLength: 12 });

/** Object keys that are neither sensitive nor contain a secret. */
const safeKey = fc
  .stringOf(fc.constantFrom(...ALNUM), { minLength: 1, maxLength: 8 })
  .map((s) => `k${s}`)
  .filter((k) => !isSensitiveKey(k));

interface Secrets {
  access: string;
  refresh: string;
  password: string;
}

const secretsArb: fc.Arbitrary<Secrets> = fc.record({
  access: fc.stringOf(fc.constantFrom(...ALNUM), { minLength: 6, maxLength: 30 }).map((s) => `acc_${s}`),
  refresh: fc.stringOf(fc.constantFrom(...ALNUM), { minLength: 6, maxLength: 30 }).map((s) => `ref_${s}`),
  // Passwords may contain any printable character, including regular expression syntax.
  password: fc.stringOf(fc.constantFrom(...PRINTABLE), { minLength: 4, maxLength: 24 }).map((s) => `pw_${s}`),
});

function secretList(s: Secrets): string[] {
  return [s.access, s.refresh, s.password];
}

/** A leaf is a sequence of safe text and secret segments; the expected value has placeholders. */
interface Leaf {
  raw: string;
  expected: string;
}

function leafArb(s: Secrets): fc.Arbitrary<Leaf> {
  const secrets = secretList(s);
  const segment = fc.oneof(
    safeText.map((t) => ({ raw: t, expected: t })),
    fc.constantFrom(...secrets).map((v) => ({ raw: v, expected: REDACTION_PLACEHOLDER })),
  );
  return fc.array(segment, { minLength: 1, maxLength: 4 }).map((segs) => ({
    raw: segs.map((x) => x.raw).join(""),
    expected: segs.map((x) => x.expected).join(""),
  }));
}

interface Tree {
  raw: unknown;
  expected: unknown;
}

function treeArb(s: Secrets): fc.Arbitrary<Tree> {
  const scalar: fc.Arbitrary<Tree> = fc.oneof(
    leafArb(s),
    fc.integer().map((n): Tree => ({ raw: n, expected: n })),
    fc.boolean().map((b): Tree => ({ raw: b, expected: b })),
    fc.constant<Tree>({ raw: null, expected: null }),
  );
  return fc.letrec<{ tree: Tree }>((tie) => ({
    tree: fc.oneof(
      { depthSize: "small", withCrossShrink: true },
      scalar,
      fc.array(tie("tree"), { maxLength: 4 }).map((items) => ({
        raw: items.map((i) => i.raw),
        expected: items.map((i) => i.expected),
      })),
      fc.array(fc.tuple(safeKey, tie("tree")), { maxLength: 4 }).map((entries) => ({
        raw: Object.fromEntries(entries.map(([k, v]) => [k, v.raw])),
        expected: Object.fromEntries(entries.map(([k, v]) => [k, v.expected])),
      })),
    ),
  })).tree;
}

/** Every string in the value, keys included. */
function collectStrings(value: unknown, out: string[] = []): string[] {
  if (typeof value === "string") out.push(value);
  else if (Array.isArray(value)) value.forEach((v) => collectStrings(v, out));
  else if (value !== null && typeof value === "object") {
    for (const [k, v] of Object.entries(value)) {
      out.push(k);
      collectStrings(v, out);
    }
  }
  return out;
}

function expectNoSecret(value: unknown, secrets: string[]): void {
  const strings = collectStrings(value);
  for (const secret of secrets) {
    for (const text of strings) expect(text.includes(secret)).toBe(false);
  }
}

const treeWithSecrets = secretsArb.chain((s) => treeArb(s).map((tree) => ({ s, tree })));

afterEach(() => {
  vi.restoreAllMocks();
  SafeLogger.unregisterSecret();
});

describe("Property 33: Redaction removes every token and password value before logging", () => {
  it("replaces every secret at any depth with the placeholder and keeps everything else", () => {
    fc.assert(
      fc.property(treeWithSecrets, ({ s, tree }) => {
        const out = redact(tree.raw, secretList(s));
        expect(out).toEqual(tree.expected);
        expectNoSecret(out, secretList(s));
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("removes secrets from keys and does not mutate the input", () => {
    fc.assert(
      fc.property(secretsArb, safeText, (s, text) => {
        const input = { [`x${s.access}`]: [{ note: `${text}${s.refresh}` }] };
        const before = JSON.stringify(input);
        const out = redact(input, secretList(s));
        expectNoSecret(out, secretList(s));
        expect(JSON.stringify(input)).toBe(before);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("replaces values under sensitive keys even when the secret is not registered", () => {
    fc.assert(
      fc.property(secretsArb, safeKey, (s, key) => {
        const body = {
          password: s.password,
          access_token: s.access,
          refresh_token: s.refresh,
          nested: { items: [{ Authorization: `Bearer ${s.access}`, [key]: "visible" }] },
        };
        const out = redact(body) as typeof body;
        expect(out.password).toBe(REDACTION_PLACEHOLDER);
        expect(out.access_token).toBe(REDACTION_PLACEHOLDER);
        expect(out.refresh_token).toBe(REDACTION_PLACEHOLDER);
        expect(out.nested.items[0]?.Authorization).toBe(REDACTION_PLACEHOLDER);
        expect(out.nested.items[0]?.[key as "Authorization"]).toBe("visible");
        expectNoSecret(out, secretList(s));
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("removes secrets from ApiError objects (message, stack, detail, fieldErrors)", () => {
    fc.assert(
      fc.property(secretsArb, fc.integer({ min: 0, max: 599 }), (s, status) => {
        const error = new ApiError({
          message: `Request failed for ${s.access}`,
          status,
          code: "SOME_CODE",
          detail: { body: { password: s.password, note: `retry with ${s.refresh}` } },
          fieldErrors: { "body.password": [`bad ${s.password}`] },
        });
        const out = redact(error, secretList(s));
        expectNoSecret(out, secretList(s));
        expect((out as { status: number }).status).toBe(status);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("SafeLogger never writes a secret from request bodies, response bodies or ApiError objects to the console", () => {
    fc.assert(
      fc.property(
        treeWithSecrets,
        fc.constantFrom(...LEVELS),
        fc.integer({ min: 0, max: 599 }),
        ({ s, tree }, level, status) => {
          const spies = LEVELS.map((l) => vi.spyOn(console, l).mockImplementation(() => undefined));
          try {
            SafeLogger.unregisterSecret();
            for (const secret of secretList(s)) SafeLogger.registerSecret(secret);

            const requestBody = { email: "a@b.c", password: s.password, data: tree.raw };
            const responseBody = { access_token: s.access, refresh_token: s.refresh, data: tree.raw };
            const apiError = new ApiError({
              message: `failed ${s.access}`,
              status,
              detail: { echoed: s.password, other: `${s.refresh}` },
            });
            SafeLogger[level]("request", requestBody, "response", responseBody, apiError, `raw ${s.access}`);

            const calls = spies.flatMap((spy) => spy.mock.calls);
            expect(calls.length).toBe(1);
            for (const call of calls) expectNoSecret(call, secretList(s));
          } finally {
            spies.forEach((spy) => spy.mockRestore());
            SafeLogger.unregisterSecret();
          }
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });
});
