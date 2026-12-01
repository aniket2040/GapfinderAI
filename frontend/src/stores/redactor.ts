/**
 * Redaction of access tokens, refresh tokens and passwords (Req 18.6).
 *
 * `redact` returns a deep copy of any value in which
 *  - the value under every sensitive key (token, password, authorization, ...) is replaced
 *    by `REDACTION_PLACEHOLDER`,
 *  - every occurrence of a known secret string (in values and keys) is replaced by the
 *    placeholder, and
 *  - strings shaped like a JWT are replaced by the placeholder.
 *
 * `Error` instances (including `ApiError`) are converted to plain objects so their
 * message, stack and extra fields are redacted too. The input is never mutated.
 * The module is pure: it performs no I/O and holds no state.
 */

export const REDACTION_PLACEHOLDER = "[REDACTED]";

/** Keys whose value is always replaced, regardless of its content. */
const SENSITIVE_KEY = /token|password|passwd|authorization/i;

/** Three dot-separated base64url segments, the first being a JWT header (`{"...`). */
const JWT_LIKE = /\beyJ[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*/g;

const MAX_DEPTH = 50;

export function isSensitiveKey(key: string): boolean {
  return SENSITIVE_KEY.test(key);
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Builds one pass matcher so a secret can never match inside an earlier placeholder. */
function buildMatcher(secrets: readonly string[]): RegExp | null {
  const unique = Array.from(new Set(secrets.filter((s) => typeof s === "string" && s.length > 0)));
  if (unique.length === 0) return null;
  unique.sort((a, b) => b.length - a.length);
  return new RegExp(unique.map(escapeRegExp).join("|"), "g");
}

function redactString(text: string, matcher: RegExp | null): string {
  let out = text;
  if (matcher) {
    matcher.lastIndex = 0;
    out = out.replace(matcher, REDACTION_PLACEHOLDER);
  }
  if (out.includes("eyJ")) {
    out = out.replace(JWT_LIKE, REDACTION_PLACEHOLDER);
  }
  return out;
}

function walk(value: unknown, matcher: RegExp | null, seen: WeakMap<object, unknown>, depth: number): unknown {
  if (typeof value === "string") return redactString(value, matcher);
  if (value === null || typeof value !== "object") {
    if (typeof value === "function") return "[Function]";
    if (typeof value === "bigint") return value.toString();
    if (typeof value === "symbol") return redactString(value.toString(), matcher);
    return value;
  }
  if (seen.has(value)) return seen.get(value);
  if (depth >= MAX_DEPTH) return "[Truncated]";

  if (Array.isArray(value)) {
    const out: unknown[] = [];
    seen.set(value, out);
    for (const item of value) out.push(walk(item, matcher, seen, depth + 1));
    return out;
  }

  if (value instanceof Date) return new Date(value.getTime());

  if (value instanceof Map) {
    const out: Record<string, unknown> = {};
    seen.set(value, out);
    for (const [k, v] of value.entries()) assign(out, String(k), v, matcher, seen, depth);
    return out;
  }

  if (value instanceof Set) {
    const out: unknown[] = [];
    seen.set(value, out);
    for (const item of value.values()) out.push(walk(item, matcher, seen, depth + 1));
    return out;
  }

  if (typeof Headers !== "undefined" && value instanceof Headers) {
    const out: Record<string, unknown> = {};
    seen.set(value, out);
    value.forEach((v, k) => assign(out, k, v, matcher, seen, depth));
    return out;
  }

  if (typeof URLSearchParams !== "undefined" && value instanceof URLSearchParams) {
    const out: Record<string, unknown> = {};
    seen.set(value, out);
    value.forEach((v, k) => assign(out, k, v, matcher, seen, depth));
    return out;
  }

  if (typeof FormData !== "undefined" && value instanceof FormData) {
    const out: Record<string, unknown> = {};
    seen.set(value, out);
    value.forEach((v, k) => assign(out, k, typeof v === "string" ? v : "[File]", matcher, seen, depth));
    return out;
  }

  if (typeof Blob !== "undefined" && value instanceof Blob) return "[Blob]";

  const out: Record<string, unknown> = {};
  seen.set(value, out);

  if (value instanceof Error) {
    // name, message, stack and cause are not always enumerable own properties.
    assign(out, "name", value.name, matcher, seen, depth);
    assign(out, "message", value.message, matcher, seen, depth);
    if (typeof value.stack === "string") assign(out, "stack", value.stack, matcher, seen, depth);
    const cause = (value as { cause?: unknown }).cause;
    if (cause !== undefined) assign(out, "cause", cause, matcher, seen, depth);
  }

  for (const key of Object.keys(value)) {
    if (value instanceof Error && key in out) continue;
    assign(out, key, (value as Record<string, unknown>)[key], matcher, seen, depth);
  }
  return out;
}

function assign(
  target: Record<string, unknown>,
  key: string,
  raw: unknown,
  matcher: RegExp | null,
  seen: WeakMap<object, unknown>,
  depth: number,
): void {
  const safeKey = redactString(key, matcher);
  if (isSensitiveKey(key)) {
    target[safeKey] = raw === undefined || raw === null ? raw : REDACTION_PLACEHOLDER;
    return;
  }
  target[safeKey] = walk(raw, matcher, seen, depth + 1);
}

/**
 * Returns a redacted deep copy of `value`.
 *
 * @param secrets Known secret strings (access token, refresh token, password). Every
 *   occurrence is replaced, in values and in keys, even under a non-sensitive key.
 */
export function redact<T = unknown>(value: T, secrets: Iterable<string> = []): unknown {
  return walk(value, buildMatcher(Array.from(secrets)), new WeakMap(), 0);
}
