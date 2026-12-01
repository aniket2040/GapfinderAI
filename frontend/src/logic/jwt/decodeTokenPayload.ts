/** Roles the Web_App accepts from an access token (Req 2.10, 3.10). */
export const USER_ROLES = ["student", "teacher", "admin"] as const;
export type UserRole = (typeof USER_ROLES)[number];

/**
 * Decoded JWT payload. `sub` is always a string when decoding succeeds.
 * `role` and `exp` are present only when the token carried a value of the right type.
 */
export interface TokenPayload {
  sub: string;
  role?: string;
  exp?: number;
  [k: string]: unknown;
}

/** Identity extracted from an accepted payload. */
export interface AcceptedSession {
  id: string;
  role: UserRole;
}

const BASE64URL_PATTERN = /^[A-Za-z0-9_-]*$/;

function base64UrlToUtf8(segment: string): string | null {
  if (!BASE64URL_PATTERN.test(segment)) return null;
  // A base64 string can never have length % 4 === 1.
  if (segment.length % 4 === 1) return null;
  const base64 = segment.replace(/-/g, "+").replace(/_/g, "/");
  const padded = base64 + "=".repeat((4 - (base64.length % 4)) % 4);
  try {
    const binary = atob(padded);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return null;
  }
}

/**
 * Decodes the payload (middle segment) of a JWT without verifying the signature.
 * Returns `null` on any malformed input and never throws. A non-null result
 * always contains a `sub` string.
 */
export function decodeTokenPayload(accessToken: string): TokenPayload | null {
  try {
    if (typeof accessToken !== "string") return null;
    const segments = accessToken.split(".");
    if (segments.length !== 3) return null;
    const json = base64UrlToUtf8(segments[1]);
    if (json === null) return null;
    const parsed: unknown = JSON.parse(json);
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) return null;

    const record = parsed as Record<string, unknown>;
    if (typeof record.sub !== "string") return null;

    const payload: TokenPayload = { ...record, sub: record.sub };
    if (typeof record.role !== "string") delete payload.role;
    if (typeof record.exp !== "number" || !Number.isFinite(record.exp)) delete payload.exp;
    return payload;
  } catch {
    return null;
  }
}

export function isUserRole(value: unknown): value is UserRole {
  return typeof value === "string" && (USER_ROLES as readonly string[]).includes(value);
}

/**
 * Session-acceptance check: accepts a decoded payload if and only if `sub` is a
 * non-empty string and `role` is `student`, `teacher` or `admin`.
 * Returns the identity on acceptance, otherwise `null`.
 */
export function acceptSessionPayload(payload: TokenPayload | null): AcceptedSession | null {
  if (payload === null) return null;
  if (typeof payload.sub !== "string" || payload.sub === "") return null;
  if (!isUserRole(payload.role)) return null;
  return { id: payload.sub, role: payload.role };
}
