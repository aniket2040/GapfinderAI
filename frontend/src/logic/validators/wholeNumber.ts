/**
 * Shared helper for validators that accept whole-number form fields.
 * Pure logic: no React or SDK imports.
 */

export type WholeNumberParse =
  | { kind: "empty" }
  | { kind: "invalid" }
  | { kind: "ok"; value: number };

/**
 * Parses a raw form value as a whole number.
 *
 * - `null`, `undefined`, and strings that are empty after trimming are "empty".
 * - Strings must consist only of ASCII digits after trimming; anything else
 *   (signs, decimals, exponents, letters) is "invalid".
 * - Numbers must be finite integers.
 */
export function parseWholeNumber(
  raw: string | number | null | undefined,
): WholeNumberParse {
  if (raw === null || raw === undefined) return { kind: "empty" };
  if (typeof raw === "number") {
    return Number.isInteger(raw) ? { kind: "ok", value: raw } : { kind: "invalid" };
  }
  const trimmed = raw.trim();
  if (trimmed === "") return { kind: "empty" };
  if (!/^\d+$/.test(trimmed)) return { kind: "invalid" };
  const value = Number(trimmed);
  return Number.isSafeInteger(value) ? { kind: "ok", value } : { kind: "invalid" };
}
