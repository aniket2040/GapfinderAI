/**
 * Enrollment reference parsing for the Class_Manager (Req 15.4, 15.5, 15.6, 15.7, 15.12).
 * Pure logic, no I/O.
 */

export interface EnrollmentReference {
  raw: string;
  kind: "email" | "studentId";
}

/** Maximum number of distinct references accepted per enrollment submission (Req 15.5). */
export const MAX_ENROLLMENT_REFERENCES = 100;

const SEPARATORS = /[,\s]+/;
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** True when `value` is a UUID in the 8-4-4-4-12 hexadecimal form. */
export function isWellFormedUuid(value: string): boolean {
  return UUID_PATTERN.test(value);
}

/**
 * Splits `input` on commas and whitespace, drops empty tokens, removes duplicates
 * (case-insensitive, first occurrence wins, input order kept) and classifies each
 * reference: containing "@" means email, anything else is a student id.
 */
export function parseReferences(input: string): EnrollmentReference[] {
  const seen = new Set<string>();
  const result: EnrollmentReference[] = [];
  for (const token of input.split(SEPARATORS)) {
    const raw = token.trim();
    if (raw === "") continue;
    const key = raw.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    result.push({ raw, kind: raw.includes("@") ? "email" : "studentId" });
  }
  return result;
}

/** References classified as student ids that are not well-formed UUIDs, in input order (Req 15.12). */
export function findMalformedStudentIds(references: readonly EnrollmentReference[]): string[] {
  return references
    .filter((ref) => ref.kind === "studentId" && !isWellFormedUuid(ref.raw))
    .map((ref) => ref.raw);
}

/** True when the reference count is within 1..100 (Req 15.5). */
export function isReferenceCountValid(references: readonly EnrollmentReference[]): boolean {
  return references.length >= 1 && references.length <= MAX_ENROLLMENT_REFERENCES;
}
