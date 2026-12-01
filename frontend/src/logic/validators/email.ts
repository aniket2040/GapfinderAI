// Email validator (Req 1.2, 2.9). Pure logic, no React or SDK imports.

export const EMAIL_MAX_LENGTH = 255;

export const EMAIL_ERROR_MESSAGE = "A valid email address is required";

export type EmailValidation = { ok: true } | { ok: false; message: string };

/**
 * Accepts a string if and only if it is at most 255 characters (Unicode code
 * points), has a non-empty local part before exactly one "@", and a domain
 * part containing at least one "." with every label between dots non-empty.
 * The value is not trimmed.
 */
export function isValidEmail(value: string): boolean {
  if (countCodePoints(value) > EMAIL_MAX_LENGTH) return false;

  const parts = value.split("@");
  if (parts.length !== 2) return false;

  const [local, domain] = parts;
  if (local.length === 0) return false;

  const labels = domain.split(".");
  if (labels.length < 2) return false;
  return labels.every((label) => label.length > 0);
}

export function validateEmail(value: string): EmailValidation {
  return isValidEmail(value) ? { ok: true } : { ok: false, message: EMAIL_ERROR_MESSAGE };
}

function countCodePoints(value: string): number {
  let count = 0;
  for (const _ of value) {
    void _;
    count += 1;
  }
  return count;
}
