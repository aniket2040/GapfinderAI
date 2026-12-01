// Password validator (Req 1.3). Pure logic, no React or SDK imports.

export const PASSWORD_MIN_CODE_POINTS = 8;
export const PASSWORD_MAX_BYTES = 72;

export const PASSWORD_ERROR_MESSAGE =
  "Password must be at least 8 characters and at most 72 bytes";

export type PasswordValidation = { ok: true } | { ok: false; message: string };

/**
 * Accepts a string if and only if it has at least 8 Unicode code points and at
 * most 72 bytes when UTF-8 encoded. The value is not trimmed.
 */
export function isValidPassword(value: string): boolean {
  let codePoints = 0;
  for (const _ of value) {
    void _;
    codePoints += 1;
  }
  if (codePoints < PASSWORD_MIN_CODE_POINTS) return false;
  return new TextEncoder().encode(value).length <= PASSWORD_MAX_BYTES;
}

export function validatePassword(value: string): PasswordValidation {
  return isValidPassword(value) ? { ok: true } : { ok: false, message: PASSWORD_ERROR_MESSAGE };
}
