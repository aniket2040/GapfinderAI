// Full name validator (Req 1.4). Pure logic, no React or SDK imports.

export const FULL_NAME_MIN_LENGTH = 1;
export const FULL_NAME_MAX_LENGTH = 255;

export const FULL_NAME_ERROR_MESSAGE = "A name of 1 to 255 characters is required";

export type FullNameValidation = { ok: true } | { ok: false; message: string };

/**
 * Accepts a string if and only if, after trimming leading and trailing
 * whitespace, it is non-empty and at most 255 characters (Unicode code points).
 */
export function isValidFullName(value: string): boolean {
  let length = 0;
  for (const _ of value.trim()) {
    void _;
    length += 1;
  }
  return length >= FULL_NAME_MIN_LENGTH && length <= FULL_NAME_MAX_LENGTH;
}

export function validateFullName(value: string): FullNameValidation {
  return isValidFullName(value) ? { ok: true } : { ok: false, message: FULL_NAME_ERROR_MESSAGE };
}
