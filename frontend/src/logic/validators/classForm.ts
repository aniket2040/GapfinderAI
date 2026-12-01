/**
 * Class_Manager create-class form validator (Req 15.5 length rules, 15.10).
 * Pure logic: no React or SDK imports.
 */

export const MIN_CLASS_NAME_LENGTH = 1;
export const MAX_CLASS_NAME_LENGTH = 200;
export const MAX_CLASS_DESCRIPTION_LENGTH = 2000;

export interface ClassFormErrors {
  name?: string;
  description?: string;
}

export type ClassFormResult =
  | { ok: true; name: string; description: string }
  | { ok: false; errors: ClassFormErrors };

/**
 * The name must be 1 to 200 characters after trimming. The description, when
 * present, must be at most 2000 characters. On success the trimmed name is returned.
 */
export function validateClassForm(
  name: string,
  description?: string | null,
): ClassFormResult {
  const trimmedName = name.trim();
  const desc = description ?? "";
  const errors: ClassFormErrors = {};
  if (trimmedName.length < MIN_CLASS_NAME_LENGTH || trimmedName.length > MAX_CLASS_NAME_LENGTH) {
    errors.name = `Class name must be ${MIN_CLASS_NAME_LENGTH} to ${MAX_CLASS_NAME_LENGTH} characters`;
  }
  if (desc.length > MAX_CLASS_DESCRIPTION_LENGTH) {
    errors.description = `Description can be at most ${MAX_CLASS_DESCRIPTION_LENGTH} characters`;
  }
  if (errors.name !== undefined || errors.description !== undefined) {
    return { ok: false, errors };
  }
  return { ok: true, name: trimmedName, description: desc };
}
