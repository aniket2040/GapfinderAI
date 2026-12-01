/**
 * Field error shown next to a form control (Req 17.3).
 *
 * Link it to the control with `fieldErrorProps`: the control gets `aria-invalid` and
 * `aria-describedby` pointing at this message, so a screen reader reads the error
 * when the control receives focus.
 *
 *   <input id="email" {...fieldErrorProps("email", errors.email)} />
 *   <FieldError controlId="email" message={errors.email} />
 */

export function fieldErrorId(controlId: string): string {
  return `${controlId}-error`;
}

export interface FieldErrorAttributes {
  "aria-invalid"?: true;
  "aria-describedby"?: string;
}

/**
 * Attributes for the control. Returns nothing when there is no error.
 * `otherDescribedBy` keeps an existing hint id in `aria-describedby`.
 */
export function fieldErrorProps(
  controlId: string,
  message: string | null | undefined,
  otherDescribedBy?: string,
): FieldErrorAttributes {
  if (!message) return otherDescribedBy ? { "aria-describedby": otherDescribedBy } : {};
  const ids = [otherDescribedBy, fieldErrorId(controlId)].filter(Boolean).join(" ");
  return { "aria-invalid": true, "aria-describedby": ids };
}

export interface FieldErrorProps {
  /** The `id` of the control this error belongs to. */
  controlId: string;
  message: string | null | undefined;
}

export function FieldError({ controlId, message }: FieldErrorProps) {
  if (!message) return null;
  return (
    <p id={fieldErrorId(controlId)} data-testid={`field-error-${controlId}`} style={{ color: "#8a1c1c", margin: "0.25rem 0 0" }}>
      {message}
    </p>
  );
}
