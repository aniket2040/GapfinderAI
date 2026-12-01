/**
 * Labelled text input with its field error, shared by the sign-in and registration forms
 * (Req 17.2, 17.3). The label is a real `<label>` bound to the input.
 */
import { forwardRef, type InputHTMLAttributes } from "react";

import { FieldError, fieldErrorProps } from "../../components/FieldError";

export interface AuthTextFieldProps
  extends Omit<InputHTMLAttributes<HTMLInputElement>, "id" | "value" | "onChange" | "aria-invalid" | "aria-describedby"> {
  id: string;
  label: string;
  value: string;
  onValueChange: (value: string) => void;
  error?: string | null | undefined;
  /** Id of a hint element that stays in `aria-describedby`. */
  hintId?: string;
}

export const AuthTextField = forwardRef<HTMLInputElement, AuthTextFieldProps>(function AuthTextField(
  { id, label, value, onValueChange, error, hintId, ...rest },
  ref,
) {
  return (
    <div style={{ marginBottom: "0.75rem" }}>
      <label htmlFor={id} style={{ display: "block", marginBottom: "0.25rem" }}>
        {label}
      </label>
      <input
        {...rest}
        ref={ref}
        id={id}
        value={value}
        onChange={(event) => onValueChange(event.target.value)}
        style={{ width: "100%", maxWidth: "24rem", boxSizing: "border-box" }}
        {...fieldErrorProps(id, error, hintId)}
      />
      <FieldError controlId={id} message={error} />
    </div>
  );
});
