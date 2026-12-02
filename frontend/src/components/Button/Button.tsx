/**
 * Button styles (Req 19.6): primary, secondary, quiet and destructive.
 *
 * The variants are plain CSS classes, so they work on a `<button>` and on a router `<Link>`:
 *
 *   <Link to="/materials" className={buttonClassName({ variant: "secondary" })}>Materials</Link>
 *
 * `Button` is a thin wrapper for the `<button>` case. It defaults to `type="button"` so it never
 * submits a form by accident; pass `type="submit"` for the form's submit action.
 */
import { forwardRef, type ButtonHTMLAttributes } from "react";
import { cx } from "../classNames";

export type ButtonVariant = "primary" | "secondary" | "quiet" | "destructive";
export type ButtonSize = "default" | "compact";

export interface ButtonStyleOptions {
  variant?: ButtonVariant;
  /** `compact` is for dense data rows that expose an equivalent accessible action (Req 19.6). */
  size?: ButtonSize;
  /** Stretches the control to the width of its container. */
  block?: boolean;
  className?: string;
}

/** Class names for a button-looking control. Usable on `<button>`, `<a>` and `<Link>`. */
export function buttonClassName({
  variant = "primary",
  size = "default",
  block = false,
  className,
}: ButtonStyleOptions = {}): string {
  return cx("btn", `btn--${variant}`, size === "compact" && "btn--compact", block && "btn--block", className);
}

export interface ButtonProps
  extends ButtonHTMLAttributes<HTMLButtonElement>,
    Pick<ButtonStyleOptions, "variant" | "size" | "block"> {}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant, size, block, className, type = "button", ...rest },
  ref,
) {
  return <button ref={ref} type={type} className={buttonClassName({ variant, size, block, className })} {...rest} />;
});
