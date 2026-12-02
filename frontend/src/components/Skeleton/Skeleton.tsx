/**
 * Skeleton (Req 19.10): a non-essential loading placeholder that reserves approximate space so
 * layout moves little. It is hidden from assistive technology. Render it next to a
 * `PendingIndicator`, which stays the accessible status text.
 */
import type { HTMLAttributes } from "react";
import { cx } from "../classNames";

export type SkeletonVariant = "line" | "title" | "block" | "circle";

export interface SkeletonProps extends Omit<HTMLAttributes<HTMLSpanElement>, "children" | "aria-hidden"> {
  /** Shape. `line` is body text, `title` a heading, `block` a card or chart area. */
  variant?: SkeletonVariant;
  /** Number of stacked text lines (only for `line`). Defaults to 1. */
  lines?: number;
}

export function Skeleton({ variant = "line", lines = 1, className, ...rest }: SkeletonProps) {
  if (variant === "line" && lines > 1) {
    return (
      <span className={cx("skeleton-lines", className)} aria-hidden="true" data-testid="skeleton" {...rest}>
        {Array.from({ length: lines }, (_, index) => (
          <span key={index} className="skeleton skeleton--line" />
        ))}
      </span>
    );
  }
  return (
    <span
      className={cx("skeleton", `skeleton--${variant}`, className)}
      aria-hidden="true"
      data-testid="skeleton"
      {...rest}
    />
  );
}
