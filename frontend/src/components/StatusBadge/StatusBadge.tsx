/**
 * Status badge (Req 19.10): processing, completed, failed and unavailable, always with a text
 * label in addition to color. `LevelBadge` keeps its own domain labels.
 *
 * The backend sends statuses as strings; any value other than the known ones is shown as
 * "Unavailable".
 */
import type { HTMLAttributes } from "react";
import { cx } from "../classNames";

export type StatusKey = "processing" | "completed" | "failed" | "unavailable";

export const STATUS_LABELS: Readonly<Record<StatusKey, string>> = {
  processing: "Processing",
  completed: "Completed",
  failed: "Failed",
  unavailable: "Unavailable",
};

export function normalizeStatus(status: string | null | undefined): StatusKey {
  return status === "processing" || status === "completed" || status === "failed" ? status : "unavailable";
}

export interface StatusBadgeProps extends Omit<HTMLAttributes<HTMLSpanElement>, "children"> {
  status: string | null | undefined;
  /** Overrides the default text label. It is still rendered as plain text. */
  label?: string;
}

export function StatusBadge({ status, label, className, ...rest }: StatusBadgeProps) {
  const key = normalizeStatus(status);
  return (
    <span className={cx("badge", `badge--${key}`, className)} data-status={key} {...rest}>
      {label ?? STATUS_LABELS[key]}
    </span>
  );
}
