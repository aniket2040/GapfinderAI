/**
 * Notice (Req 19.8, 19.10): neutral, success, warning and error variants. Each variant shows a
 * text label, so the state never depends on color alone.
 *
 * `Notice` adds no live-region role of its own. Pass `role="status"` or `role="alert"` only where
 * the screen already announces the message; announcements stay with `LiveRegion` and `ErrorBanner`.
 */
import type { HTMLAttributes, ReactNode } from "react";
import { cx } from "../classNames";

export type NoticeVariant = "neutral" | "success" | "warning" | "error";

export const NOTICE_LABELS: Readonly<Record<NoticeVariant, string>> = {
  neutral: "Note",
  success: "Success",
  warning: "Warning",
  error: "Error",
};

export interface NoticeProps extends Omit<HTMLAttributes<HTMLDivElement>, "title"> {
  variant?: NoticeVariant;
  /** Short heading shown after the variant label. */
  title?: ReactNode;
  /** Overrides the default variant label (for example "Saved"). */
  label?: string;
  /** A control or link that resolves the notice. */
  action?: ReactNode;
}

export function Notice({ variant = "neutral", title, label, action, className, children, ...rest }: NoticeProps) {
  return (
    <div className={cx("notice", `notice--${variant}`, className)} data-variant={variant} {...rest}>
      <p className="notice__heading">
        <span className="notice__label">{label ?? NOTICE_LABELS[variant]}</span>
        {title ? <span className="notice__title">{title}</span> : null}
      </p>
      {children ? <div className="notice__body">{children}</div> : null}
      {action ? <div className="action-cluster notice__action">{action}</div> : null}
    </div>
  );
}
