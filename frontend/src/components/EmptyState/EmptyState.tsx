/**
 * Empty state (Req 19.8, 19.10): short title, one explanatory paragraph, a primary action and an
 * optional secondary action. The state is described in text, not only by layout.
 */
import type { HTMLAttributes, ReactNode } from "react";
import { cx } from "../classNames";
import type { HeadingLevel } from "../Card";

export interface EmptyStateProps extends Omit<HTMLAttributes<HTMLDivElement>, "title"> {
  title: ReactNode;
  /** Heading level that follows the page outline. Defaults to 2. */
  headingLevel?: HeadingLevel;
  /** One explanatory sentence or short paragraph. */
  description?: ReactNode;
  primaryAction?: ReactNode;
  secondaryAction?: ReactNode;
}

export function EmptyState({
  title,
  headingLevel = 2,
  description,
  primaryAction,
  secondaryAction,
  className,
  ...rest
}: EmptyStateProps) {
  const Heading = `h${headingLevel}` as const;
  return (
    <div className={cx("empty-state", className)} {...rest}>
      <Heading className="empty-state__title">{title}</Heading>
      {description ? <p className="empty-state__description">{description}</p> : null}
      {primaryAction || secondaryAction ? (
        <div className="action-cluster action-cluster--center">
          {primaryAction}
          {secondaryAction}
        </div>
      ) : null}
    </div>
  );
}
