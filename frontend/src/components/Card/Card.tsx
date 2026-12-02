/**
 * Surface primitives (Req 19.8): `Card`, `MetricCard` and `SectionCard`.
 * Hierarchy comes from spacing, type weight and borders. Content is passed as React children,
 * so server-provided text stays plain text (Req 18.3).
 */
import type { HTMLAttributes, ReactNode } from "react";
import { cx } from "../classNames";

export type HeadingLevel = 2 | 3 | 4 | 5 | 6;

export interface CardProps extends HTMLAttributes<HTMLElement> {
  /** Element used for the surface. Defaults to `div`. */
  as?: "div" | "section" | "article" | "li" | "figure";
  /** Removes the inner padding, for cards that hold a table or list that fills the surface. */
  flush?: boolean;
}

export function Card({ as: Tag = "div", flush = false, className, ...rest }: CardProps) {
  return <Tag className={cx("card", flush && "card--flush", className)} {...rest} />;
}

export interface MetricCardProps extends HTMLAttributes<HTMLDivElement> {
  /** What is measured, for example "Quizzes completed". */
  label: ReactNode;
  /** The measured value. */
  value: ReactNode;
  /** Secondary context such as a period or comparison, shown with less emphasis. */
  hint?: ReactNode;
}

export function MetricCard({ label, value, hint, className, ...rest }: MetricCardProps) {
  return (
    <div className={cx("card metric-card", className)} {...rest}>
      <p className="metric-card__label">{label}</p>
      <p className="metric-card__value">{value}</p>
      {hint ? <p className="metric-card__hint">{hint}</p> : null}
    </div>
  );
}

export interface SectionCardProps extends Omit<HTMLAttributes<HTMLElement>, "title"> {
  /** Section heading. */
  title: ReactNode;
  /** Heading level; pick the level that follows the page outline. Defaults to 2. */
  headingLevel?: HeadingLevel;
  /** Id for the heading. The section is labelled by it. */
  headingId?: string;
  /** One short sentence under the heading. */
  description?: ReactNode;
  /** Actions aligned with the heading. */
  actions?: ReactNode;
}

export function SectionCard({
  title,
  headingLevel = 2,
  headingId,
  description,
  actions,
  className,
  children,
  ...rest
}: SectionCardProps) {
  const Heading = `h${headingLevel}` as const;
  return (
    <section
      className={cx("card section-card", className)}
      aria-labelledby={headingId}
      {...rest}
    >
      <div className="section-card__header">
        <div className="section-card__heading">
          <Heading id={headingId} className="section-card__title">
            {title}
          </Heading>
          {description ? <p className="section-card__description">{description}</p> : null}
        </div>
        {actions ? <div className="action-cluster">{actions}</div> : null}
      </div>
      <div className="section-card__body">{children}</div>
    </section>
  );
}
