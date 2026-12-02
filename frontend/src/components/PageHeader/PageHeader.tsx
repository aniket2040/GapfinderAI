/**
 * Page header (design: Reusable presentation components): optional eyebrow, the page `h1`,
 * a concise description and an optional action cluster. All content is passed as React children,
 * so server-provided text stays plain text (Req 18.3).
 */
import type { HTMLAttributes, ReactNode } from "react";
import { cx } from "../classNames";

export interface PageHeaderProps extends Omit<HTMLAttributes<HTMLElement>, "title"> {
  /** Small context label above the title, for example the section name. */
  eyebrow?: ReactNode;
  /** The `h1` content. */
  title: ReactNode;
  /** One short sentence under the title. */
  description?: ReactNode;
  /** Primary and secondary actions, shown to the side on wide screens and below on narrow ones. */
  actions?: ReactNode;
  /** Extra attributes for the `h1`, for example `id` or `tabIndex`. */
  titleProps?: Omit<HTMLAttributes<HTMLHeadingElement>, "children">;
}

export function PageHeader({ eyebrow, title, description, actions, titleProps, className, ...rest }: PageHeaderProps) {
  return (
    <header className={cx("page-header", className)} {...rest}>
      <div className="page-header__text">
        {eyebrow ? <p className="page-header__eyebrow">{eyebrow}</p> : null}
        <h1 {...titleProps} className={cx("page-header__title", titleProps?.className)}>
          {title}
        </h1>
        {description ? <p className="page-header__description">{description}</p> : null}
      </div>
      {actions ? <div className="action-cluster page-header__actions">{actions}</div> : null}
    </header>
  );
}
