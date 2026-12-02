/**
 * Focused authentication layout shared by sign-in and registration (Req 19.12).
 *
 * It holds the product name, a one-sentence value statement, one bordered form surface with the
 * screen `h1`, and a link to the other authentication screen. It carries no navigation, so the
 * only focusable elements are the form controls and the account-switch link, in reading order.
 * The heading is the only `h1`; the brand text is a paragraph so the screen keeps one outline.
 */
import type { ReactNode } from "react";

import { Card } from "../../components/Card";

export const AUTH_PRODUCT_NAME = "GapFinder AI";
export const AUTH_VALUE_STATEMENT = "Find the topics you have not mastered yet and get a plan to close the gaps.";

export interface AuthLayoutProps {
  /** Id of the `h1`; the section is labelled by it. */
  headingId: string;
  title: string;
  /** Optional one-line help under the title. */
  description?: string;
  testId: string;
  /** Link that moves to the other authentication screen, shown below the form. */
  switchPrompt: ReactNode;
  /** Messages and the form. */
  children: ReactNode;
}

export function AuthLayout({ headingId, title, description, testId, switchPrompt, children }: AuthLayoutProps) {
  return (
    <section aria-labelledby={headingId} data-testid={testId} className="auth-layout">
      <div className="auth-brand">
        <p className="auth-brand__name">{AUTH_PRODUCT_NAME}</p>
        <p className="auth-brand__statement">{AUTH_VALUE_STATEMENT}</p>
      </div>
      <Card className="auth-card">
        <div className="auth-card__header">
          <h1 id={headingId} tabIndex={-1} className="auth-card__title">
            {title}
          </h1>
          {description ? <p className="auth-card__description">{description}</p> : null}
        </div>
        {children}
        <p className="auth-card__switch">{switchPrompt}</p>
      </Card>
    </section>
  );
}
