/**
 * Presentation shared by the route-state screens (forbidden, not found, unknown address) and the
 * restoring state: one bordered card with the screen `h1`, one sentence of explanation and one
 * action that leads out of the state. The text is plain text (Req 18.3).
 */
import type { HTMLAttributes, ReactNode } from "react";
import { Link } from "react-router-dom";

import { buttonClassName } from "../../components/Button";
import { Card } from "../../components/Card";
import { PendingIndicator } from "../../components/PendingIndicator";
import { Skeleton } from "../../components/Skeleton";

export interface RouteStateProps extends Omit<HTMLAttributes<HTMLElement>, "title"> {
  title: string;
  /** Explanation under the title. */
  children: ReactNode;
  /** Link that leads out of this state. */
  action: { to: string; label: string };
}

export function RouteState({ title, children, action, ...rest }: RouteStateProps) {
  return (
    <section className="route-state" {...rest}>
      <Card className="route-state__card">
        <h1 tabIndex={-1} className="route-state__title">
          {title}
        </h1>
        <p className="route-state__description">{children}</p>
        <div className="action-cluster">
          <Link to={action.to} className={buttonClassName({ variant: "secondary" })}>
            {action.label}
          </Link>
        </div>
      </Card>
    </section>
  );
}

/**
 * Shown in place of a guarded screen while the session is restored (Req 3.2). The
 * `PendingIndicator` is the accessible status; the skeleton only reserves space.
 */
export function RestoringScreen() {
  return (
    <section className="route-state route-state--restoring" aria-labelledby="restoring-session-title" data-testid="restoring-screen">
      <Card className="route-state__card">
        <h1 id="restoring-session-title" tabIndex={-1} className="route-state__title">
          Restoring your session
        </h1>
        <PendingIndicator label="Restoring your session" />
        <Skeleton lines={2} />
      </Card>
    </section>
  );
}
