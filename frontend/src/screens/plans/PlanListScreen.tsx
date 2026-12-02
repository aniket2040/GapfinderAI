/**
 * Plan list (Req 12.5, 12.6).
 *
 * Lists the Current_User's plans newest first. The status filter offers "all", `active`,
 * `completed` and `abandoned`, defaults to "all" and requests the list with the chosen status.
 * Each status has its own request key, so a change of the filter abandons the old request.
 */
import { useEffect, useId, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import type { PlanStatus, PlanSummary } from "@gapfinder/api-client";

import { buttonClassName } from "../../components/Button/Button";
import { EmptyState } from "../../components/EmptyState/EmptyState";
import { ErrorBanner } from "../../components/ErrorBanner";
import { PageHeader } from "../../components/PageHeader/PageHeader";
import { PendingIndicator } from "../../components/PendingIndicator";
import { formatLocalDate } from "../../logic/format/dates";
import { useRequest } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";

export type PlanStatusFilter = "all" | PlanStatus;

export const STATUS_FILTER_OPTIONS: readonly { value: PlanStatusFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "active", label: "Active" },
  { value: "completed", label: "Completed" },
  { value: "abandoned", label: "Abandoned" },
];

/** Req 12.6. */
export const NO_PLANS_MESSAGE = "No plans match this filter.";

function time(value: string | null | undefined): number {
  if (typeof value !== "string") return Number.NEGATIVE_INFINITY;
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? Number.NEGATIVE_INFINITY : parsed;
}

/** Newest first by creation time. Plans without a creation time go last, in server order. */
export function sortPlansNewestFirst(plans: readonly PlanSummary[]): PlanSummary[] {
  return plans
    .map((plan, index) => ({ plan, index }))
    .sort((a, b) => time(b.plan.created_at) - time(a.plan.created_at) || a.index - b.index)
    .map((item) => item.plan);
}

function finiteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** Progress text of a plan summary, from `completed_activities` and the minute counters. */
export function describeSummaryProgress(progress: PlanSummary["progress"]): string {
  const done = finiteNumber(progress?.completed_activities) ?? 0;
  const parts = [`${done} ${done === 1 ? "activity" : "activities"} completed`];
  const completedMinutes = finiteNumber(progress?.completed_minutes);
  const remainingMinutes = finiteNumber(progress?.remaining_minutes);
  if (completedMinutes !== null) parts.push(`${completedMinutes} min done`);
  if (remainingMinutes !== null) parts.push(`${remainingMinutes} min remaining`);
  return parts.join(", ");
}

function dateOrNone(value: string | null | undefined): string {
  return typeof value === "string" && value !== "" ? formatLocalDate(value) : "none";
}

function planStatusLabel(status: PlanStatus): string {
  return status;
}

export function PlanListScreen() {
  const { getClient } = useSession();
  const headingId = useId();
  const filterId = useId();
  const [status, setStatus] = useState<PlanStatusFilter>("all");

  const request = useRequest<readonly PlanSummary[]>(`plans:list:${status}`, async (signal) => {
    const response = await getClient().listPlans(status === "all" ? undefined : { status }, { signal });
    return response.plans ?? [];
  });
  const { run, pending, error, data } = request;

  useEffect(() => {
    void run();
  }, [run]);

  const plans = useMemo(() => sortPlansNewestFirst(data ?? []), [data]);

  return (
    <section className="page-shell stack stack--lg plan-list-screen" aria-labelledby={headingId} data-testid="plan-list-screen">
      <PageHeader
        eyebrow="Revision planning"
        title="Revision plans"
        titleProps={{ id: headingId, tabIndex: -1 }}
        description="Review your study schedules, check progress and continue the next activity."
        actions={<Link to="/plans/new" className={buttonClassName()}>Create a new plan</Link>}
      />

      <div className="toolbar plan-list__toolbar">
        <div className="toolbar__group">
          <div className="field plan-list__filter">
            <label className="field__label" htmlFor={filterId}>Status</label>
            <select
              className="select"
              id={filterId}
              value={status}
              onChange={(e) => setStatus(e.target.value as PlanStatusFilter)}
              data-testid="plan-status-filter"
            >
              {STATUS_FILTER_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {pending ? <PendingIndicator label="Loading plans" /> : null}
      <ErrorBanner error={error} onRetry={() => void request.retry()} retryDisabled={pending} />

      {data !== null && !pending ? (
        plans.length === 0 ? (
          <EmptyState
            title="No revision plans yet"
            description={NO_PLANS_MESSAGE}
            data-testid="plan-list-empty"
            primaryAction={<Link to="/plans/new" className={buttonClassName()}>Create a new plan</Link>}
            secondaryAction={<Link to="/plans/new" className={buttonClassName({ variant: "quiet" })}>Go to the plan form</Link>}
          />
        ) : (
          <ul className="data-list plan-list" aria-label="Revision plans" data-testid="plan-list">
            {plans.map((plan) => (
              <li key={plan.id} className="data-list__row plan-list__row" data-testid="plan-list-item">
                <div className="data-list__main">
                  <Link className="data-list__primary" to={`/plans/${plan.id}`}>
                    {plan.created_at ? `Plan from ${formatLocalDate(plan.created_at)}` : "Revision plan"}
                  </Link>
                  <span className="data-list__meta">{`${plan.topic_count} ${plan.topic_count === 1 ? "topic" : "topics"} · ${plan.total_minutes} minutes`}</span>
                </div>
                <div className="plan-list__facts">
                  <span className={`badge plan-status-badge plan-status-badge--${plan.status}`} data-testid="plan-item-status">
                    {planStatusLabel(plan.status)}
                  </span>
                  <dl className="plan-list__details">
                    <div><dt>Exam date</dt><dd data-testid="plan-item-exam-date">{dateOrNone(plan.exam_date)}</dd></div>
                    <div><dt>Estimated completion</dt><dd data-testid="plan-item-completion">{dateOrNone(plan.estimated_completion_date)}</dd></div>
                    <div><dt>Progress</dt><dd data-testid="plan-item-progress">{describeSummaryProgress(plan.progress)}</dd></div>
                  </dl>
                </div>
                <div className="data-list__actions">
                  <Link className={buttonClassName({ variant: "secondary", size: "compact" })} to={`/plans/${plan.id}`}>View plan</Link>
                </div>
              </li>
            ))}
          </ul>
        )
      ) : null}
    </section>
  );
}
