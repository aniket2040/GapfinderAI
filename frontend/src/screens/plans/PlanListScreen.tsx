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

import { ErrorBanner } from "../../components/ErrorBanner";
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
    <section aria-labelledby={headingId} data-testid="plan-list-screen">
      <h1 id={headingId} tabIndex={-1}>
        Revision plans
      </h1>

      <p>
        <Link to="/plans/new">Create a new plan</Link>
      </p>

      <div>
        <label htmlFor={filterId}>Status</label>
        <select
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

      {pending ? <PendingIndicator label="Loading plans" /> : null}
      <ErrorBanner error={error} onRetry={() => void request.retry()} retryDisabled={pending} />

      {data !== null && !pending ? (
        plans.length === 0 ? (
          <div data-testid="plan-list-empty">
            <p>{NO_PLANS_MESSAGE}</p>
            <Link to="/plans/new">Go to the plan form</Link>
          </div>
        ) : (
          <ul aria-label="Revision plans" data-testid="plan-list">
            {plans.map((plan) => (
              <li key={plan.id} data-testid="plan-list-item">
                <p>
                  <Link to={`/plans/${plan.id}`}>
                    {plan.created_at ? `Plan from ${formatLocalDate(plan.created_at)}` : "Plan"}
                  </Link>
                </p>
                <dl>
                  <dt>Status</dt>
                  <dd data-testid="plan-item-status">{plan.status}</dd>
                  <dt>Total minutes</dt>
                  <dd>{plan.total_minutes}</dd>
                  <dt>Topics</dt>
                  <dd>{plan.topic_count}</dd>
                  <dt>Exam date</dt>
                  <dd data-testid="plan-item-exam-date">{dateOrNone(plan.exam_date)}</dd>
                  <dt>Estimated completion</dt>
                  <dd data-testid="plan-item-completion">{dateOrNone(plan.estimated_completion_date)}</dd>
                  <dt>Progress</dt>
                  <dd data-testid="plan-item-progress">{describeSummaryProgress(plan.progress)}</dd>
                </dl>
              </li>
            ))}
          </ul>
        )
      ) : null}
    </section>
  );
}
