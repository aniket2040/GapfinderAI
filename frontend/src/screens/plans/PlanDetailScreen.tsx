/**
 * Plan detail (Req 12.7-12.16, 7.1, 4.7, 5.2).
 *
 * Shows one plan: status, revision, minutes, estimated completion, progress ("completed of
 * total activities"), warnings (one item each, no area when empty), activities grouped by date,
 * and, while the plan is `active`, the activity completion controls and the re-plan form. A plan
 * that is `completed` or `abandoned` is read-only: both controls are hidden (12.15).
 *
 * Activity completion (12.9-12.11): optional actual minutes and notes are validated first. On
 * success the returned activity replaces the shown one, and the plan status and the completed
 * count follow the response. `already_completed` shows the activity as completed without an error.
 *
 * Re-plan (12.12-12.14): `PUT /api/plans/{id}` is a Slow_Call. On success the returned plan
 * replaces the shown plan and its change record is shown. `INVALID_PLAN_REQUEST` shows the server
 * message, keeps the form values and reloads the plan so the shown status matches the server.
 * A 404 on the plan opens the "not found" screen.
 */
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import type {
  Activity,
  ActivityCompleteRequest,
  ActivityCompletionResponse,
  Plan,
  PlanUpdateRequest,
} from "@gapfinder/api-client";

import { Button, buttonClassName } from "../../components/Button/Button";
import { MetricCard, SectionCard } from "../../components/Card/Card";
import { ErrorBanner } from "../../components/ErrorBanner";
import { Notice } from "../../components/Notice/Notice";
import { PageHeader } from "../../components/PageHeader/PageHeader";
import { PendingIndicator } from "../../components/PendingIndicator";
import { formatLocalDate } from "../../logic/format/dates";
import { topicLabel } from "../../logic/format/sort";
import {
  validateActivityCompletion,
  validateReplanForm,
  type PlanFormErrors,
} from "../../logic/validators/planForm";
import { parseWholeNumber } from "../../logic/validators/wholeNumber";
import { useRequest } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";
import {
  emptyRegistry,
  getEntry,
  loadTopicRegistry,
  saveTopicRegistry,
  upsertAllFromResponse,
  type TopicRegistryState,
} from "../../stores/topicRegistry";
import { NotFoundScreen } from "../shared/NotFoundScreen";
import { PlanActivities, type CompletionDraft } from "./PlanActivities";
import {
  PLAN_REQUEST_FIELDS,
  PlanFormFields,
  serverPlanFieldErrors,
  type PlanFieldValues,
} from "./PlanFormFields";

const COMPLETE_FIELDS = ["duration_minutes", "notes"];
const EMPTY_REPLAN: PlanFieldValues = { minutes: "", examDate: "", startDate: "", dailyMinutes: "" };

type LoadOutcome = { kind: "loaded"; plan: Plan } | { kind: "notFound" };
type ReplanOutcome = { kind: "updated"; plan: Plan } | { kind: "invalid"; message: string };

function errorCode(err: unknown): string | undefined {
  if (typeof err !== "object" || err === null) return undefined;
  const code = (err as { code?: unknown }).code;
  return typeof code === "string" ? code : undefined;
}

function errorStatus(err: unknown): number | undefined {
  if (typeof err !== "object" || err === null) return undefined;
  const status = (err as { status?: unknown }).status;
  return typeof status === "number" ? status : undefined;
}

function errorMessage(err: unknown): string {
  if (typeof err === "object" && err !== null) {
    const message = (err as { message?: unknown }).message;
    if (typeof message === "string" && message !== "") return message;
  }
  return "The plan could not be updated with these values.";
}

function stringList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
}

function numberOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function planStatusLabel(status: Plan["status"]): string {
  return status;
}

/** Plan with the response of a completion applied (Req 12.8, 12.9). */
export function applyCompletion(plan: Plan, response: ActivityCompletionResponse): Plan {
  const total = plan.progress.total;
  const pending = Math.max(0, response.pending_count);
  return {
    ...plan,
    status: response.plan_status,
    activities: plan.activities.map((activity) =>
      activity.id === response.activity.id ? response.activity : activity,
    ),
    progress: { total, pending, completed: Math.max(0, total - pending) },
  };
}

export function PlanDetailScreen() {
  const { planId } = useParams();
  if (planId === undefined) return <NotFoundScreen resourceType="plan" />;
  return <PlanDetail key={planId} planId={planId} />;
}

function PlanDetail({ planId }: { planId: string }) {
  const { user, getClient } = useSession();
  const userId = user?.id ?? "";
  const headingId = useId();
  const replanId = useId();

  const [plan, setPlan] = useState<Plan | null>(null);
  const [missing, setMissing] = useState(false);
  const [change, setChange] = useState<Plan["changes"]>(null);

  const [registry, setRegistry] = useState<TopicRegistryState>(() =>
    userId === "" ? emptyRegistry() : loadTopicRegistry(userId),
  );
  const registryRef = useRef(registry);
  // Topic_Registry update from a plan response (Req 7.1).
  function learnTopics(response: unknown): void {
    const next = upsertAllFromResponse(registryRef.current, response);
    registryRef.current = next;
    setRegistry(next);
    if (userId !== "") saveTopicRegistry(userId, next);
  }

  const [draft, setDraft] = useState<CompletionDraft | null>(null);
  const completionRef = useRef<{ activityId: string; body: ActivityCompleteRequest } | null>(null);

  const [replanValues, setReplanValues] = useState<PlanFieldValues>(EMPTY_REPLAN);
  const [reanalyze, setReanalyze] = useState(false);
  const [replanErrors, setReplanErrors] = useState<PlanFormErrors>({});
  const [invalidMessage, setInvalidMessage] = useState<string | null>(null);
  const replanRef = useRef<PlanUpdateRequest | null>(null);

  const loadRequest = useRequest<LoadOutcome>(`plans:load:${planId}`, async (signal) => {
    try {
      return { kind: "loaded", plan: await getClient().getPlan(planId, { signal }) };
    } catch (err) {
      if (errorStatus(err) === 404) return { kind: "notFound" };
      throw err;
    }
  });

  const completeRequest = useRequest<ActivityCompletionResponse>(
    `plans:complete:${planId}`,
    async (signal) => {
      const current = completionRef.current;
      if (current === null) throw new Error("No completion to send.");
      return getClient().completeActivity(planId, current.activityId, current.body, { signal });
    },
    { knownFields: COMPLETE_FIELDS },
  );

  const replanRequest = useRequest<ReplanOutcome>(
    `plans:replan:${planId}`,
    async (signal) => {
      const body = replanRef.current;
      if (body === null) throw new Error("No re-plan to send.");
      try {
        return { kind: "updated", plan: await getClient().updatePlan(planId, body, { signal }) };
      } catch (err) {
        if (errorCode(err) === "INVALID_PLAN_REQUEST") return { kind: "invalid", message: errorMessage(err) };
        throw err;
      }
    },
    { slowCall: true, knownFields: PLAN_REQUEST_FIELDS },
  );

  function applyLoad(outcome: LoadOutcome | undefined): void {
    if (outcome === undefined) return;
    if (outcome.kind === "notFound") {
      setMissing(true);
      return;
    }
    setPlan(outcome.plan);
    learnTopics(outcome.plan);
  }

  const loadRun = loadRequest.run;
  useEffect(() => {
    let active = true;
    void loadRun().then((outcome) => {
      if (active) applyLoad(outcome);
    });
    return () => {
      active = false;
    };
    // `applyLoad` only uses state setters and refs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loadRun]);

  const busy = completeRequest.pending || replanRequest.pending;

  /* ---------------------------- activity completion ---------------------------- */

  function openCompletion(activityId: string): void {
    completeRequest.clearError();
    setDraft({ activityId, minutes: "", notes: "", errors: {} });
  }

  function cancelCompletion(): void {
    completeRequest.clearError();
    setDraft(null);
  }

  function submitCompletion(): void {
    if (draft === null || busy || completeRequest.submitDisabled) return;
    const result = validateActivityCompletion({ actualMinutes: draft.minutes, notes: draft.notes });
    if (!result.valid) {
      setDraft({ ...draft, errors: result.errors });
      return;
    }
    setDraft({ ...draft, errors: {} });

    const body: ActivityCompleteRequest = {};
    const minutes = parseWholeNumber(draft.minutes);
    if (minutes.kind === "ok") body.duration_minutes = minutes.value;
    if (draft.notes.trim() !== "") body.notes = draft.notes;
    completionRef.current = { activityId: draft.activityId, body };
    void completeRequest.run().then(applyCompletionResult);
  }

  function applyCompletionResult(response: ActivityCompletionResponse | undefined): void {
    if (response === undefined) return;
    // `already_completed` is not an error: the activity is shown as completed (Req 12.11).
    setPlan((current) => (current === null ? current : applyCompletion(current, response)));
    setDraft(null);
  }

  /* --------------------------------- re-plan --------------------------------- */

  function submitReplan(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (busy || replanRequest.submitDisabled) return;

    const result = validateReplanForm({
      remainingMinutes: replanValues.minutes,
      examDate: replanValues.examDate,
      startDate: replanValues.startDate,
      dailyMinutes: replanValues.dailyMinutes,
    });
    setReplanErrors(result.errors);
    if (!result.valid) return;

    const body: PlanUpdateRequest = { reanalyze };
    const remaining = parseWholeNumber(replanValues.minutes);
    if (remaining.kind === "ok") body.time_available = remaining.value;
    if (replanValues.examDate.trim() !== "") body.exam_date = replanValues.examDate.trim();
    if (replanValues.startDate.trim() !== "") body.start_date = replanValues.startDate.trim();
    const daily = parseWholeNumber(replanValues.dailyMinutes);
    if (daily.kind === "ok") body.daily_minutes = daily.value;
    replanRef.current = body;

    setInvalidMessage(null);
    void replanRequest.run().then(applyReplan);
  }

  function applyReplan(outcome: ReplanOutcome | undefined): void {
    if (outcome === undefined) return;
    if (outcome.kind === "invalid") {
      // Req 12.14: show the message, keep the form values, reload the plan.
      setInvalidMessage(outcome.message);
      void loadRequest.run().then(applyLoad);
      return;
    }
    setPlan(outcome.plan);
    setChange(outcome.plan.changes ?? null);
    learnTopics(outcome.plan);
    setReplanValues(EMPTY_REPLAN);
    setReanalyze(false);
    setReplanErrors({});
    setDraft(null);
  }

  /* ---------------------------------- render ---------------------------------- */

  if (missing) return <NotFoundScreen resourceType="plan" />;

  if (plan === null) {
    return (
      <section className="page-shell page-shell--form stack stack--lg plan-detail-screen" aria-labelledby={headingId} data-testid="plan-detail-loading">
        <PageHeader
          eyebrow="Revision planning"
          title="Revision plan"
          titleProps={{ id: headingId, tabIndex: -1 }}
          description="Loading your schedule and progress."
          actions={<Link to="/plans" className={buttonClassName({ variant: "secondary" })}>Back to revision plans</Link>}
        />
        {loadRequest.pending ? <PendingIndicator label="Loading plan" /> : null}
        <ErrorBanner
          error={loadRequest.error}
          onRetry={() => void loadRequest.retry().then(applyLoad)}
          retryDisabled={loadRequest.pending}
        />
      </section>
    );
  }

  function nameForActivity(activity: Activity): string {
    if (typeof activity.topic_name === "string" && activity.topic_name.trim() !== "") return activity.topic_name;
    const entry = getEntry(registry, activity.topic_id);
    return entry ? topicLabel(entry) : activity.topic_id;
  }

  function nameForTopicId(topicId: string): string {
    const entry = getEntry(registry, topicId);
    if (entry) return topicLabel(entry);
    const fromActivity = plan?.activities.find((activity) => activity.topic_id.toLowerCase() === topicId.toLowerCase());
    return fromActivity ? nameForActivity(fromActivity) : topicId;
  }

  const active = plan.status === "active";
  const warnings = plan.warnings ?? [];
  const completeServerErrors =
    completeRequest.error?.kind === "field"
      ? {
          actualMinutes: completeRequest.error.fieldErrors.duration_minutes,
          notes: completeRequest.error.fieldErrors.notes,
        }
      : {};
  const replanServer =
    replanRequest.error?.kind === "field" ? serverPlanFieldErrors(replanRequest.error.fieldErrors) : {};
  const replanFieldErrors = {
    minutes: replanErrors.remainingMinutes ?? replanServer.minutes,
    examDate: replanErrors.examDate ?? replanServer.examDate,
    startDate: replanServer.startDate,
    dailyMinutes: replanErrors.dailyMinutes ?? replanServer.dailyMinutes,
  };

  const addedTopics = stringList(change?.topics_added);
  const removedTopics = stringList(change?.topics_removed);
  const completedMinutes = numberOrNull(change?.completed_minutes);
  const remainingMinutes = numberOrNull(change?.remaining_minutes);
  const changeRevision = numberOrNull(change?.revision);

  return (
    <section className="page-shell stack stack--lg plan-detail-screen" aria-labelledby={headingId} data-testid="plan-detail-screen">
      <PageHeader
        eyebrow="Revision planning"
        title="Revision plan"
        titleProps={{ id: headingId, tabIndex: -1 }}
        description="Follow the schedule, record completed work and update your remaining study time."
        actions={
          <>
            <span className={`badge plan-status-badge plan-status-badge--${plan.status}`} data-testid="plan-status">
              {planStatusLabel(plan.status)}
            </span>
            <Link to="/plans" className={buttonClassName({ variant: "secondary" })}>All plans</Link>
          </>
        }
      />

      <div className="plan-summary-grid" data-testid="plan-summary">
        <MetricCard label="Progress" value={`${plan.progress.completed} of ${plan.progress.total} activities completed`} data-testid="plan-progress" />
        <MetricCard label="Total study time" value={`${plan.total_minutes} min`} data-testid="plan-total-minutes" />
        <MetricCard label="Estimated completion" value={plan.estimated_completion_date ? formatLocalDate(plan.estimated_completion_date) : "none"} data-testid="plan-completion-date" />
        <MetricCard label="Revision" value={plan.revision} data-testid="plan-revision" />
      </div>

      {loadRequest.pending ? <PendingIndicator label="Reloading plan" /> : null}
      <ErrorBanner
        error={loadRequest.error}
        onRetry={() => void loadRequest.retry().then(applyLoad)}
        retryDisabled={loadRequest.pending}
      />

      {warnings.length > 0 ? (
        <SectionCard title="Warnings" headingId={`${headingId}-warnings`} className="plan-notices" data-testid="plan-warnings">
          <ul className="plan-notices__list">
            {warnings.map((warning, index) => (
              <li key={index} data-testid="plan-warning">{warning}</li>
            ))}
          </ul>
        </SectionCard>
      ) : null}

      {change !== null ? (
        <SectionCard title="Changes in this revision" headingId={`${headingId}-changes`} data-testid="plan-change-record">
          <dl className="plan-change-record">
            {changeRevision !== null ? <div><dt>Revision</dt><dd data-testid="plan-change-revision">{changeRevision}</dd></div> : null}
            <div><dt>Topics added</dt><dd data-testid="plan-change-added">{addedTopics.length === 0 ? "none" : addedTopics.map(nameForTopicId).join(", ")}</dd></div>
            <div><dt>Topics removed</dt><dd data-testid="plan-change-removed">{removedTopics.length === 0 ? "none" : removedTopics.map(nameForTopicId).join(", ")}</dd></div>
            {completedMinutes !== null ? <div><dt>Completed minutes</dt><dd data-testid="plan-change-completed-minutes">{completedMinutes}</dd></div> : null}
            {remainingMinutes !== null ? <div><dt>Remaining minutes</dt><dd data-testid="plan-change-remaining-minutes">{remainingMinutes}</dd></div> : null}
          </dl>
        </SectionCard>
      ) : null}

      <SectionCard
        title="Schedule"
        headingId={`${headingId}-activities`}
        description={active ? "Mark an activity complete when you finish it." : "This schedule is read-only."}
        data-testid="plan-schedule"
      >
        <PlanActivities
          activities={plan.activities}
          canComplete={active}
          locked={busy}
          draft={draft}
          serverErrors={completeServerErrors}
          topicName={nameForActivity}
          onOpen={openCompletion}
          onCancel={cancelCompletion}
          onDraftChange={setDraft}
          onSubmit={submitCompletion}
        />
        {completeRequest.pending ? <PendingIndicator label="Saving activity" /> : null}
        <ErrorBanner
          error={completeRequest.error}
          onRetry={() => void completeRequest.retry().then(applyCompletionResult)}
          retryDisabled={busy}
        />
      </SectionCard>

      {active ? (
        <SectionCard
          title="Update this plan"
          headingId={`${replanId}-heading`}
          description="Adjust your available time or dates when your study schedule changes."
          data-testid="plan-replan"
        >
          <form className="plan-form" onSubmit={submitReplan} noValidate aria-label="Re-plan settings">
            <PlanFormFields
              idPrefix={`${replanId}-replan`}
              values={replanValues}
              errors={replanFieldErrors}
              minutesLabel="Remaining minutes (optional, 0 to 100000)"
              onChange={setReplanValues}
              disabled={busy}
            />
            <div className="plan-replan__reanalyze-group">
              <label className="choice plan-replan__reanalyze" htmlFor={`${replanId}-reanalyze`}>
                <input
                  id={`${replanId}-reanalyze`}
                  type="checkbox"
                  checked={reanalyze}
                  disabled={busy}
                  aria-describedby={`${replanId}-reanalyze-description`}
                  onChange={(e) => setReanalyze(e.target.checked)}
                />
                <span className="choice__text">Re-analyze gaps first</span>
              </label>
              <p id={`${replanId}-reanalyze-description`} className="field__description">
                Use the latest gap report before rebuilding this schedule.
              </p>
            </div>
            <div className="action-cluster plan-form__actions">
              <Button type="submit" disabled={busy || replanRequest.submitDisabled}>Re-plan</Button>
            </div>
          </form>
          {replanRequest.pending ? (
            <PendingIndicator
              label="Updating plan"
              slowCall
              slowCallMessage={replanRequest.slowCallMessage ?? undefined}
            />
          ) : null}
          {invalidMessage !== null ? <Notice variant="error" role="alert" data-testid="plan-replan-invalid">{invalidMessage}</Notice> : null}
          <ErrorBanner
            error={replanRequest.error}
            onRetry={() => void replanRequest.retry().then(applyReplan)}
            retryDisabled={busy}
          />
        </SectionCard>
      ) : (
        <Notice variant="neutral" data-testid="plan-read-only">{`This plan is ${plan.status} and can no longer be changed.`}</Notice>
      )}
    </section>
  );
}
