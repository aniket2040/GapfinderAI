/**
 * Plan form (Req 12.1-12.4, 7.1, 5.2).
 *
 * A valid submit sends one Slow_Call (`POST /api/plans/generate`). On 201 the screen opens
 * the plan detail of the returned plan (12.3). `GAP_REPORT_NOT_FOUND` never reaches the generic
 * error table: it becomes an outcome that explains that a gap report is required and offers one
 * control. The control runs the unfiltered gap analysis and then sends the same plan request again
 * with the same form values, without further user action (12.4). The result is the new plan or the
 * new error. Invalid values send no request and keep every entered value (12.2).
 */
import { useId, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ApiError, type GapFinderClient, type Plan, type PlanGenerateRequest, type RequestOptions } from "@gapfinder/api-client";

import { withTimeout } from "../../api/withTimeout";
import { Button, buttonClassName } from "../../components/Button/Button";
import { SectionCard } from "../../components/Card/Card";
import { ErrorBanner } from "../../components/ErrorBanner";
import { Notice } from "../../components/Notice/Notice";
import { PageHeader } from "../../components/PageHeader/PageHeader";
import { PendingIndicator } from "../../components/PendingIndicator";
import { validatePlanForm, type PlanFormErrors } from "../../logic/validators/planForm";
import { parseWholeNumber } from "../../logic/validators/wholeNumber";
import { useRequest } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";
import { learnTopicsInStorage } from "./learnTopics";
import {
  PLAN_REQUEST_FIELDS,
  PlanFormFields,
  serverPlanFieldErrors,
  type PlanFieldValues,
} from "./PlanFormFields";

export const GAP_REPORT_REQUIRED_MESSAGE =
  "A gap report is required before a revision plan can be made. Build your gap report now and create the plan with the values you entered.";

const GENERATE_KEY = "plans:generate";
const RECOVER_KEY = "plans:generate-recover";

type GenerateOutcome = { kind: "created"; plan: Plan } | { kind: "gapReportNotFound" };

function codeOf(err: unknown): string | undefined {
  if (err instanceof ApiError) return err.code;
  if (typeof err !== "object" || err === null) return undefined;
  const code = (err as { code?: unknown }).code;
  return typeof code === "string" ? code : undefined;
}

/** Sends the plan request; `GAP_REPORT_NOT_FOUND` becomes an outcome. */
async function generate(
  client: GapFinderClient,
  body: PlanGenerateRequest,
  options: RequestOptions,
): Promise<GenerateOutcome> {
  try {
    return { kind: "created", plan: await client.generatePlan(body, options) };
  } catch (err) {
    if (codeOf(err) === "GAP_REPORT_NOT_FOUND") return { kind: "gapReportNotFound" };
    throw err;
  }
}

/** Request body from validated form values; empty optional fields are left out. */
function buildBody(values: PlanFieldValues): PlanGenerateRequest | null {
  const total = parseWholeNumber(values.minutes);
  if (total.kind !== "ok") return null;
  const body: PlanGenerateRequest = { time_available: total.value };
  if (values.examDate.trim() !== "") body.exam_date = values.examDate.trim();
  if (values.startDate.trim() !== "") body.start_date = values.startDate.trim();
  const daily = parseWholeNumber(values.dailyMinutes);
  if (daily.kind === "ok") body.daily_minutes = daily.value;
  return body;
}

export function PlanFormScreen() {
  const { user, getClient } = useSession();
  const userId = user?.id ?? "";
  const navigate = useNavigate();
  const headingId = useId();

  const [values, setValues] = useState<PlanFieldValues>({
    minutes: "",
    examDate: "",
    startDate: "",
    dailyMinutes: "",
  });
  const [localErrors, setLocalErrors] = useState<PlanFormErrors>({});
  const [needsGapReport, setNeedsGapReport] = useState(false);

  // The body of the last valid submit. Retry and recovery resend it unchanged.
  const bodyRef = useRef<PlanGenerateRequest | null>(null);

  const generateRequest = useRequest<GenerateOutcome>(
    GENERATE_KEY,
    async (signal) => {
      const body = bodyRef.current;
      if (body === null) throw new Error("No plan request to send.");
      return generate(getClient(), body, { signal });
    },
    { slowCall: true, knownFields: PLAN_REQUEST_FIELDS },
  );

  // Req 12.4: gap analysis, then the same plan request, in one action.
  const recoverRequest = useRequest<GenerateOutcome>(
    RECOVER_KEY,
    async (signal) => {
      const body = bodyRef.current;
      if (body === null) throw new Error("No plan request to send.");
      const analysis = await withTimeout((options) => getClient().getGapAnalysis({}, options), { signal });
      learnTopicsInStorage(userId, analysis.report);
      return withTimeout((options) => generate(getClient(), body, options), { signal });
    },
    { knownFields: PLAN_REQUEST_FIELDS },
  );

  const pending = generateRequest.pending || recoverRequest.pending;
  const error = recoverRequest.error ?? generateRequest.error;

  function apply(outcome: GenerateOutcome | undefined): void {
    if (outcome === undefined) return;
    if (outcome.kind === "created") {
      learnTopicsInStorage(userId, outcome.plan);
      navigate(`/plans/${outcome.plan.id}`);
      return;
    }
    setNeedsGapReport(true);
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (pending || generateRequest.submitDisabled) return;

    const result = validatePlanForm({
      totalMinutes: values.minutes,
      examDate: values.examDate,
      startDate: values.startDate,
      dailyMinutes: values.dailyMinutes,
    });
    setLocalErrors(result.errors);
    if (!result.valid) return;

    const body = buildBody(values);
    if (body === null) return;
    bodyRef.current = body;
    setNeedsGapReport(false);
    recoverRequest.clearError();
    void generateRequest.run().then(apply);
  }

  function handleRecover(): void {
    if (pending || recoverRequest.submitDisabled) return;
    setNeedsGapReport(false);
    generateRequest.clearError();
    void recoverRequest.run().then(apply);
  }

  function handleRetry(): void {
    setNeedsGapReport(false);
    if (recoverRequest.error !== null) void recoverRequest.retry().then(apply);
    else void generateRequest.retry().then(apply);
  }

  const server = generateRequest.error?.kind === "field" ? serverPlanFieldErrors(generateRequest.error.fieldErrors) : {};
  const errors = {
    minutes: localErrors.totalMinutes ?? server.minutes,
    examDate: localErrors.examDate ?? server.examDate,
    startDate: server.startDate,
    dailyMinutes: localErrors.dailyMinutes ?? server.dailyMinutes,
  };

  return (
    <section className="page-shell page-shell--form stack stack--lg plan-form-screen" aria-labelledby={headingId} data-testid="plan-form-screen">
      <PageHeader
        eyebrow="Revision planning"
        title="New revision plan"
        titleProps={{ id: headingId, tabIndex: -1 }}
        description="Turn your gap report and available study time into a focused schedule."
        actions={<Link to="/plans" className={buttonClassName({ variant: "secondary" })}>View revision plans</Link>}
      />

      <SectionCard
        title="Plan settings"
        headingLevel={2}
        headingId={`${headingId}-settings`}
        description="Set the total time you have available. Dates and daily minutes help shape the schedule."
        className="plan-form-card"
      >
        <form className="plan-form" onSubmit={handleSubmit} noValidate aria-label="Revision plan settings" data-testid="plan-form">
          <PlanFormFields
            idPrefix={`${headingId}-plan`}
            values={values}
            errors={errors}
            minutesLabel="Total available minutes (1 to 100000)"
            onChange={setValues}
          />
          <div className="action-cluster plan-form__actions">
            <Button type="submit" disabled={pending || generateRequest.submitDisabled}>
              Generate plan
            </Button>
          </div>
        </form>
      </SectionCard>

      {pending ? (
        <PendingIndicator
          label={recoverRequest.pending ? "Building gap report and plan" : "Generating plan"}
          slowCall
          slowCallMessage={generateRequest.slowCallMessage ?? undefined}
        />
      ) : null}

      <ErrorBanner error={error} onRetry={handleRetry} retryDisabled={pending} />

      {needsGapReport ? (
        <Notice
          variant="warning"
          title="Gap report needed"
          role="alert"
          data-testid="plan-gap-report-required"
          action={
            <Button type="button" onClick={handleRecover} disabled={pending || recoverRequest.submitDisabled}>
              Build gap report and create plan
            </Button>
          }
        >
          {GAP_REPORT_REQUIRED_MESSAGE}
        </Notice>
      ) : null}
    </section>
  );
}
