/**
 * Class_Analytics_View (Req 16.1-16.11).
 *
 * Three independent sections, each with its own request, Pending_Indicator and error:
 *  - class overview: summary and class topic list (`getClassAnalytics`);
 *  - common weak topics with misconceptions (`getClassWeakTopics`);
 *  - class report (`getClassReport`).
 * A failed section shows the Error_Presenter message with a retry control and leaves the
 * other sections as they are (Req 16.11).
 *
 * The applied Filter_Panel values come from the screen address. Class topics are keyed by
 * topic name, so the Filter_Panel hides its topic selection and any topic ids in the
 * address are not sent (Req 16.9).
 *
 * Privacy (Req 16.5-16.8): the report is requested with `include_flagged=false`. Names of
 * flagged students are requested only after the Teacher chooses to include them, and the
 * individual-data notice is rendered above the list. The choice belongs to the applied
 * filters it was made for, so applying other filters returns to the excluded report.
 */
import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { useParams } from "react-router-dom";
import type { ClassAnalytics, ClassReport, ClassTopicModel, ClassWeakTopics } from "@gapfinder/api-client";

import { ErrorBanner } from "../../components/ErrorBanner";
import { FilterPanel, useAddressFilters } from "../../components/FilterPanel";
import { LevelBadge } from "../../components/LevelBadge";
import { PendingIndicator } from "../../components/PendingIndicator";
import { orderClassTopics } from "../../logic/classes/orderClassTopics";
import { selectionsEqual, toRequestParams, type FilterSelection } from "../../logic/filters/filterCodec";
import { formatLocalDateTime } from "../../logic/format/dates";
import { formatPercentOneDecimal } from "../../logic/format/percent";
import { useRequest, type UseRequestResult } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";
import { emptyRegistry, type TopicRegistryState } from "../../stores/topicRegistry";
import { NotFoundScreen } from "../shared/NotFoundScreen";

export const NOT_ENOUGH_DATA_TEXT = "Not enough data";
export const NO_CLASS_DATA_MESSAGE =
  "The enrolled students have no quiz results yet for the applied filters.";
export const FLAGGED_PRIVACY_NOTICE =
  "This section contains individual student data. Share it only with people who are allowed to see it.";
export const NO_FLAGGED_STUDENTS_MESSAGE = "No students met the flagging criteria.";
export const FLAGGED_NOT_EVALUATED_FALLBACK = "Flagged students were not evaluated for this class.";

const NO_OP_REGISTRY_CHANGE = (): void => undefined;

function count(value: number | null | undefined): string {
  return typeof value === "number" && Number.isFinite(value) ? String(Math.trunc(value)) : "0";
}

export function ClassAnalyticsScreen() {
  const { classId } = useParams();
  if (classId === undefined || classId === "") return <NotFoundScreen resourceType="class" />;
  return <ClassAnalyticsView key={classId} classId={classId} />;
}

// ---------------------------------------------------------------------------
// Section data hook and feedback
// ---------------------------------------------------------------------------

interface Section<T> {
  request: UseRequestResult<T>;
  /** The request failed with an error that cleared itself (429 countdown) and nothing is loaded. */
  idleEmpty: boolean;
}

function useSection<T>(key: string, load: (signal: AbortSignal) => Promise<T>): Section<T> {
  const request = useRequest<T>(key, load);

  // First load, and every change of the key (class, applied filters, flagged choice).
  const { run } = request;
  useEffect(() => {
    void run();
  }, [run]);

  const ran = useRef({ key, value: false });
  if (ran.current.key !== key) ran.current = { key, value: false };
  if (request.status !== "idle") ran.current.value = true;

  const idleEmpty = ran.current.value && request.status === "idle" && request.data === null;
  return { request, idleEmpty };
}

function SectionFeedback<T>({ title, section }: { title: string; section: Section<T> }) {
  const { request, idleEmpty } = section;
  const { pending, error, retryDisabled, retry, run } = request;
  // ErrorBanner has its own retry control for 503 and unreachable server errors.
  const bannerHasRetry = error !== null && (error.kind === "serviceUnavailable" || error.kind === "network");
  return (
    <>
      {pending ? <PendingIndicator label={`Loading ${title}`} /> : null}
      <ErrorBanner error={error} onRetry={() => void retry()} retryDisabled={pending} />
      {error !== null && !bannerHasRetry ? (
        <button type="button" onClick={() => void retry()} disabled={pending || retryDisabled}>
          {`Retry ${title}`}
        </button>
      ) : null}
      {error === null && idleEmpty && !pending ? (
        <button type="button" onClick={() => void run()} disabled={retryDisabled}>
          {`Retry ${title}`}
        </button>
      ) : null}
    </>
  );
}

// ---------------------------------------------------------------------------
// Screen
// ---------------------------------------------------------------------------

function ClassAnalyticsView({ classId }: { classId: string }) {
  const { getClient } = useSession();
  const headingId = useId();

  const { selection } = useAddressFilters();
  // Class topics are keyed by name: topic ids from the address are not sent (Req 16.9).
  const params = useMemo(() => toRequestParams({ ...selection, topicIds: [] }), [selection]);
  const filtersKey = useMemo(() => JSON.stringify(params), [params]);

  // The registry is not used: the topic selection of the Filter_Panel is hidden.
  const registry = useMemo<TopicRegistryState>(() => emptyRegistry(), []);

  // The include choice is bound to the filters it was made for (Req 16.5).
  const [includeFor, setIncludeFor] = useState<string | null>(null);
  const includeFlagged = includeFor === filtersKey;

  const prefix = `class:${classId}`;
  const analytics = useSection<ClassAnalytics>(`${prefix}:analytics:${filtersKey}`, (signal) =>
    getClient().getClassAnalytics(classId, params, { signal }),
  );
  const weak = useSection<ClassWeakTopics>(`${prefix}:weak:${filtersKey}`, (signal) =>
    getClient().getClassWeakTopics(classId, { ...params, include_misconceptions: true }, { signal }),
  );
  const report = useSection<ClassReport>(`${prefix}:report:${filtersKey}:${includeFlagged}`, (signal) =>
    getClient().getClassReport(classId, { ...params, include_flagged: includeFlagged }, { signal }),
  );

  // Applying filters that are already applied does not change the address, so resend here.
  function reloadAll(): void {
    void analytics.request.run();
    void weak.request.run();
    void report.request.run();
  }
  function handleApply(applied: FilterSelection): void {
    if (selectionsEqual(applied, selection)) reloadAll();
  }
  function handleClear(): void {
    if (selectionsEqual({ topicIds: [], since: null, until: null, completedOnly: false }, selection)) reloadAll();
  }

  const missing = [analytics, weak, report].some((section) => section.request.error?.kind === "notFound");
  if (missing) return <NotFoundScreen resourceType="class" />;

  return (
    <section aria-labelledby={headingId} data-testid="class-analytics-screen">
      <h1 id={headingId} tabIndex={-1}>
        Class analytics
      </h1>

      <FilterPanel
        registry={registry}
        onRegistryChange={NO_OP_REGISTRY_CHANGE}
        onApply={handleApply}
        onClear={handleClear}
        hideTopicSelection
      />

      <OverviewSection section={analytics} />
      <WeakTopicsSection section={weak} />
      <ReportSection
        section={report}
        includeFlagged={includeFlagged}
        onInclude={() => setIncludeFor(filtersKey)}
        onExclude={() => setIncludeFor(null)}
      />
    </section>
  );
}

// ---------------------------------------------------------------------------
// Overview: summary and topic list (Req 16.1-16.3, 16.10)
// ---------------------------------------------------------------------------

function Stat({ id, label, children }: { id: string; label: string; children: ReactNode }) {
  return (
    <div data-testid={`class-summary-${id}`}>
      <dt>{label}</dt>
      <dd style={{ margin: 0, fontWeight: 600 }}>{children}</dd>
    </div>
  );
}

const STATS_STYLE = { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(9rem, 1fr))", gap: "0.5rem" } as const;

function OverviewSection({ section }: { section: Section<ClassAnalytics> }) {
  const headingId = useId();
  const data = section.request.data;
  const topics = useMemo(() => orderClassTopics(data?.topics ?? []), [data]);
  const minStudents = data?.privacy?.min_students_for_topic_stats;

  return (
    <section aria-labelledby={headingId} data-testid="class-overview">
      <h2 id={headingId}>Class overview</h2>
      <SectionFeedback title="class overview" section={section} />
      {data !== null ? (
        <>
          <dl data-testid="class-summary" style={STATS_STYLE}>
            <Stat id="enrolled" label="Students enrolled">
              {count(data.students_enrolled)}
            </Stat>
            <Stat id="with-data" label="Students with data">
              {count(data.students_with_data)}
            </Stat>
            <Stat id="participation" label="Participation">
              {formatPercentOneDecimal(data.participation_pct)}
            </Stat>
            <Stat id="overall-score" label="Overall score">
              {formatPercentOneDecimal(data.overall_score_pct)}
            </Stat>
            <Stat id="overall-level" label="Overall level">
              <LevelBadge level={data.overall_level} />
            </Stat>
          </dl>

          {data.has_data === false ? (
            <div data-testid="class-no-data">
              <p>{NO_CLASS_DATA_MESSAGE}</p>
              <p>{`Students enrolled: ${count(data.students_enrolled)}`}</p>
            </div>
          ) : (
            <section aria-label="Class topics" data-testid="class-topics">
              <ul style={{ listStyle: "none", margin: 0, padding: 0 }}>
                {topics.map((topic) => (
                  <ClassTopicItem key={topic.topic_key} topic={topic} minStudents={minStudents} />
                ))}
              </ul>
            </section>
          )}
        </>
      ) : null}
    </section>
  );
}

function ClassTopicItem({ topic, minStudents }: { topic: ClassTopicModel; minStudents: number | undefined }) {
  return (
    <li
      data-testid="class-topic"
      data-suppressed={topic.suppressed ? "true" : "false"}
      style={{ borderTop: "1px solid #bdbdbd", padding: "0.5rem 0" }}
    >
      <strong>{topic.topic_name}</strong>
      {topic.suppressed ? (
        <p data-testid="class-topic-suppressed" style={{ margin: "0.25rem 0 0" }}>
          <span>{NOT_ENOUGH_DATA_TEXT}</span>{" "}
          <span>{`Minimum students required: ${minStudents === undefined ? "not available" : count(minStudents)}`}</span>
        </p>
      ) : (
        <dl style={{ display: "flex", flexWrap: "wrap", gap: "0.25rem 1rem", margin: "0.25rem 0 0" }}>
          <div>
            <dt>Mean score</dt>
            <dd style={{ margin: 0 }}>{formatPercentOneDecimal(topic.mean_score_pct)}</dd>
          </div>
          <div>
            <dt>Level</dt>
            <dd style={{ margin: 0 }}>
              <LevelBadge level={topic.level} />
            </dd>
          </div>
          <div>
            <dt>Students with data</dt>
            <dd style={{ margin: 0 }}>{count(topic.students_with_data)}</dd>
          </div>
          <div data-testid="class-topic-mastery">
            <dt>Mastery</dt>
            <dd style={{ margin: 0 }}>
              {topic.mastery
                ? `Weak: ${count(topic.mastery.weak)}, Medium: ${count(topic.mastery.medium)}, Strong: ${count(topic.mastery.strong)}`
                : "Not available"}
            </dd>
          </div>
        </dl>
      )}
    </li>
  );
}

// ---------------------------------------------------------------------------
// Common weak topics (Req 16.4)
// ---------------------------------------------------------------------------

function WeakTopicsSection({ section }: { section: Section<ClassWeakTopics> }) {
  const headingId = useId();
  const data = section.request.data;
  return (
    <section aria-labelledby={headingId} data-testid="class-weak-topics">
      <h2 id={headingId}>Common weak topics</h2>
      <SectionFeedback title="common weak topics" section={section} />
      {data !== null ? (
        (data.topics ?? []).length === 0 ? (
          <p data-testid="class-weak-none">
            {`No topic meets the weak share threshold of ${data.weak_share_threshold_pct}%.`}
          </p>
        ) : (
          <ul style={{ listStyle: "none", margin: 0, padding: 0 }}>
            {data.topics.map((topic) => (
              <li
                key={topic.topic_key}
                data-testid="class-weak-topic"
                style={{ borderTop: "1px solid #bdbdbd", padding: "0.5rem 0" }}
              >
                <strong>{topic.topic_name}</strong>
                <dl style={{ display: "flex", flexWrap: "wrap", gap: "0.25rem 1rem", margin: "0.25rem 0 0" }}>
                  <div>
                    <dt>Weak share</dt>
                    <dd style={{ margin: 0 }}>{formatPercentOneDecimal(topic.weak_share_pct)}</dd>
                  </div>
                  <div>
                    <dt>Class mean score</dt>
                    <dd style={{ margin: 0 }}>{formatPercentOneDecimal(topic.class_mean_score_pct)}</dd>
                  </div>
                  <div>
                    <dt>Severity</dt>
                    <dd style={{ margin: 0 }} data-testid="class-weak-severity">
                      {topic.severity}
                    </dd>
                  </div>
                </dl>
                {data.include_misconceptions && (topic.misconceptions ?? []).length > 0 ? (
                  <ul aria-label={`Misconceptions in ${topic.topic_name}`} data-testid="class-misconceptions">
                    {topic.misconceptions.map((m, index) => (
                      <li key={index} data-testid="class-misconception">
                        {m.description}
                        {` (${count(m.students_affected)} ${m.students_affected === 1 ? "student" : "students"} affected)`}
                      </li>
                    ))}
                  </ul>
                ) : null}
              </li>
            ))}
          </ul>
        )
      ) : null}
    </section>
  );
}

// ---------------------------------------------------------------------------
// Class report and flagged students (Req 16.5-16.8)
// ---------------------------------------------------------------------------

interface ReportSectionProps {
  section: Section<ClassReport>;
  includeFlagged: boolean;
  onInclude: () => void;
  onExclude: () => void;
}

function ReportSection({ section, includeFlagged, onInclude, onExclude }: ReportSectionProps) {
  const headingId = useId();
  const { request } = section;
  const data = request.data;
  // Names are shown only for a response that was requested with flagged students included.
  const flagged = includeFlagged && data !== null && data.include_flagged === true ? (data.flagged_students ?? null) : null;

  return (
    <section aria-labelledby={headingId} data-testid="class-report">
      <h2 id={headingId}>Class report</h2>
      <SectionFeedback title="class report" section={section} />

      {data !== null ? (
        <>
          <p data-testid="class-report-name">{data.class_name}</p>
          {data.generated_at ? (
            <p data-testid="class-report-generated">{`Generated: ${formatLocalDateTime(data.generated_at)}`}</p>
          ) : null}
          <dl data-testid="class-report-summary" style={STATS_STYLE}>
            <Stat id="report-topics" label="Topics analyzed">
              {count(data.summary?.topics_analyzed)}
            </Stat>
            <Stat id="report-suppressed" label="Topics with too little data">
              {count(data.summary?.topics_suppressed)}
            </Stat>
            <Stat id="report-weak" label="Common weak topics">
              {count(data.summary?.common_weak_topic_count)}
            </Stat>
          </dl>
        </>
      ) : null}

      <section aria-label="Flagged students" data-testid="class-flagged">
        {includeFlagged ? (
          <button type="button" onClick={onExclude}>
            Hide flagged students
          </button>
        ) : (
          <>
            <p>Flagged students are not included in this report.</p>
            <button type="button" onClick={onInclude} disabled={request.pending}>
              Include flagged students
            </button>
          </>
        )}

        {flagged !== null ? (
          <>
            <p role="note" data-testid="class-flagged-notice">
              {FLAGGED_PRIVACY_NOTICE}
            </p>
            {flagged.evaluated ? (
              flagged.students.length === 0 ? (
                <p data-testid="class-flagged-empty">{NO_FLAGGED_STUDENTS_MESSAGE}</p>
              ) : (
                <ul style={{ listStyle: "none", margin: 0, padding: 0 }}>
                  {flagged.students.map((student) => (
                    <li
                      key={student.student_id}
                      data-testid="class-flagged-student"
                      style={{ borderTop: "1px solid #bdbdbd", padding: "0.5rem 0" }}
                    >
                      <strong>{student.full_name}</strong>
                      <dl style={{ display: "flex", flexWrap: "wrap", gap: "0.25rem 1rem", margin: "0.25rem 0 0" }}>
                        <div>
                          <dt>Overall score</dt>
                          <dd style={{ margin: 0 }}>{formatPercentOneDecimal(student.overall_score_pct)}</dd>
                        </div>
                        <div>
                          <dt>Class average</dt>
                          <dd style={{ margin: 0 }}>{formatPercentOneDecimal(student.class_average_pct)}</dd>
                        </div>
                        <div>
                          <dt>Gap</dt>
                          <dd style={{ margin: 0 }}>{formatPercentOneDecimal(student.gap_pct)}</dd>
                        </div>
                      </dl>
                    </li>
                  ))}
                </ul>
              )
            ) : (
              <p data-testid="class-flagged-reason">
                {flagged.reason && flagged.reason.trim() !== "" ? flagged.reason : FLAGGED_NOT_EVALUATED_FALLBACK}
              </p>
            )}
          </>
        ) : null}
      </section>
    </section>
  );
}
