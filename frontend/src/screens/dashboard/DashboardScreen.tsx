/**
 * Dashboard_View (Req 14.1-14.15, 7.1).
 *
 * Four independent section requests (overview, topics, trends, insights), each with the
 * applied Filter_Panel values read from the screen address. Every section has its own
 * Pending_Indicator, its own error with a retry that resends only that request, and keeps
 * showing the last data of its own request when a later request fails.
 *
 * Request keys include the applied filters, so a new filter selection starts four fresh
 * requests and abandons the old ones. Reapplying the same filters resends the four
 * requests under the same keys.
 *
 * Focus reload (Req 14.13, 14.14): when the window regains focus and more than 60 seconds
 * passed since the last successful load, each section sends a second, silent request
 * (own request key). Its result replaces the shown data when it is newer. Its failure
 * is never shown, so the data of the last successful load stays.
 */
import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import type {
  DashboardInsights,
  DashboardOverview,
  DashboardTopics,
  DashboardTrends,
  GapFinderClient,
  ImprovementSummaryModel,
  InsightModel,
  TopicSummaryModel,
} from "@gapfinder/api-client";

import { buttonClassName } from "../../components/Button";
import { ErrorBanner } from "../../components/ErrorBanner";
import { FilterPanel, useAddressFilters } from "../../components/FilterPanel";
import { LEVEL_LABELS, LevelBadge, type LevelKey } from "../../components/LevelBadge";
import { LineChart } from "../../components/LineChart";
import { PageHeader } from "../../components/PageHeader";
import { PendingIndicator } from "../../components/PendingIndicator";
import { ProgressSteps } from "../../components/ProgressSteps/ProgressSteps";
import { Skeleton } from "../../components/Skeleton/Skeleton";
import type { PresentedError } from "../../errors/presentError";
import { EMPTY_SELECTION, selectionsEqual, toRequestParams, type FilterSelection } from "../../logic/filters/filterCodec";
import { formatPercentOneDecimal } from "../../logic/format/percent";
import { topicLabel } from "../../logic/format/sort";
import { useRequest } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";
import {
  emptyRegistry,
  loadTopicRegistry,
  saveTopicRegistry,
  upsertAllFromResponse,
  type TopicRegistryState,
} from "../../stores/topicRegistry";

/** Placeholder for a value that is null in the response (Req 14.2). */
export const PLACEHOLDER = "—";
/** Req 14.3. */
export const STUDY_NOT_TRACKED_NOTE = "Study time is not tracked.";
/** Req 14.9. */
export const NO_INSIGHTS_NOTE = "No insights.";
/** Req 14.13: a focus reload happens only when the last successful load is older than this. */
export const FOCUS_RELOAD_AFTER_MS = 60_000;

export const LEVEL_ORDER: readonly LevelKey[] = ["weak", "medium", "strong", "insufficient_data"];

const TREND_LABELS: Readonly<Record<string, string>> = {
  improving: "Improving",
  declining: "Declining",
  stable: "Stable",
  insufficient_data: "Insufficient data",
};

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

function isNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

export function formatCount(value: number | null | undefined): string {
  return isNumber(value) ? String(value) : PLACEHOLDER;
}

export function formatScore(value: number | null | undefined): string {
  return formatPercentOneDecimal(value, PLACEHOLDER);
}

/** Change in percentage points with an explicit sign, e.g. "+3.0%". */
export function formatChange(value: number | null | undefined): string {
  if (!isNumber(value)) return PLACEHOLDER;
  return `${value > 0 ? "+" : ""}${value.toFixed(1)}%`;
}

export function formatTrendDirection(direction: string | null | undefined): string {
  if (typeof direction !== "string" || direction === "") return PLACEHOLDER;
  return TREND_LABELS[direction] ?? PLACEHOLDER;
}

/** Share of `count` in `total` as a one-decimal percentage (Req 14.4). */
export function levelPercentage(count: number, total: number): string {
  return formatPercentOneDecimal(total > 0 ? (count / total) * 100 : 0);
}

/** Topics in ascending order of score percentage (Req 14.5). Stable, input unchanged. */
export function sortTopicsByScore(topics: readonly TopicSummaryModel[]): TopicSummaryModel[] {
  return topics
    .map((topic, index) => ({ topic, index }))
    .sort((a, b) => a.topic.score_pct - b.topic.score_pct || a.index - b.index)
    .map((x) => x.topic);
}

/** Insights in ascending order of priority, 1 first (Req 14.9). Stable, input unchanged. */
export function sortInsights(insights: readonly InsightModel[]): InsightModel[] {
  return insights
    .map((insight, index) => ({ insight, index }))
    .sort((a, b) => a.insight.priority - b.insight.priority || a.index - b.index)
    .map((x) => x.insight);
}

function topicName(ref: { topic_id: string; topic_name?: string | null }): string {
  return topicLabel({ id: ref.topic_id, name: ref.topic_name });
}

// ---------------------------------------------------------------------------
// Section data hook
// ---------------------------------------------------------------------------

interface Stamped<T> {
  data: T;
  loadedAt: number;
}

interface DashboardSection<T> {
  /** Newest successful data of this section, or `null`. */
  data: T | null;
  loadedAt: number | null;
  pending: boolean;
  error: PresentedError | null;
  /** The request failed with an error that cleared itself (429 countdown) and nothing is loaded. */
  idleEmpty: boolean;
  retryDisabled: boolean;
  /** Sends the request again with the current filters. */
  reload: () => void;
  /** Resends only this request with the input of the last run. */
  retry: () => void;
  /** Focus reload: errors are not shown and the shown data stays when it fails. */
  reloadSilently: () => Promise<void>;
}

function useDashboardSection<T>(
  name: string,
  filtersKey: string,
  load: (signal: AbortSignal) => Promise<T>,
): DashboardSection<T> {
  const stamped = async (signal: AbortSignal): Promise<Stamped<T>> => ({
    data: await load(signal),
    loadedAt: Date.now(),
  });
  const mainKey = `dashboard:${name}:${filtersKey}`;
  const main = useRequest<Stamped<T>>(mainKey, stamped);
  const silent = useRequest<Stamped<T>>(`dashboard:${name}:silent:${filtersKey}`, stamped);

  // First load, and every change of the applied filters (the key changes with them).
  const { run } = main;
  useEffect(() => {
    void run();
  }, [run]);

  const ran = useRef({ key: mainKey, value: false });
  if (ran.current.key !== mainKey) ran.current = { key: mainKey, value: false };
  if (main.status !== "idle") ran.current.value = true;

  const shown =
    main.data !== null && silent.data !== null
      ? silent.data.loadedAt > main.data.loadedAt
        ? silent.data
        : main.data
      : (main.data ?? silent.data);

  return {
    data: shown?.data ?? null,
    loadedAt: shown?.loadedAt ?? null,
    pending: main.pending,
    error: main.error,
    idleEmpty: ran.current.value && main.status === "idle" && shown === null,
    retryDisabled: main.retryDisabled,
    reload: () => void main.run(),
    retry: () => void main.retry(),
    reloadSilently: async () => {
      if (main.pending || silent.pending) return;
      const result = await silent.run();
      // A newer successful load supersedes an earlier error of the main request.
      if (result !== undefined) main.clearError();
    },
  };
}

// ---------------------------------------------------------------------------
// Presentation
// ---------------------------------------------------------------------------

interface SectionFrameProps {
  title: string;
  testId: string;
  section: Pick<DashboardSection<unknown>, "pending" | "error" | "idleEmpty" | "retryDisabled" | "retry" | "data">;
  /** Section content is replaced by the getting-started panel (Req 14.11). */
  suppressed: boolean;
  children: ReactNode;
}

function SectionFrame({ title, testId, section, suppressed, children }: SectionFrameProps) {
  const headingId = useId();
  const { pending, error, idleEmpty, retryDisabled, retry, data } = section;
  const showsContent = !suppressed && data !== null;
  if (!pending && error === null && !idleEmpty && !showsContent) return null;

  // ErrorBanner has its own retry control for 503 and unreachable server errors.
  const bannerHasRetry = error !== null && (error.kind === "serviceUnavailable" || error.kind === "network");

  return (
    <section aria-labelledby={headingId} data-testid={testId} className="card section-card dashboard-section">
      <header className="section-card__header">
        <div className="section-card__heading">
          <h2 id={headingId}>{title}</h2>
        </div>
      </header>
      <div className="section-card__body">
        {pending ? <PendingIndicator label={`Loading ${title.toLowerCase()}`} /> : null}
        {pending && !showsContent && !suppressed ? <Skeleton variant="block" /> : null}
        <ErrorBanner error={error} onRetry={retry} retryDisabled={pending} />
        {error !== null && !bannerHasRetry ? (
          <button
            type="button"
            className={buttonClassName({ variant: "secondary" })}
            onClick={retry}
            disabled={pending || retryDisabled}
          >
            {`Retry ${title.toLowerCase()}`}
          </button>
        ) : null}
        {error === null && idleEmpty && !pending ? (
          <button
            type="button"
            className={buttonClassName({ variant: "secondary" })}
            onClick={retry}
            disabled={retryDisabled}
          >
            {`Retry ${title.toLowerCase()}`}
          </button>
        ) : null}
        {showsContent ? children : null}
      </div>
    </section>
  );
}

function GettingStartedPanel() {
  return (
    <section aria-labelledby="dashboard-getting-started-heading" data-testid="dashboard-getting-started" className="card section-card dashboard-journey">
      <header className="section-card__header">
        <div className="section-card__heading">
          <h2 id="dashboard-getting-started-heading">Start your study journey</h2>
          <p className="section-card__description">Follow these steps to turn your materials into useful feedback.</p>
        </div>
      </header>
      <div className="section-card__body">
        <ProgressSteps current="upload" />
        <p className="dashboard-journey__message">Upload study material to unlock your first diagnostic quiz.</p>
        <div className="action-cluster">
          <Link to="/materials" className={buttonClassName({ variant: "primary" })}>
            Upload material
          </Link>
          <Link to="/quizzes" className={buttonClassName({ variant: "secondary" })}>
            Generate quiz
          </Link>
        </div>
      </div>
    </section>
  );
}

interface CardProps {
  id: string;
  label: string;
  value: string;
  note?: string;
}

function OverviewCard({ id, label, value, note }: CardProps) {
  return (
    <div data-testid={`dashboard-card-${id}`} className="card metric-card">
      <dt className="metric-card__label">{label}</dt>
      {value !== "" ? <dd className="metric-card__value">{value}</dd> : null}
      {note !== undefined ? <dd className="metric-card__hint">{note}</dd> : null}
    </div>
  );
}

function OverviewCards({ overview }: { overview: DashboardOverview }) {
  const { performance, attention, study } = overview;
  const trackingOff = study?.tracking_enabled === false;
  return (
    <dl className="grid grid--metrics dashboard-metric-grid">
      <OverviewCard id="overall-score" label="Overall score" value={formatScore(performance?.overall_score_pct)} />
      <OverviewCard id="total-answered" label="Questions answered" value={formatCount(performance?.total_answered)} />
      <OverviewCard id="attempts" label="Attempts" value={formatCount(performance?.attempts)} />
      <OverviewCard id="overall-change" label="Overall change" value={formatChange(performance?.overall_change_pct)} />
      <OverviewCard
        id="trend-direction"
        label="Trend direction"
        value={formatTrendDirection(performance?.overall_trend?.direction)}
      />
      <OverviewCard id="needs-attention" label="Topics needing attention" value={formatCount(attention?.needs_attention)} />
      {trackingOff ? (
        <OverviewCard id="study-minutes" label="Total study minutes" value="" note={STUDY_NOT_TRACKED_NOTE} />
      ) : (
        <OverviewCard
          id="study-minutes"
          label="Total study minutes"
          value={isNumber(study?.total_study_minutes) ? `${study.total_study_minutes} min` : PLACEHOLDER}
        />
      )}
    </dl>
  );
}

function LevelLists({ topics }: { topics: DashboardTopics }) {
  const total = isNumber(topics.total_topics) ? topics.total_topics : 0;
  return (
    <div className="dashboard-levels">
      {LEVEL_ORDER.map((level) => {
        const list = sortTopicsByScore(topics.levels?.[level] ?? []);
        const count = isNumber(topics.counts?.[level]) ? topics.counts[level] : list.length;
        return (
          <section key={level} aria-label={LEVEL_LABELS[level]} data-testid={`dashboard-level-${level}`} className="dashboard-level-group">
            <header className="dashboard-level-group__header">
              <h3>
                <LevelBadge level={level} />
              </h3>
              <p data-testid={`dashboard-level-${level}-summary`} className="dashboard-level-group__summary">
                {`${count} ${count === 1 ? "topic" : "topics"}, ${levelPercentage(count, total)}`}
              </p>
            </header>
            {list.length === 0 ? (
              <p className="dashboard-empty-copy">No topics.</p>
            ) : (
              <ul className="data-list dashboard-topic-list">
                {list.map((topic) => (
                  <li key={topic.topic_id} data-testid="dashboard-topic" className="data-list__row">
                    <div className="data-list__main">
                      <span className="data-list__primary">{topicName(topic)}</span>
                      <span className="data-list__meta">{`${formatScore(topic.score_pct)} · ${topic.answered} answered`}</span>
                    </div>
                    {topic.low_confidence === true ? (
                      <span data-testid="low-confidence-marker" className="badge dashboard-low-confidence">
                        Low confidence
                      </span>
                    ) : null}
                  </li>
                ))}
              </ul>
            )}
          </section>
        );
      })}
    </div>
  );
}

function TrendCharts({ trends }: { trends: DashboardTrends }) {
  const baseId = useId();
  const [selected, setSelected] = useState<string[]>([]);
  const topics = trends.topics ?? [];
  const available = new Set(topics.map((t) => t.topic_id));
  const active = selected.filter((id) => available.has(id));

  function toggle(id: string, checked: boolean): void {
    setSelected((current) => {
      const without = current.filter((value) => value !== id);
      return checked ? [...without, id] : without;
    });
  }

  return (
    <div className="dashboard-trends stack stack--lg">
      <LineChart label="Overall score" points={trends.overall?.points ?? []} referenceValue={trends.target_score_pct} />

      <fieldset data-testid="dashboard-trend-topics" className="fieldset dashboard-trend-topics">
        <legend className="fieldset__legend">Compare topic trends</legend>
        {topics.length === 0 ? (
          <p className="dashboard-empty-copy">No topic trends yet.</p>
        ) : (
          <ul className="dashboard-trend-topics__list">
            {topics.map((topic) => {
              const controlId = `${baseId}-${topic.topic_id}`;
              return (
                <li key={topic.topic_id}>
                  <label htmlFor={controlId} className="choice">
                    <input
                      id={controlId}
                      type="checkbox"
                      checked={active.includes(topic.topic_id)}
                      onChange={(e) => toggle(topic.topic_id, e.target.checked)}
                    />
                    <span>{topicName(topic)}</span>
                  </label>
                </li>
              );
            })}
          </ul>
        )}
      </fieldset>

      {topics
        .filter((topic) => active.includes(topic.topic_id))
        .map((topic) => (
          <div key={topic.topic_id} data-testid="dashboard-topic-chart" className="dashboard-topic-chart">
            <LineChart label={`${topicName(topic)} score`} points={topic.points ?? []} referenceValue={trends.target_score_pct} />
          </div>
        ))}
    </div>
  );
}

function ImprovementBlock({ summary }: { summary: ImprovementSummaryModel | null | undefined }) {
  const improved = summary?.most_improved_topic ?? null;
  const declined = summary?.most_declined_topic ?? null;
  if (improved === null && declined === null) return null;
  return (
    <section aria-labelledby="dashboard-improvement-heading" data-testid="dashboard-improvement" className="card section-card dashboard-improvement">
      <header className="section-card__header">
        <div className="section-card__heading">
          <h2 id="dashboard-improvement-heading">Improvement summary</h2>
        </div>
      </header>
      <ul className="data-list dashboard-improvement__list">
        {improved !== null ? (
          <li data-testid="dashboard-most-improved" className="data-list__row">
            <span className="data-list__primary">Most improved</span>
            <span className="data-list__meta">{topicName(improved)}</span>
          </li>
        ) : null}
        {declined !== null ? (
          <li data-testid="dashboard-most-declined" className="data-list__row">
            <span className="data-list__primary">Most declined</span>
            <span className="data-list__meta">{topicName(declined)}</span>
          </li>
        ) : null}
      </ul>
    </section>
  );
}

function InsightList({ insights }: { insights: DashboardInsights }) {
  const sorted = sortInsights(insights.insights ?? []);
  if (sorted.length === 0) return <p data-testid="dashboard-no-insights" className="dashboard-empty-copy">{NO_INSIGHTS_NOTE}</p>;
  return (
    <ol className="data-list dashboard-insight-list">
      {sorted.map((insight, index) => (
        <li key={`${insight.priority}-${index}`} data-testid="dashboard-insight" className="data-list__row">
          <div className="data-list__main">
            <span className="data-list__primary">{insight.message}</span>
            {typeof insight.topic_name === "string" && insight.topic_name !== "" ? (
              <span className="data-list__meta">{insight.topic_name}</span>
            ) : null}
          </div>
          <span className="badge dashboard-insight__severity">{`Severity: ${insight.severity}`}</span>
        </li>
      ))}
    </ol>
  );
}

// ---------------------------------------------------------------------------
// Screen
// ---------------------------------------------------------------------------

function fetchFor(client: GapFinderClient, params: ReturnType<typeof toRequestParams>) {
  return {
    overview: (signal: AbortSignal) => client.getDashboardOverview(params, { signal }),
    topics: (signal: AbortSignal) => client.getDashboardTopics(params, { signal }),
    trends: (signal: AbortSignal) => client.getDashboardTrends(params, { signal }),
    insights: (signal: AbortSignal) => client.getDashboardInsights(params, { signal }),
  };
}

export function DashboardScreen() {
  const { user, getClient } = useSession();
  const userId = user?.id ?? "";
  const headingId = useId();

  const { selection } = useAddressFilters();
  const params = useMemo(() => toRequestParams(selection), [selection]);
  const filtersKey = useMemo(() => JSON.stringify(params), [params]);

  const [registry, setRegistry] = useState<TopicRegistryState>(() =>
    userId === "" ? emptyRegistry() : loadTopicRegistry(userId),
  );
  const registryRef = useRef(registry);

  function updateRegistry(next: TopicRegistryState): void {
    registryRef.current = next;
    setRegistry(next);
    if (userId !== "") saveTopicRegistry(userId, next);
  }

  const fetchers = fetchFor(getClient(), params);
  const overview = useDashboardSection<DashboardOverview>("overview", filtersKey, fetchers.overview);
  const topics = useDashboardSection<DashboardTopics>("topics", filtersKey, fetchers.topics);
  const trends = useDashboardSection<DashboardTrends>("trends", filtersKey, fetchers.trends);
  const insights = useDashboardSection<DashboardInsights>("insights", filtersKey, fetchers.insights);

  // Topic_Registry updates from every dashboard response (Req 7.1).
  useEffect(() => {
    if (overview.data !== null) updateRegistry(upsertAllFromResponse(registryRef.current, overview.data));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [overview.data]);
  useEffect(() => {
    if (topics.data !== null) updateRegistry(upsertAllFromResponse(registryRef.current, topics.data));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [topics.data]);
  useEffect(() => {
    if (trends.data !== null) updateRegistry(upsertAllFromResponse(registryRef.current, trends.data));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [trends.data]);
  useEffect(() => {
    if (insights.data !== null) updateRegistry(upsertAllFromResponse(registryRef.current, insights.data));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [insights.data]);

  const sections = [overview, topics, trends, insights];

  function reloadAll(): void {
    for (const section of sections) section.reload();
  }

  // Focus reload (Req 14.13, 14.14). The handler reads the latest render through a ref.
  const mountedAt = useRef(Date.now());
  const focusReload = useRef<() => void>(() => undefined);
  focusReload.current = () => {
    const loaded = sections.map((s) => s.loadedAt).filter((t): t is number => t !== null);
    const lastSuccess = Math.max(mountedAt.current, ...loaded);
    if (Date.now() - lastSuccess <= FOCUS_RELOAD_AFTER_MS) return;
    for (const section of sections) void section.reloadSilently();
  };
  useEffect(() => {
    const onFocus = (): void => focusReload.current();
    const onVisibility = (): void => {
      if (document.visibilityState === "visible") focusReload.current();
    };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, []);

  // Applying or clearing filters that equal the applied ones does not change the address,
  // so the requests are resent here. A changed selection changes the keys and reloads.
  function handleApply(applied: FilterSelection): void {
    if (selectionsEqual(applied, selection)) reloadAll();
  }
  function handleClear(): void {
    if (selectionsEqual(EMPTY_SELECTION, selection)) reloadAll();
  }

  const noData = [overview.data, topics.data, trends.data, insights.data].some((d) => d !== null && d.has_data === false);
  const improvement = trends.data?.improvement_summary ?? overview.data?.improvement;

  return (
    <section aria-labelledby={headingId} data-testid="dashboard-screen" className="page-shell dashboard-screen stack stack--lg">
      <PageHeader
        eyebrow="Study progress"
        title="Dashboard"
        description="See what to practise next and how your understanding changes over time."
        titleProps={{ id: headingId, tabIndex: -1 }}
      />

      <details className="dashboard-filters">
        <summary>Filters</summary>
        <FilterPanel
          registry={registry}
          onRegistryChange={updateRegistry}
          onApply={handleApply}
          onClear={handleClear}
        />
      </details>

      {noData ? <GettingStartedPanel /> : null}

      <SectionFrame title="Overview" testId="dashboard-overview" section={overview} suppressed={noData}>
        {overview.data !== null ? <OverviewCards overview={overview.data} /> : null}
      </SectionFrame>

      <SectionFrame title="Topics needing attention" testId="dashboard-topics" section={topics} suppressed={noData}>
        {topics.data !== null ? <LevelLists topics={topics.data} /> : null}
      </SectionFrame>

      <SectionFrame title="Trends" testId="dashboard-trends" section={trends} suppressed={noData}>
        {trends.data !== null ? <TrendCharts trends={trends.data} /> : null}
      </SectionFrame>

      {noData ? null : <ImprovementBlock summary={improvement} />}

      <SectionFrame title="Insights" testId="dashboard-insights" section={insights} suppressed={noData}>
        {insights.data !== null ? <InsightList insights={insights.data} /> : null}
      </SectionFrame>
    </section>
  );
}
