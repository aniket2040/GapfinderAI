/**
 * Gap_Report_View (Req 10.1-10.13, 7.1).
 *
 * Analysis and trend requests run in parallel for the applied address filters. The screen keeps
 * successful data visible when a refresh fails, while the presentation uses the shared minimalist
 * page, toolbar, metric, notice, and responsive-table patterns.
 */
import { useEffect, useId, useMemo, useRef, useState, type CSSProperties } from "react";
import { Link, useSearchParams } from "react-router-dom";
import type { GapAnalysisResponse, GapReportFilters, GapTrendsResponse, TopicGapResponse } from "@gapfinder/api-client";

import { buttonClassName, Button } from "../../components/Button";
import { Citations } from "../../components/Citations";
import { EmptyState } from "../../components/EmptyState";
import { FilterPanel, useAddressFilters, withoutFilterKeys } from "../../components/FilterPanel";
import { LevelBadge } from "../../components/LevelBadge";
import { Notice } from "../../components/Notice";
import { PageHeader } from "../../components/PageHeader";
import { PendingIndicator } from "../../components/PendingIndicator";
import { SectionCard } from "../../components/Card";
import { Skeleton } from "../../components/Skeleton";
import { encode, selectionsEqual, toRequestParams, type FilterSelection } from "../../logic/filters/filterCodec";
import { formatLocalDateTime } from "../../logic/format/dates";
import { topicLabel } from "../../logic/format/sort";
import {
  cacheSourceLabel,
  formatScoreOrNone,
  groupTopicsByLevel,
  parseGapTopics,
  parseRecommendations,
  sortRecommendations,
} from "../../logic/gaps/gapReport";
import { useSession } from "../../session/SessionProvider";
import {
  emptyRegistry,
  getEntry,
  loadTopicRegistry,
  saveTopicRegistry,
  upsertAllFromResponse,
  type TopicRegistryState,
} from "../../stores/topicRegistry";
import { GapRequestFailure, useGapRequest } from "./gapRequest";
import { TopicDetailPanel } from "./TopicDetailPanel";

/** Req 10.9. */
export const NO_DATA_MESSAGE =
  "A gap report needs answered quiz questions. Take a quiz first, then come back to see your gaps.";
/** Req 10.4. */
export const NO_RECOMMENDATIONS_MESSAGE = "No recommendations";
export const STALE_REPORT_NOTICE = "Showing the report that was loaded before. It was built with the filters listed above.";

interface ShownReport {
  response: GapAnalysisResponse;
  /** Applied filters the response belongs to. */
  filtersKey: string;
}

function describeFilters(filters: GapReportFilters | null | undefined): string {
  if (filters === null || filters === undefined) return "All topics, no date limits";
  const count = filters.topic_ids?.length ?? 0;
  const parts = [count === 0 ? "All topics" : `${count} ${count === 1 ? "topic" : "topics"} selected`];
  if (filters.since) parts.push(`from ${formatLocalDateTime(filters.since)}`);
  if (filters.until) parts.push(`until ${formatLocalDateTime(filters.until)}`);
  if (filters.completed_only === true) parts.push("completed attempts only");
  return parts.join(", ");
}

function wholeNumber(value: number | null | undefined): string {
  return typeof value === "number" && Number.isFinite(value) ? String(Math.trunc(value)) : "0";
}

function Warnings({ warnings, testId }: { warnings: readonly string[] | null | undefined; testId: string }) {
  if (!warnings || warnings.length === 0) return null;
  return (
    <div className="gap-report__warnings">
      {warnings.map((warning, index) => (
        <Notice key={index} variant="warning" role="status" title="Report warning" data-testid={testId}>
          {warning}
        </Notice>
      ))}
    </div>
  );
}

function ScoreMeter({ score }: { score: number | null | undefined }) {
  if (typeof score !== "number" || !Number.isFinite(score)) return <span>No score yet</span>;
  const bounded = Math.min(100, Math.max(0, score));
  return (
    <span className="gap-score-meter" aria-label={`${formatScoreOrNone(score)} score`}>
      <span className="gap-score-meter__track" aria-hidden="true">
        <span className="gap-score-meter__fill" style={{ width: `${bounded}%` } as CSSProperties} />
      </span>
      <span>{formatScoreOrNone(score)}</span>
    </span>
  );
}

export function GapReportScreen() {
  const { user, getClient } = useSession();
  const userId = user?.id ?? "";
  const headingId = useId();
  const [, setSearchParams] = useSearchParams();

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
  // Topic_Registry update from a gap analysis, trend or topic detail response (Req 7.1).
  function learnTopics(response: unknown): void {
    updateRegistry(upsertAllFromResponse(registryRef.current, response));
  }

  const [report, setReport] = useState<ShownReport | null>(null);
  const [trendsShown, setTrendsShown] = useState<GapTrendsResponse | null>(null);
  const [selectedTopicId, setSelectedTopicId] = useState<string | null>(null);

  const analysis = useGapRequest<GapAnalysisResponse>(
    `gaps:analysis:${filtersKey}`,
    (signal) => getClient().getGapAnalysis(params, { signal }),
    { slowCall: true },
  );
  const recompute = useGapRequest<GapAnalysisResponse>(
    `gaps:recompute:${filtersKey}`,
    (signal) => getClient().getGapAnalysis({ ...params, refresh: true }, { signal }),
    { slowCall: true },
  );
  const trends = useGapRequest<GapTrendsResponse>(`gaps:trends:${filtersKey}`, (signal) =>
    getClient().getGapTrends(params, { signal }),
  );

  function adoptReport(result: Promise<GapAnalysisResponse | undefined>): Promise<GapAnalysisResponse | undefined> {
    return result.then((response) => {
      if (response !== undefined) {
        setReport({ response, filtersKey });
        learnTopics(response.report);
      }
      return response;
    });
  }
  function adoptTrends(result: Promise<GapTrendsResponse | undefined>): Promise<GapTrendsResponse | undefined> {
    return result.then((response) => {
      if (response !== undefined) {
        setTrendsShown(response);
        learnTopics(response);
      }
      return response;
    });
  }

  // Req 10.1: both requests start together on open and whenever the applied filters change.
  const analysisRun = analysis.run;
  const trendsRun = trends.run;
  useEffect(() => {
    void adoptReport(analysisRun());
    void adoptTrends(trendsRun());
    // The closures read `filtersKey`, which changes together with both `run` functions.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysisRun, trendsRun]);

  function reloadAll(): void {
    void adoptReport(analysis.run());
    void adoptTrends(trends.run());
  }

  // Applying the filters that are already applied does not change the address, so resend here.
  function handleApply(applied: FilterSelection): void {
    if (selectionsEqual(applied, selection)) reloadAll();
  }
  function handleClear(): void {
    if (selectionsEqual({ topicIds: [], since: null, until: null, completedOnly: false }, selection)) reloadAll();
  }

  /** Req 10.12: removes the topic ids from the address and keeps the other filters. */
  function clearTopicSelection(): void {
    setSearchParams((previous) => {
      const next = withoutFilterKeys(previous);
      for (const [key, value] of Object.entries(encode({ ...selection, topicIds: [] }))) next.set(key, value);
      return next;
    });
  }

  function handleRecompute(): void {
    void adoptReport(recompute.run());
  }

  const body = report?.response.report ?? null;
  const topics = useMemo(() => parseGapTopics(body?.topics), [body]);
  const groups = useMemo(() => groupTopicsByLevel(topics), [topics]);
  const recommendations = useMemo(
    () => sortRecommendations(parseRecommendations(body?.recommendations)),
    [body],
  );

  function nameFor(topicId: string, name?: string | null): string {
    if (typeof name === "string" && name.trim() !== "") return name;
    const entry = getEntry(registry, topicId);
    return entry ? topicLabel(entry) : topicId;
  }

  const generatedAt = body?.generated_at ?? report?.response.cache?.generated_at ?? null;
  const showsOtherFilters = report !== null && report.filtersKey !== filtersKey;
  const hasData = body?.has_data !== false;
  const summary = body?.summary;
  const selectedTopicName = selectedTopicId === null ? "" : nameFor(selectedTopicId);

  return (
    <section aria-labelledby={headingId} data-testid="gap-report-screen" className="page-shell page-shell--wide gap-report stack stack--lg">
      <PageHeader
        eyebrow="Diagnostic feedback"
        title="Gap report"
        description="Review the topics that need attention, then use the recommendations to plan your next study session."
        titleProps={{ id: headingId, tabIndex: -1 }}
        actions={
          <Button type="button" variant="secondary" onClick={handleRecompute} disabled={recompute.submitDisabled || analysis.pending}>
            Recompute
          </Button>
        }
      />

      <details className="gap-report__filters">
        <summary>Filters</summary>
        <FilterPanel registry={registry} onRegistryChange={updateRegistry} onApply={handleApply} onClear={handleClear} />
      </details>

      {analysis.pending ? (
        <div className="gap-report__loading">
          <PendingIndicator label="Loading gap report" slowCall slowCallMessage={analysis.slowCallMessage ?? undefined} />
          {report === null ? <Skeleton variant="block" /> : null}
        </div>
      ) : null}
      {recompute.pending ? (
        <PendingIndicator
          label="Recomputing gap report"
          slowCall
          slowCallMessage={recompute.slowCallMessage ?? undefined}
        />
      ) : null}

      <GapRequestFailure
        request={{ ...analysis, retry: () => adoptReport(analysis.retry()) }}
        onClearTopics={clearTopicSelection}
        testIdPrefix="gap-analysis"
      />
      <GapRequestFailure
        request={{ ...recompute, retry: () => adoptReport(recompute.retry()) }}
        onClearTopics={clearTopicSelection}
        testIdPrefix="gap-recompute"
      />

      {report !== null && body !== null ? (
        <section aria-label="Gap analysis" data-testid="gap-analysis" className="gap-report__analysis stack stack--lg">
          <div className="gap-report__context card">
            <div>
              <p className="gap-report__context-label">Applied report scope</p>
              <p data-testid="gap-report-filters" className="gap-report__context-value">{`Report filters: ${describeFilters(body.filters)}`}</p>
            </div>
            <div className="gap-report__context-meta">
              <span data-testid="gap-cache-source">{cacheSourceLabel(report.response.cache?.source)}</span>
              {generatedAt !== null ? <span data-testid="gap-generated-at">{`Generated: ${formatLocalDateTime(generatedAt)}`}</span> : null}
            </div>
          </div>
          {showsOtherFilters && (analysis.error !== null || recompute.error !== null) ? (
            <Notice variant="warning" role="status" data-testid="gap-stale-notice">
              {STALE_REPORT_NOTICE}
            </Notice>
          ) : null}

          <Warnings warnings={body.warnings} testId="gap-warning" />

          <dl data-testid="gap-summary" className="grid grid--metrics gap-report__metric-grid">
            <SummaryItem id="topics" label="Topics" value={wholeNumber(summary?.topics)} />
            <SummaryItem id="answers" label="Answers" value={wholeNumber(summary?.answers)} />
            <SummaryItem id="attempts" label="Attempts" value={wholeNumber(summary?.attempts)} />
            <SummaryItem id="weak" label="Weak" value={wholeNumber(summary?.weak)} />
            <SummaryItem id="medium" label="Medium" value={wholeNumber(summary?.medium)} />
            <SummaryItem id="strong" label="Strong" value={wholeNumber(summary?.strong)} />
            <SummaryItem id="insufficient" label="Insufficient data" value={wholeNumber(summary?.insufficient_data)} />
            <SummaryItem id="overall-score" label="Overall score" value={formatScoreOrNone(summary?.overall_score_pct)} />
          </dl>

          {hasData ? (
            <>
              <section aria-label="Topics by level" data-testid="gap-topic-groups" className="gap-report__topic-groups stack stack--lg">
                {groups.map((group) => (
                  <SectionCard
                    key={group.level}
                    headingId={`${headingId}-${group.level}`}
                    title={<><LevelBadge level={group.level} />{` ${group.topics.length}`}</>}
                    description={`${group.topics.length} ${group.topics.length === 1 ? "topic" : "topics"} in this level.`}
                    data-testid={`gap-group-${group.level}`}
                    className="gap-report__level-section"
                  >
                    <ul className="data-list gap-report__topic-list">
                      {group.topics.map((topic) => {
                        const name = nameFor(topic.id, topic.name);
                        return (
                          <li key={topic.id} data-testid="gap-topic" className="data-list__row gap-report__topic-row">
                            <div className="data-list__main">
                              <span className="data-list__primary">{name}</span>
                              <span className="data-list__meta"><ScoreMeter score={topic.scorePct} /></span>
                              {topic.explanation !== "" ? <p className="gap-report__topic-explanation">{topic.explanation}</p> : null}
                            </div>
                            <button
                              type="button"
                              className={buttonClassName({ variant: "secondary", size: "compact" })}
                              onClick={() => setSelectedTopicId(topic.id)}
                              aria-label={`Show details for ${name}`}
                            >
                              Show details
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  </SectionCard>
                ))}
              </section>

              <SectionCard
                title="Recommendations"
                headingId={`${headingId}-recommendations`}
                description="Work through the highest-priority recommendations first."
                data-testid="gap-recommendations"
                className="gap-report__recommendations"
              >
                {recommendations.length === 0 ? (
                  <p data-testid="gap-no-recommendations" className="gap-report__empty-copy">{NO_RECOMMENDATIONS_MESSAGE}</p>
                ) : (
                  <ol className="data-list gap-report__recommendation-list">
                    {recommendations.map((rec) => (
                      <li key={rec.key} data-testid="gap-recommendation" className="data-list__row gap-report__recommendation">
                        <div className="data-list__main">
                          <span className="gap-report__priority" data-testid="gap-recommendation-priority">{`${rec.priority} priority`}</span>
                          <strong className="data-list__primary">{rec.title}</strong>
                          {rec.description !== "" ? <p className="gap-report__recommendation-copy">{rec.description}</p> : null}
                          {rec.reason !== "" ? <p className="data-list__meta">{`Why: ${rec.reason}`}</p> : null}
                          <Citations citations={rec.citations} />
                        </div>
                      </li>
                    ))}
                  </ol>
                )}
              </SectionCard>
            </>
          ) : (
            <EmptyState
              title="Build your first gap report"
              description={NO_DATA_MESSAGE}
              data-testid="gap-no-data"
              primaryAction={<Link to="/quizzes" className={buttonClassName({ variant: "primary" })}>Build a quiz</Link>}
            />
          )}
        </section>
      ) : null}

      <SectionCard
        title="Topic trends"
        headingId={`${headingId}-trends`}
        description="Compare the latest score and answered-question count for every topic in the current report scope."
        data-testid="gap-trends"
        className="gap-report__trends"
      >
        {trends.pending ? <PendingIndicator label="Loading gap trends" /> : null}
        {trends.pending && trendsShown === null ? <Skeleton variant="block" /> : null}
        <GapRequestFailure
          request={{ ...trends, retry: () => adoptTrends(trends.retry()) }}
          onClearTopics={clearTopicSelection}
          testIdPrefix="gap-trends"
        />
        {trendsShown !== null ? (
          <>
            <Warnings warnings={trendsShown.warnings} testId="gap-trends-warning" />
            {(trendsShown.topics ?? []).length === 0 ? (
              <p className="gap-report__empty-copy">No topic trends yet.</p>
            ) : (
              <div className="table-wrap" role="region" aria-label="Topic trends table" tabIndex={0}>
                <table className="data-table data-table--stacked gap-report__trend-table">
                  <caption>Topic trends</caption>
                  <thead>
                    <tr>
                      <th scope="col">Topic</th>
                      <th scope="col">Level</th>
                      <th scope="col">Score</th>
                      <th scope="col">Answered</th>
                      <th scope="col">Details</th>
                    </tr>
                  </thead>
                  <tbody>
                    {trendsShown.topics.map((topic) => {
                      const name = nameFor(topic.topic_id, topic.topic_name);
                      return (
                        <tr key={topic.topic_id} data-testid="gap-trend-row">
                          <th scope="row" data-label="Topic">{name}</th>
                          <td data-label="Level"><LevelBadge level={topic.level} /></td>
                          <td data-label="Score"><ScoreMeter score={topic.score_pct} /></td>
                          <td data-label="Answered" className="data-table__numeric">{wholeNumber(topic.answered)}</td>
                          <td data-label="Details" className="data-table__actions">
                            <button
                              type="button"
                              className={buttonClassName({ variant: "secondary", size: "compact" })}
                              onClick={() => setSelectedTopicId(topic.topic_id)}
                              aria-label={`Show details for ${name}`}
                            >
                              Show details
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </>
        ) : null}
      </SectionCard>

      {selectedTopicId !== null ? (
        <TopicDetailPanel
          key={selectedTopicId}
          topicId={selectedTopicId}
          topicName={selectedTopicName}
          onClose={() => setSelectedTopicId(null)}
          onResponse={(response: TopicGapResponse) => learnTopics(response)}
          onClearTopics={clearTopicSelection}
        />
      ) : null}
    </section>
  );
}

function SummaryItem({ id, label, value }: { id: string; label: string; value: string }) {
  return (
    <div data-testid={`gap-summary-${id}`} className="card metric-card gap-report__metric-card">
      <dt className="metric-card__label">{label}</dt>
      <dd className="metric-card__value">{value}</dd>
    </div>
  );
}
