/**
 * Gap_Report_View (Req 10.1-10.13, 7.1).
 *
 * On open and on every change of the applied filters (read from the screen address) the
 * screen sends the gap analysis (a Slow_Call) and the gap trends in parallel, with `refresh`
 * omitted. "Recompute" sends the analysis again with `refresh=true` under its own request
 * key and replaces the shown report with the response.
 *
 * Request keys include the applied filters, so a new filter selection abandons the old
 * requests. The shown report and the shown trends are therefore kept in screen state: they
 * are replaced only by a successful response, so a failed Recompute or a failed request for
 * new filters keeps the previously loaded report on screen (Req 10.11) together with the
 * filters it was built with, and the error is shown through the Error_Presenter.
 *
 * Failure codes: `TOPICS_NOT_FOUND` offers a control that clears the topic selection
 * (Req 10.12), `GAP_ANALYSIS_UNAVAILABLE` offers a retry with the same parameters (Req 10.13).
 */
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import type { GapAnalysisResponse, GapReportFilters, GapTrendsResponse, TopicGapResponse } from "@gapfinder/api-client";

import { Citations } from "../../components/Citations";
import { FilterPanel, useAddressFilters, withoutFilterKeys } from "../../components/FilterPanel";
import { LEVEL_LABELS, LevelBadge, levelLabel } from "../../components/LevelBadge";
import { PendingIndicator } from "../../components/PendingIndicator";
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
    <>
      {warnings.map((warning, index) => (
        <p key={index} role="status" data-testid={testId}>
          {warning}
        </p>
      ))}
    </>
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
    <section aria-labelledby={headingId} data-testid="gap-report-screen">
      <h1 id={headingId} tabIndex={-1}>
        Gap report
      </h1>

      <FilterPanel registry={registry} onRegistryChange={updateRegistry} onApply={handleApply} onClear={handleClear} />

      <div>
        <button type="button" onClick={handleRecompute} disabled={recompute.submitDisabled || analysis.pending}>
          Recompute
        </button>
      </div>

      {analysis.pending ? (
        <PendingIndicator label="Loading gap report" slowCall slowCallMessage={analysis.slowCallMessage ?? undefined} />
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
        <section aria-label="Gap analysis" data-testid="gap-analysis">
          <p data-testid="gap-report-filters">{`Report filters: ${describeFilters(body.filters)}`}</p>
          {showsOtherFilters && (analysis.error !== null || recompute.error !== null) ? (
            <p role="status" data-testid="gap-stale-notice">
              {STALE_REPORT_NOTICE}
            </p>
          ) : null}

          <p data-testid="gap-cache-source">{cacheSourceLabel(report.response.cache?.source)}</p>
          {generatedAt !== null ? (
            <p data-testid="gap-generated-at">{`Generated: ${formatLocalDateTime(generatedAt)}`}</p>
          ) : null}

          <Warnings warnings={body.warnings} testId="gap-warning" />

          <dl data-testid="gap-summary" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(9rem, 1fr))", gap: "0.5rem" }}>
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
              <section aria-label="Topics by level" data-testid="gap-topic-groups">
                {groups.map((group) => (
                  <section key={group.level} aria-label={LEVEL_LABELS[group.level]} data-testid={`gap-group-${group.level}`}>
                    <h2>
                      <LevelBadge level={group.level} />
                      {` ${group.topics.length}`}
                    </h2>
                    <ul>
                      {group.topics.map((topic) => (
                        <li key={topic.id} data-testid="gap-topic">
                          <strong>{nameFor(topic.id, topic.name)}</strong>
                          {`: ${formatScoreOrNone(topic.scorePct)}`}
                          {topic.explanation !== "" ? <p>{topic.explanation}</p> : null}
                          <button
                            type="button"
                            onClick={() => setSelectedTopicId(topic.id)}
                            aria-label={`Show details for ${nameFor(topic.id, topic.name)}`}
                          >
                            Show details
                          </button>
                        </li>
                      ))}
                    </ul>
                  </section>
                ))}
              </section>

              <section aria-labelledby={`${headingId}-recommendations`} data-testid="gap-recommendations">
                <h2 id={`${headingId}-recommendations`}>Recommendations</h2>
                {recommendations.length === 0 ? (
                  <p data-testid="gap-no-recommendations">{NO_RECOMMENDATIONS_MESSAGE}</p>
                ) : (
                  <ol>
                    {recommendations.map((rec) => (
                      <li key={rec.key} data-testid="gap-recommendation">
                        <p>
                          <span data-testid="gap-recommendation-priority">{rec.priority}</span>
                          {" priority: "}
                          <strong>{rec.title}</strong>
                        </p>
                        {rec.description !== "" ? <p>{rec.description}</p> : null}
                        {rec.reason !== "" ? <p>{`Why: ${rec.reason}`}</p> : null}
                        <Citations citations={rec.citations} />
                      </li>
                    ))}
                  </ol>
                )}
              </section>
            </>
          ) : (
            <div data-testid="gap-no-data">
              <p>{NO_DATA_MESSAGE}</p>
              <Link to="/quizzes">Build a quiz</Link>
            </div>
          )}
        </section>
      ) : null}

      <section aria-labelledby={`${headingId}-trends`} data-testid="gap-trends">
        <h2 id={`${headingId}-trends`}>Trends</h2>
        {trends.pending ? <PendingIndicator label="Loading gap trends" /> : null}
        <GapRequestFailure
          request={{ ...trends, retry: () => adoptTrends(trends.retry()) }}
          onClearTopics={clearTopicSelection}
          testIdPrefix="gap-trends"
        />
        {trendsShown !== null ? (
          <>
            <Warnings warnings={trendsShown.warnings} testId="gap-trends-warning" />
            {(trendsShown.topics ?? []).length === 0 ? (
              <p>No topic trends yet.</p>
            ) : (
              <table>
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
                  {trendsShown.topics.map((topic) => (
                    <tr key={topic.topic_id} data-testid="gap-trend-row">
                      <td>{nameFor(topic.topic_id, topic.topic_name)}</td>
                      <td>{levelLabel(topic.level)}</td>
                      <td>{formatScoreOrNone(topic.score_pct)}</td>
                      <td>{wholeNumber(topic.answered)}</td>
                      <td>
                        <button
                          type="button"
                          onClick={() => setSelectedTopicId(topic.topic_id)}
                          aria-label={`Show details for ${nameFor(topic.topic_id, topic.topic_name)}`}
                        >
                          Show details
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </>
        ) : null}
      </section>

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
    <div data-testid={`gap-summary-${id}`}>
      <dt>{label}</dt>
      <dd style={{ margin: 0, fontWeight: 600 }}>{value}</dd>
    </div>
  );
}
