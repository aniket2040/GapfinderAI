/**
 * Topic detail of the Gap_Report_View (Req 10.7, 10.10, 10.12, 10.13, 7.1).
 *
 * Requests `GET /api/gaps/topics/{topic_id}` when it is shown and presents the detail in
 * responsive, independently-scannable sections. Every list preserves the explicit empty state
 * required by the report contract.
 */
import { useEffect, useId, type ReactNode } from "react";
import type { TopicGapResponse } from "@gapfinder/api-client";

import { buttonClassName } from "../../components/Button";
import { Citations } from "../../components/Citations";
import { LevelBadge } from "../../components/LevelBadge";
import { Notice } from "../../components/Notice";
import { PendingIndicator } from "../../components/PendingIndicator";
import { SectionCard } from "../../components/Card";
import { Skeleton } from "../../components/Skeleton";
import {
  cacheSourceLabel,
  formatScoreOrNone,
  parseConceptualGaps,
  parsePatterns,
  parseRecommendations,
  parseTopicDetail,
  sortRecommendations,
} from "../../logic/gaps/gapReport";
import { useSession } from "../../session/SessionProvider";
import { GapRequestFailure, useGapRequest } from "./gapRequest";

export const NONE_FOUND_TEXT = "None found";

export interface TopicDetailPanelProps {
  topicId: string;
  /** Topic name known to the screen, used until the response arrives. */
  topicName: string;
  onClose: () => void;
  /** Called with each successful response (Topic_Registry update, Req 7.1). */
  onResponse: (response: TopicGapResponse) => void;
  /** Clears the topic selection of the Filter_Panel (Req 10.12). */
  onClearTopics: () => void;
}

interface SectionProps {
  title: string;
  empty: boolean;
  testId: string;
  children: ReactNode;
}

/**
 * The sections sit inside the labelled topic detail region. They are deliberately not labelled
 * themselves: "Recommendations" also names a region of the report above, and two regions with the
 * same name make landmark navigation ambiguous.
 */
function DetailSection({ title, empty, testId, children }: SectionProps) {
  return (
    <SectionCard title={title} headingLevel={3} data-testid={testId} className="topic-detail__section">
      {empty ? <p className="topic-detail__empty">{NONE_FOUND_TEXT}</p> : children}
    </SectionCard>
  );
}

export function TopicDetailPanel({ topicId, topicName, onClose, onResponse, onClearTopics }: TopicDetailPanelProps) {
  const { getClient } = useSession();
  const headingId = useId();

  const request = useGapRequest<TopicGapResponse>(`gaps:topic:${topicId}`, (signal) =>
    getClient().getTopicGaps(topicId, { signal }),
  );
  const { run, data } = request;

  useEffect(() => {
    void run().then((response) => {
      if (response !== undefined) onResponse(response);
    });
    // `run` changes with the topic id. `onResponse` is read at the time the response arrives.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run]);

  async function retryAndAdopt(): Promise<TopicGapResponse | undefined> {
    const response = await request.retry();
    if (response !== undefined) onResponse(response);
    return response;
  }

  const detail = data === null ? null : parseTopicDetail(data.topic);
  const title = detail?.name ?? topicName;
  const misconceptions = detail?.misconceptions ?? [];
  const recommendations = data === null ? [] : sortRecommendations(parseRecommendations(data.recommendations));
  const patterns = data === null ? [] : parsePatterns(data.cross_topic_patterns);
  const gaps = data === null ? [] : parseConceptualGaps(data.conceptual_gaps);

  return (
    <section aria-labelledby={headingId} data-testid="topic-detail" className="topic-detail stack stack--lg">
      <header className="topic-detail__header">
        <div>
          <p className="topic-detail__eyebrow">Topic analysis</p>
          <h2 id={headingId} tabIndex={-1}>{`Topic detail: ${title}`}</h2>
        </div>
        <button type="button" className={buttonClassName({ variant: "quiet" })} onClick={onClose}>
          Close topic detail
        </button>
      </header>

      {request.pending ? <PendingIndicator label="Loading topic detail" /> : null}
      {request.pending && data === null ? <Skeleton variant="block" /> : null}
      <GapRequestFailure
        request={{ ...request, retry: retryAndAdopt }}
        onClearTopics={onClearTopics}
        testIdPrefix="topic-detail"
      />

      {data !== null && detail !== null ? (
        <>
          <div className="topic-detail__summary card">
            <div className="topic-detail__summary-primary">
              <LevelBadge level={detail.level} />
              <strong>{formatScoreOrNone(detail.scorePct)}</strong>
            </div>
            <span data-testid="topic-detail-cache" className="topic-detail__cache">{cacheSourceLabel(data.cache?.source)}</span>
          </div>

          {(data.warnings ?? []).length > 0 ? (
            <div className="topic-detail__warnings">
              {(data.warnings ?? []).map((warning, index) => (
                <Notice key={index} variant="warning" role="status" title="Topic warning" data-testid="topic-detail-warning">
                  {warning}
                </Notice>
              ))}
            </div>
          ) : null}

          <div className="topic-detail__sections">
            <DetailSection title="Misconceptions" empty={misconceptions.length === 0} testId="topic-detail-misconceptions">
              <ul className="data-list topic-detail__list">
                {misconceptions.map((m, index) => (
                  <li key={index} data-testid="topic-detail-misconception" className="data-list__row topic-detail__item">
                    <div className="data-list__main">
                      <span className="data-list__primary">{m.description}</span>
                      {m.severity !== null ? <span className="topic-detail__severity">{`Severity: ${m.severity}`}</span> : null}
                      {m.correction !== null && m.correction !== "" ? <p className="data-list__meta">{`Correction: ${m.correction}`}</p> : null}
                      <Citations citations={m.citations} />
                    </div>
                  </li>
                ))}
              </ul>
            </DetailSection>

            <DetailSection title="Recommendations" empty={recommendations.length === 0} testId="topic-detail-recommendations">
              <ol className="data-list topic-detail__list">
                {recommendations.map((r) => (
                  <li key={r.key} data-testid="topic-detail-recommendation" className="data-list__row topic-detail__item">
                    <div className="data-list__main">
                      <span className="topic-detail__priority">{`${r.priority} priority`}</span>
                      <strong className="data-list__primary">{r.title}</strong>
                      {r.description !== "" ? <p className="topic-detail__copy">{r.description}</p> : null}
                      {r.reason !== "" ? <p className="data-list__meta">{`Why: ${r.reason}`}</p> : null}
                      <Citations citations={r.citations} />
                    </div>
                  </li>
                ))}
              </ol>
            </DetailSection>

            <DetailSection title="Cross-topic patterns" empty={patterns.length === 0} testId="topic-detail-patterns">
              <ul className="data-list topic-detail__list">
                {patterns.map((p, index) => (
                  <li key={index} data-testid="topic-detail-pattern" className="data-list__row topic-detail__item">
                    <div className="data-list__main">
                      <span className="data-list__primary">{p.description}</span>
                      {p.topicNames.length > 0 ? <span className="data-list__meta">{`Topics: ${p.topicNames.join(", ")}.`}</span> : null}
                    </div>
                  </li>
                ))}
              </ul>
            </DetailSection>

            <DetailSection title="Conceptual gaps" empty={gaps.length === 0} testId="topic-detail-gaps">
              <ul className="data-list topic-detail__list">
                {gaps.map((g, index) => (
                  <li key={index} data-testid="topic-detail-gap" className="data-list__row topic-detail__item">
                    <div className="data-list__main">
                      <span className="data-list__primary">{g.description}</span>
                      {g.explanation !== null && g.explanation !== "" ? <p className="data-list__meta">{g.explanation}</p> : null}
                    </div>
                  </li>
                ))}
              </ul>
            </DetailSection>
          </div>
        </>
      ) : null}
    </section>
  );
}
