/**
 * Topic detail of the Gap_Report_View (Req 10.7, 10.10, 10.12, 10.13, 7.1).
 *
 * Requests `GET /api/gaps/topics/{topic_id}` when it is shown and renders the misconceptions,
 * recommendations, cross-topic patterns and conceptual gaps of the topic. Each of the four
 * lists shows "None found" when it is empty. Every entry of `warnings` is a separate notice.
 * The response is handed to `onResponse` so the screen can update the Topic_Registry.
 */
import { useEffect, useId, type ReactNode } from "react";
import type { TopicGapResponse } from "@gapfinder/api-client";

import { Citations } from "../../components/Citations";
import { LevelBadge } from "../../components/LevelBadge";
import { PendingIndicator } from "../../components/PendingIndicator";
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

function Section({ title, empty, testId, children }: SectionProps) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} data-testid={testId}>
      <h4 id={headingId}>{title}</h4>
      {empty ? <p>{NONE_FOUND_TEXT}</p> : children}
    </section>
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
    <section aria-labelledby={headingId} data-testid="topic-detail">
      <h3 id={headingId} tabIndex={-1}>{`Topic detail: ${title}`}</h3>
      <button type="button" onClick={onClose}>
        Close topic detail
      </button>

      {request.pending ? <PendingIndicator label="Loading topic detail" /> : null}
      <GapRequestFailure
        request={{ ...request, retry: retryAndAdopt }}
        onClearTopics={onClearTopics}
        testIdPrefix="topic-detail"
      />

      {data !== null && detail !== null ? (
        <div>
          <p>
            <LevelBadge level={detail.level} />
            {` ${formatScoreOrNone(detail.scorePct)}`}
          </p>
          <p data-testid="topic-detail-cache">{cacheSourceLabel(data.cache?.source)}</p>

          {(data.warnings ?? []).map((warning, index) => (
            <p key={index} role="status" data-testid="topic-detail-warning">
              {warning}
            </p>
          ))}

          <Section title="Misconceptions" empty={misconceptions.length === 0} testId="topic-detail-misconceptions">
            <ul>
              {misconceptions.map((m, index) => (
                <li key={index} data-testid="topic-detail-misconception">
                  <p>{m.description}</p>
                  {m.severity !== null ? <p>{`Severity: ${m.severity}`}</p> : null}
                  {m.correction !== null && m.correction !== "" ? <p>{`Correction: ${m.correction}`}</p> : null}
                  <Citations citations={m.citations} />
                </li>
              ))}
            </ul>
          </Section>

          <Section title="Recommendations" empty={recommendations.length === 0} testId="topic-detail-recommendations">
            <ul>
              {recommendations.map((r) => (
                <li key={r.key} data-testid="topic-detail-recommendation">
                  <strong>{r.title}</strong>
                  {` (${r.priority} priority)`}
                  {r.description !== "" ? <p>{r.description}</p> : null}
                  {r.reason !== "" ? <p>{`Why: ${r.reason}`}</p> : null}
                  <Citations citations={r.citations} />
                </li>
              ))}
            </ul>
          </Section>

          <Section title="Cross-topic patterns" empty={patterns.length === 0} testId="topic-detail-patterns">
            <ul>
              {patterns.map((p, index) => (
                <li key={index} data-testid="topic-detail-pattern">
                  {p.description}
                  {p.topicNames.length > 0 ? ` Topics: ${p.topicNames.join(", ")}.` : null}
                </li>
              ))}
            </ul>
          </Section>

          <Section title="Conceptual gaps" empty={gaps.length === 0} testId="topic-detail-gaps">
            <ul>
              {gaps.map((g, index) => (
                <li key={index} data-testid="topic-detail-gap">
                  <p>{g.description}</p>
                  {g.explanation !== null && g.explanation !== "" ? <p>{g.explanation}</p> : null}
                </li>
              ))}
            </ul>
          </Section>
        </div>
      ) : null}
    </section>
  );
}
