/**
 * Assistant session list (Req 13.1, 13.2, 13.3).
 *
 * Lists the Current_User's sessions newest first in pages of 50, with a control that loads the
 * next page. A new session can use no topic or one Topic_Registry topic.
 */
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import type { AssistantSession, SessionListResponse } from "@gapfinder/api-client";

import { Button } from "../../components/Button";
import { Card } from "../../components/Card";
import { EmptyState } from "../../components/EmptyState";
import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
import { PageHeader } from "../../components/PageHeader";
import { PendingIndicator } from "../../components/PendingIndicator";
import {
  appendSessions,
  NO_TOPIC_LABEL,
  prependSession,
  SESSIONS_PAGE_SIZE,
} from "../../logic/assistant/chat";
import { formatLocalDateTime } from "../../logic/format/dates";
import { topicLabel } from "../../logic/format/sort";
import { useRequest } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";
import { emptyRegistry, getEntry, listSorted, loadTopicRegistry } from "../../stores/topicRegistry";
import { isSessionActive, type ChatLocationState } from "./sessionHandoff";

export const PICK_REGISTRY_TOPIC_MESSAGE =
  "That topic could not be used. Pick a topic from your topic list, or start a session with no topic.";
export const EMPTY_SESSION_LIST_MESSAGE = "You have no assistant sessions yet. Start one above.";

const LIST_KEY = "assistant-list:load";
const CREATE_KEY = "assistant-list:create";

type CreateOutcome = { kind: "created"; session: AssistantSession } | { kind: "topicNotFound" };

function errorCode(err: unknown): string | undefined {
  if (typeof err !== "object" || err === null) return undefined;
  const code = (err as { code?: unknown }).code;
  return typeof code === "string" ? code : undefined;
}

export function SessionListScreen() {
  const { user, getClient } = useSession();
  const userId = user?.id ?? "";
  const navigate = useNavigate();
  const baseId = useId();
  const topicSelectId = `${baseId}-topic`;

  const [registry] = useState(() => (userId === "" ? emptyRegistry() : loadTopicRegistry(userId)));
  const [sessions, setSessions] = useState<AssistantSession[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [topicId, setTopicId] = useState("");
  const [topicError, setTopicError] = useState<string | null>(null);

  const offsetRef = useRef(0);
  const topicRef = useRef<string | null>(null);

  const list = useRequest<SessionListResponse>(LIST_KEY, (signal) =>
    getClient().listSessions({ limit: SESSIONS_PAGE_SIZE, offset: offsetRef.current }, { signal }),
  );
  const create = useRequest<CreateOutcome>(
    CREATE_KEY,
    async (signal) => {
      try {
        const body = topicRef.current === null ? {} : { topic_id: topicRef.current };
        return { kind: "created", session: await getClient().startSession(body, { signal }) };
      } catch (err) {
        if (errorCode(err) === "ASSISTANT_NOT_FOUND") return { kind: "topicNotFound" };
        throw err;
      }
    },
    { knownFields: ["topic_id"] },
  );

  function applyPage(response: SessionListResponse | undefined): void {
    if (response === undefined) return;
    setSessions((current) => appendSessions(current, response.sessions));
    setHasMore(response.sessions.length >= SESSIONS_PAGE_SIZE);
  }

  const { run: runList } = list;
  useEffect(() => {
    let active = true;
    offsetRef.current = 0;
    void runList().then((response) => {
      if (active) applyPage(response);
    });
    return () => {
      active = false;
    };
  }, [runList]);

  function loadMore(): void {
    if (list.pending) return;
    offsetRef.current = sessions.length;
    void list.run().then(applyPage);
  }

  function applyCreated(outcome: CreateOutcome | undefined): void {
    if (outcome === undefined) return;
    if (outcome.kind === "topicNotFound") {
      setTopicError(PICK_REGISTRY_TOPIC_MESSAGE);
      return;
    }
    setTopicError(null);
    setSessions((current) => prependSession(current, outcome.session));
    const state: ChatLocationState = { session: outcome.session };
    navigate(`/assistant/${outcome.session.id}`, { state });
  }

  function handleCreate(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (create.pending || create.submitDisabled) return;
    if (topicId !== "" && getEntry(registry, topicId) === undefined) {
      setTopicError(PICK_REGISTRY_TOPIC_MESSAGE);
      return;
    }
    setTopicError(null);
    topicRef.current = topicId === "" ? null : topicId;
    void create.run().then(applyCreated);
  }

  const entries = listSorted(registry);
  const firstLoadPending = list.pending && sessions.length === 0;
  const serverTopicError = create.error?.kind === "field" ? create.error.fieldErrors.topic_id : undefined;
  const shownTopicError = topicError ?? serverTopicError;

  return (
    <section className="assistant-session-list stack stack--lg" aria-labelledby={`${baseId}-heading`} data-testid="assistant-session-list">
      <PageHeader
        eyebrow="Topic assistant"
        title="Assistant"
        titleProps={{ id: `${baseId}-heading`, tabIndex: -1 }}
        description="Ask focused questions about your study materials and keep each topic in its own conversation."
      />

      <div className="assistant-session-list__layout">
        <Card as="section" className="assistant-session-list__create" aria-labelledby={`${baseId}-new-session-heading`}>
          <div className="assistant-session-list__section-heading">
            <h2 id={`${baseId}-new-session-heading`}>Start a new session</h2>
            <p>Choose a topic to keep the conversation focused, or leave it unselected.</p>
          </div>
          <form onSubmit={handleCreate} noValidate aria-label="Start a session" data-testid="assistant-new-session-form" className="assistant-session-list__form">
            <div className="field">
              <label className="field__label" htmlFor={topicSelectId}>Topic</label>
              <select
                id={topicSelectId}
                className="select"
                value={topicId}
                onChange={(event) => {
                  setTopicId(event.target.value);
                  setTopicError(null);
                }}
                {...fieldErrorProps(topicSelectId, shownTopicError)}
              >
                <option value="">{NO_TOPIC_LABEL}</option>
                {entries.map((entry) => (
                  <option key={entry.id} value={entry.id}>
                    {topicLabel(entry)}
                  </option>
                ))}
              </select>
              <FieldError controlId={topicSelectId} message={shownTopicError} />
            </div>
            <div className="action-cluster">
              <Button type="submit" disabled={create.submitDisabled}>Start session</Button>
            </div>
          </form>
          {create.pending ? <PendingIndicator label="Starting session" /> : null}
          <ErrorBanner
            error={create.error}
            onRetry={() => void create.retry().then(applyCreated)}
            retryDisabled={create.retryDisabled}
          />
        </Card>

        <section className="assistant-session-list__sessions" aria-labelledby={`${baseId}-sessions-heading`}>
          <div className="assistant-session-list__section-heading">
            <h2 id={`${baseId}-sessions-heading`}>Your sessions</h2>
            <p>Recent conversations remain available to revisit.</p>
          </div>
          {firstLoadPending ? <PendingIndicator label="Loading sessions" /> : null}
          <ErrorBanner
            error={list.error}
            onRetry={() => void list.retry().then(applyPage)}
            retryDisabled={list.retryDisabled}
          />
          {list.error !== null && list.error.kind !== "serviceUnavailable" && list.error.kind !== "network" ? (
            <Button type="button" variant="secondary" disabled={list.retryDisabled} onClick={() => void list.retry().then(applyPage)}>
              Retry loading sessions
            </Button>
          ) : null}

          {sessions.length === 0 && list.status === "success" ? (
            <EmptyState title="No sessions yet" description={EMPTY_SESSION_LIST_MESSAGE} headingLevel={3} data-testid="assistant-session-list-empty" />
          ) : null}

          {sessions.length > 0 ? (
            <ul className="assistant-session-list__rows" aria-label="Sessions" data-testid="assistant-sessions">
              {sessions.map((session) => {
                const entry = session.topic_id ? getEntry(registry, session.topic_id) : undefined;
                const state: ChatLocationState = { session };
                const active = isSessionActive(session);
                return (
                  <li key={session.id} className="assistant-session-row" data-testid="assistant-session-item">
                    <div className="assistant-session-row__main">
                      <Link className="assistant-session-row__link" to={`/assistant/${session.id}`} state={state}>
                        {entry ? topicLabel(entry) : NO_TOPIC_LABEL}
                      </Link>
                      <span className="assistant-session-row__meta">
                        {session.started_at ? `Started ${formatLocalDateTime(session.started_at)}` : "Start time unavailable"}
                      </span>
                    </div>
                    <span className={`assistant-session-row__status ${active ? "assistant-session-row__status--active" : "assistant-session-row__status--ended"}`} data-testid="assistant-session-status">
                      {active ? "Active" : "Ended"}
                    </span>
                  </li>
                );
              })}
            </ul>
          ) : null}

          {hasMore ? (
            <Button type="button" variant="secondary" onClick={loadMore} disabled={list.pending || list.submitDisabled}>
              Load more sessions
            </Button>
          ) : null}
          {list.pending && sessions.length > 0 ? <PendingIndicator label="Loading sessions" /> : null}
        </section>
      </div>
    </section>
  );
}
