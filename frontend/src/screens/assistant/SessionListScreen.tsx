/**
 * Assistant session list (Req 13.1, 13.2, 13.3).
 *
 * Lists the Current_User's sessions newest first in pages of 50, with a control that loads the
 * next page. Each row shows the topic name from the Topic_Registry (or "No topic"), the start
 * date and time and an "Active" or "Ended" label, and opens the chat.
 *
 * A new session is created with no topic or one topic of the Topic_Registry and is added at the
 * top of the list before the chat opens with an empty conversation. A topic that is not in the
 * registry, or the code `ASSISTANT_NOT_FOUND`, shows an error asking for a registry topic, leaves
 * the list unchanged and keeps the selection. The code is handled here and never reaches the
 * generic error table.
 */
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import type { AssistantSession, SessionListResponse } from "@gapfinder/api-client";

import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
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

  // Inputs of the last run. The request functions read them, so a retry resends the same call.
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
    // `applyPage` only calls state setters.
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
    <section aria-labelledby={`${baseId}-heading`} data-testid="assistant-session-list">
      <h1 id={`${baseId}-heading`} tabIndex={-1}>
        Assistant
      </h1>

      <form onSubmit={handleCreate} noValidate aria-label="Start a session" data-testid="assistant-new-session-form">
        <h2>Start a new session</h2>
        <div>
          <label htmlFor={topicSelectId}>Topic</label>
          <select
            id={topicSelectId}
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
        <button type="submit" disabled={create.submitDisabled}>
          Start session
        </button>
      </form>
      {create.pending ? <PendingIndicator label="Starting session" /> : null}
      <ErrorBanner
        error={create.error}
        onRetry={() => void create.retry().then(applyCreated)}
        retryDisabled={create.retryDisabled}
      />

      <h2>Your sessions</h2>
      {firstLoadPending ? <PendingIndicator label="Loading sessions" /> : null}
      <ErrorBanner
        error={list.error}
        onRetry={() => void list.retry().then(applyPage)}
        retryDisabled={list.retryDisabled}
      />
      {list.error !== null && list.error.kind !== "serviceUnavailable" && list.error.kind !== "network" ? (
        <button
          type="button"
          disabled={list.retryDisabled}
          onClick={() => void list.retry().then(applyPage)}
        >
          Retry loading sessions
        </button>
      ) : null}

      {sessions.length === 0 && list.status === "success" ? (
        <p data-testid="assistant-session-list-empty">{EMPTY_SESSION_LIST_MESSAGE}</p>
      ) : null}

      {sessions.length > 0 ? (
        <ul aria-label="Sessions" data-testid="assistant-sessions">
          {sessions.map((session) => {
            const entry = session.topic_id ? getEntry(registry, session.topic_id) : undefined;
            const state: ChatLocationState = { session };
            return (
              <li key={session.id} data-testid="assistant-session-item">
                <Link to={`/assistant/${session.id}`} state={state}>
                  {entry ? topicLabel(entry) : NO_TOPIC_LABEL}
                </Link>
                {session.started_at ? <span>{`, started ${formatLocalDateTime(session.started_at)}`}</span> : null}
                <span>{`, `}</span>
                <span data-testid="assistant-session-status">{isSessionActive(session) ? "Active" : "Ended"}</span>
              </li>
            );
          })}
        </ul>
      ) : null}

      {hasMore ? (
        <button type="button" onClick={loadMore} disabled={list.pending || list.submitDisabled}>
          Load more sessions
        </button>
      ) : null}
      {list.pending && sessions.length > 0 ? <PendingIndicator label="Loading sessions" /> : null}
    </section>
  );
}
