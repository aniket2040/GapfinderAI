/**
 * Assistant chat (Req 13.4-13.12, 5.2, 4.7).
 *
 * Message and session behavior stays separate from this responsive presentation: the current
 * session has a persistent session pane at desktop width and a single conversation pane on
 * compact screens. Sending, rollback, ended-session, retry and citation behavior remain intact.
 */
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import type { AssistantAnswer, AssistantSession, CitationPreview, GapFinderClient, SessionListResponse } from "@gapfinder/api-client";

import { Button, buttonClassName } from "../../components/Button";
import { Card } from "../../components/Card";
import { Citations } from "../../components/Citations";
import { EmptyState } from "../../components/EmptyState";
import { ErrorBanner } from "../../components/ErrorBanner";
import { Notice } from "../../components/Notice";
import { PageHeader } from "../../components/PageHeader";
import { PendingIndicator } from "../../components/PendingIndicator";
import { confidencePercent, oldestFirst, roleLabel, SESSIONS_PAGE_SIZE, toCitations } from "../../logic/assistant/chat";
import { formatLocalDateTime } from "../../logic/format/dates";
import { topicLabel } from "../../logic/format/sort";
import { MAX_QUESTION_LENGTH, canSendQuestion, remainingCharacters } from "../../logic/validators/assistantInput";
import { useRequest } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";
import { emptyRegistry, getEntry, loadTopicRegistry } from "../../stores/topicRegistry";
import { NotFoundScreen } from "../shared/NotFoundScreen";
import { PICK_REGISTRY_TOPIC_MESSAGE } from "./SessionListScreen";
import { isSessionActive, markSessionEnded, sessionFromState, type ChatLocationState } from "./sessionHandoff";

export const EMPTY_HISTORY_PROMPT = "No messages yet. Ask your first question below.";
export const ANSWER_NOT_AVAILABLE_NOTICE =
  "Your uploaded materials do not cover this question, so the assistant has no sourced answer.";
export const SESSION_ENDED_NOTICE = "This session has ended. You can read it, but you cannot ask more questions.";

const HISTORY_KEY = "assistant-chat:history";
const SEND_KEY = "assistant-chat:send";
const NEW_SESSION_KEY = "assistant-chat:new-session";
const SESSION_NAVIGATION_KEY = "assistant-chat:navigation";
const SEND_FIELDS = ["question"];

const LOOKUP_PAGE_SIZE = 200;
const LOOKUP_MAX_PAGES = 10;

interface ChatMessage {
  key: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string | null;
  citations: CitationPreview[];
  confidence: number | null;
  answerAvailable: boolean;
}

type HistoryOutcome =
  | { kind: "loaded"; messages: ChatMessage[]; session: AssistantSession | null }
  | { kind: "notFound" };

type SendOutcome = { kind: "answered"; answer: AssistantAnswer } | { kind: "sessionEnded" };
type NewSessionOutcome = { kind: "created"; session: AssistantSession } | { kind: "topicNotFound" };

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

async function findSession(client: GapFinderClient, sessionId: string, signal: AbortSignal): Promise<AssistantSession | null> {
  for (let page = 0; page < LOOKUP_MAX_PAGES; page += 1) {
    const response = await client.listSessions({ limit: LOOKUP_PAGE_SIZE, offset: page * LOOKUP_PAGE_SIZE }, { signal });
    const found = response.sessions.find((session) => session.id === sessionId);
    if (found !== undefined) return found;
    if (response.sessions.length < LOOKUP_PAGE_SIZE) return null;
  }
  return null;
}

/** Desktop-only visual context. CSS hides this pane below the assistant layout breakpoint. */
function AssistantSessionNavigation({ currentSessionId, registry }: { currentSessionId: string; registry: ReturnType<typeof emptyRegistry> }) {
  const { getClient } = useSession();
  const navigation = useRequest<SessionListResponse>(SESSION_NAVIGATION_KEY, (signal) =>
    getClient().listSessions({ limit: SESSIONS_PAGE_SIZE, offset: 0 }, { signal }),
  );
  const { run } = navigation;

  useEffect(() => {
    void run();
  }, [run]);

  return (
    <nav className="assistant-chat__session-pane" aria-labelledby="assistant-session-navigation-heading">
      <div className="assistant-chat__session-pane-header">
        <div>
          <p className="assistant-chat__pane-eyebrow">Topic assistant</p>
          <h2 id="assistant-session-navigation-heading">Sessions</h2>
        </div>
        <Link to="/assistant" className={buttonClassName({ variant: "quiet", size: "compact" })}>New session</Link>
      </div>
      {navigation.pending && navigation.data === null ? <PendingIndicator label="Loading sessions" /> : null}
      {navigation.data !== null && navigation.data.sessions.length === 0 ? (
        <p className="assistant-chat__session-empty">No other sessions yet.</p>
      ) : null}
      {navigation.data !== null && navigation.data.sessions.length > 0 ? (
        <ul className="assistant-chat__session-nav-list" aria-label="Your sessions">
          {navigation.data.sessions.map((candidate) => {
            const entry = candidate.topic_id ? getEntry(registry, candidate.topic_id) : undefined;
            const current = candidate.id === currentSessionId;
            return (
              <li key={candidate.id}>
                <Link
                  className="assistant-chat__session-nav-link"
                  aria-current={current ? "page" : undefined}
                  to={`/assistant/${candidate.id}`}
                  state={{ session: candidate } satisfies ChatLocationState}
                >
                  <span>{entry ? topicLabel(entry) : "No topic"}</span>
                  <span>{candidate.started_at ? formatLocalDateTime(candidate.started_at) : "Start time unavailable"}</span>
                  <span>{isSessionActive(candidate) ? "Active" : "Ended"}</span>
                </Link>
              </li>
            );
          })}
        </ul>
      ) : null}
      {navigation.error !== null ? (
        <Button type="button" variant="quiet" size="compact" disabled={navigation.retryDisabled} onClick={() => void navigation.retry()}>
          Retry sessions
        </Button>
      ) : null}
    </nav>
  );
}

export function ChatScreen() {
  const { sessionId } = useParams();
  if (sessionId === undefined) return <NotFoundScreen resourceType="assistantSession" />;
  return <ChatView key={sessionId} sessionId={sessionId} />;
}

function ChatView({ sessionId }: { sessionId: string }) {
  const { user, getClient } = useSession();
  const userId = user?.id ?? "";
  const location = useLocation();
  const navigate = useNavigate();
  const baseId = useId();
  const inputId = `${baseId}-question`;
  const counterId = `${baseId}-counter`;

  const handoff = useRef(sessionFromState(location.state, sessionId)).current;
  const [registry] = useState(() => (userId === "" ? emptyRegistry() : loadTopicRegistry(userId)));
  const [session, setSession] = useState<AssistantSession | null>(handoff);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [missing, setMissing] = useState(false);
  const [input, setInput] = useState("");
  const [endedByServer, setEndedByServer] = useState(false);
  const [newSessionError, setNewSessionError] = useState<string | null>(null);

  const questionRef = useRef<string | null>(null);
  const pendingCounter = useRef(0);

  const history = useRequest<HistoryOutcome>(HISTORY_KEY, async (signal) => {
    const client = getClient();
    try {
      const response = await client.getHistory(sessionId, undefined, { signal });
      const loadedMessages: ChatMessage[] = oldestFirst(response.messages).map((message) => ({
        key: message.id,
        role: message.role.toLowerCase() === "assistant" ? "assistant" : "user",
        content: message.content,
        timestamp: message.timestamp ?? null,
        citations: toCitations(message.citations),
        confidence: null,
        answerAvailable: true,
      }));
      const found = handoff ?? (await findSession(client, sessionId, signal));
      return { kind: "loaded", messages: loadedMessages, session: found };
    } catch (err) {
      if (errorStatus(err) === 404) return { kind: "notFound" };
      throw err;
    }
  });

  const send = useRequest<SendOutcome>(
    SEND_KEY,
    async (signal) => {
      const question = questionRef.current;
      if (question === null) throw new Error("No question to send.");
      try {
        const answer = await getClient().askQuestion(sessionId, { question }, { signal });
        return { kind: "answered", answer };
      } catch (err) {
        if (errorCode(err) === "SESSION_ENDED") return { kind: "sessionEnded" };
        throw err;
      }
    },
    { slowCall: true, knownFields: SEND_FIELDS },
  );

  const newSession = useRequest<NewSessionOutcome>(
    NEW_SESSION_KEY,
    async (signal) => {
      const topicId = session?.topic_id ?? null;
      try {
        const body = topicId === null ? {} : { topic_id: topicId };
        return { kind: "created", session: await getClient().startSession(body, { signal }) };
      } catch (err) {
        if (errorCode(err) === "ASSISTANT_NOT_FOUND") return { kind: "topicNotFound" };
        throw err;
      }
    },
    { knownFields: [] },
  );

  function applyHistory(outcome: HistoryOutcome | undefined): void {
    if (outcome === undefined) return;
    if (outcome.kind === "notFound") {
      setMissing(true);
      return;
    }
    setMessages(outcome.messages);
    if (outcome.session !== null) setSession(outcome.session);
    setLoaded(true);
  }

  const { run: runHistory } = history;
  useEffect(() => {
    let active = true;
    void runHistory().then((outcome) => {
      if (active) applyHistory(outcome);
    });
    return () => {
      active = false;
    };
  }, [runHistory]);

  const sessionActive = (session === null || isSessionActive(session)) && !endedByServer;
  const inputDisabled = !loaded || !sessionActive;
  const pending = send.pending;

  async function dispatch(question: string, mode: "run" | "retry"): Promise<void> {
    pendingCounter.current += 1;
    const optimisticKey = `pending-${pendingCounter.current}`;
    questionRef.current = question;
    setMessages((current) => [...current, {
      key: optimisticKey,
      role: "user",
      content: question,
      timestamp: new Date().toISOString(),
      citations: [],
      confidence: null,
      answerAvailable: true,
    }]);
    setInput((current) => (current === question ? "" : current));

    const outcome = mode === "run" ? await send.run() : await send.retry();

    if (outcome?.kind === "answered") {
      const { answer } = outcome;
      setMessages((current) => current.map((message) => message.key === optimisticKey
        ? { ...message, key: answer.question_message_id, timestamp: answer.asked_at ?? message.timestamp }
        : message).concat({
        key: answer.answer_message_id,
        role: "assistant",
        content: answer.answer,
        timestamp: answer.answered_at ?? null,
        citations: toCitations(answer.citations),
        confidence: answer.confidence,
        answerAvailable: answer.answer_available,
      }));
      return;
    }

    setMessages((current) => current.filter((message) => message.key !== optimisticKey));
    setInput((current) => (current === "" ? question : current));
    if (outcome?.kind === "sessionEnded") {
      markSessionEnded(sessionId);
      setEndedByServer(true);
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (inputDisabled || send.pending || send.submitDisabled || !canSendQuestion(input)) return;
    void dispatch(input, "run");
  }

  function handleRetrySend(): void {
    const question = questionRef.current;
    if (question === null || inputDisabled || send.pending || send.retryDisabled) return;
    void dispatch(question, "retry");
  }

  function applyNewSession(outcome: NewSessionOutcome | undefined): void {
    if (outcome === undefined) return;
    if (outcome.kind === "topicNotFound") {
      setNewSessionError(PICK_REGISTRY_TOPIC_MESSAGE);
      return;
    }
    setNewSessionError(null);
    navigate(`/assistant/${outcome.session.id}`, { state: { session: outcome.session } satisfies ChatLocationState });
  }

  if (missing) return <NotFoundScreen resourceType="assistantSession" />;

  const remaining = remainingCharacters(input);
  const sendDisabled = inputDisabled || send.pending || send.submitDisabled || !canSendQuestion(input);
  const topicId = session?.topic_id ?? null;
  const entry = topicId === null ? undefined : getEntry(registry, topicId);
  const historyFailed = history.error !== null && !loaded;
  const retryOnBanner = history.error?.kind === "serviceUnavailable" || history.error?.kind === "network";

  return (
    <section className="assistant-chat" aria-labelledby={`${baseId}-heading`} data-testid="assistant-chat">
      <AssistantSessionNavigation currentSessionId={sessionId} registry={registry} />
      <div className="assistant-chat__conversation">
        <PageHeader
          className="assistant-chat__header"
          eyebrow="Topic assistant"
          title="Assistant chat"
          titleProps={{ id: `${baseId}-heading`, tabIndex: -1 }}
          description={entry ? `Discussing ${topicLabel(entry)}.` : "Ask questions across your uploaded materials."}
          actions={<Link to="/assistant" className={buttonClassName({ variant: "quiet" })}>All sessions</Link>}
        />

        <div className="assistant-chat__topic-context" data-testid="assistant-chat-topic">Topic: {entry ? topicLabel(entry) : "No topic"}</div>
        {history.pending ? <PendingIndicator label="Loading messages" /> : null}
        {historyFailed ? <>
          <ErrorBanner error={history.error} onRetry={() => void history.retry().then(applyHistory)} retryDisabled={history.retryDisabled} />
          {retryOnBanner ? null : <Button type="button" variant="secondary" disabled={history.retryDisabled} onClick={() => void history.retry().then(applyHistory)}>Retry loading messages</Button>}
        </> : null}

        <div className="assistant-chat__thread" aria-live="off">
          {loaded ? (messages.length === 0 ? (
            <EmptyState title="Start the conversation" description={EMPTY_HISTORY_PROMPT} headingLevel={2} data-testid="assistant-empty-history" />
          ) : (
            <ol className="assistant-chat__messages" aria-label="Conversation" data-testid="assistant-messages">
              {messages.map((message) => (
                <li key={message.key} className={`assistant-message assistant-message--${message.role}`} data-testid="assistant-message" data-role={message.role}>
                  <article className="assistant-message__surface">
                    <header className="assistant-message__meta">
                      <strong data-testid="assistant-message-role">{roleLabel(message.role)}</strong>
                      {message.timestamp ? <time dateTime={message.timestamp}>{formatLocalDateTime(message.timestamp)}</time> : null}
                    </header>
                    <p className="assistant-message__content" data-testid="assistant-message-content">{message.content}</p>
                    {message.role === "assistant" && message.confidence !== null ? <div className="assistant-message__answer-context">
                      {message.answerAvailable ? null : <Notice variant="warning" data-testid="assistant-answer-unavailable">{ANSWER_NOT_AVAILABLE_NOTICE}</Notice>}
                      <p data-testid="assistant-confidence">{`Confidence: ${confidencePercent(message.confidence)}%`}</p>
                    </div> : null}
                    {message.role === "assistant" ? <Citations citations={message.citations} /> : null}
                  </article>
                </li>
              ))}
            </ol>
          )) : null}
        </div>

        {pending ? <PendingIndicator label="Waiting for the answer" slowCall slowCallMessage={send.slowCallMessage ?? undefined} /> : null}
        <ErrorBanner error={send.error} onRetry={handleRetrySend} retryDisabled={send.pending || send.retryDisabled} />

        {loaded && !sessionActive ? <Notice variant="warning" className="assistant-chat__ended" data-testid="assistant-session-ended">
          <p role="status">{SESSION_ENDED_NOTICE}</p>
          <Button type="button" disabled={newSession.pending || newSession.submitDisabled} onClick={() => {
            if (newSession.pending) return;
            setNewSessionError(null);
            void newSession.run().then(applyNewSession);
          }}>Start a new session with the same topic</Button>
          {newSession.pending ? <PendingIndicator label="Starting session" /> : null}
          {newSessionError !== null ? <p role="alert" data-testid="assistant-new-session-error">{newSessionError}</p> : null}
          <ErrorBanner error={newSession.error} onRetry={() => void newSession.retry().then(applyNewSession)} retryDisabled={newSession.retryDisabled} />
        </Notice> : null}

        <Card as="section" className="assistant-chat__composer">
          <form onSubmit={handleSubmit} noValidate aria-label="Ask a question" data-testid="assistant-question-form" className="assistant-chat__composer-form">
            <div className="field">
              <label className="field__label" htmlFor={inputId}>Your question</label>
              <textarea
                id={inputId}
                className="textarea"
                rows={4}
                value={input}
                disabled={inputDisabled}
                readOnly={pending}
                aria-describedby={counterId}
                onChange={(event) => setInput(event.target.value)}
              />
              <p id={counterId} className="assistant-chat__counter" data-testid="assistant-char-counter">{`${remaining} of ${MAX_QUESTION_LENGTH} characters remaining`}</p>
            </div>
            <div className="assistant-chat__composer-actions">
              <Button type="submit" disabled={sendDisabled}>Send</Button>
            </div>
          </form>
        </Card>
      </div>
    </section>
  );
}
