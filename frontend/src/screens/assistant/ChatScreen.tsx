/**
 * Assistant chat (Req 13.4-13.12, 5.2, 4.7).
 *
 * Opening a session loads the full message history (oldest first). A failed load shows the
 * error with a retry control and keeps the input disabled until the history loads (13.12).
 * A 404 shows the "not found" screen (4.7).
 *
 * Sending a question (a Slow_Call) clears the input and shows the question in the conversation
 * at once (13.6). On success the answer is added with its confidence and Citations (13.7); an
 * answer with `answer_available` false gets a notice and no error (13.8). On any error other
 * than `SESSION_ENDED` the unanswered question is removed and its exact text is put back in the
 * input (13.9). `SESSION_ENDED` does the same, then disables the input and offers a new session
 * with the same topic (13.10). The code never reaches the generic error table.
 *
 * A session that is not active is shown read-only with the same new-session control (13.11).
 * The backend has no endpoint for one session, so `is_active` and `topic_id` come from the
 * navigation state of the list screen, or from the session list when the chat is opened by
 * address.
 */
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import type { AssistantAnswer, AssistantSession, CitationPreview, GapFinderClient } from "@gapfinder/api-client";

import { Citations } from "../../components/Citations";
import { ErrorBanner } from "../../components/ErrorBanner";
import { PendingIndicator } from "../../components/PendingIndicator";
import { confidencePercent, oldestFirst, roleLabel, toCitations } from "../../logic/assistant/chat";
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
const SEND_FIELDS = ["question"];

/** Pages of 200 sessions that are searched for the open session when it is not in the navigation state. */
const LOOKUP_PAGE_SIZE = 200;
const LOOKUP_MAX_PAGES = 10;

interface ChatMessage {
  key: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string | null;
  citations: CitationPreview[];
  /** Confidence 0 to 1 of an answer received in this view. */
  confidence: number | null;
  /** False for an answer that says the materials do not cover the question. */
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

/** Finds a session in the session list pages. `null` when it is not in the first pages. */
async function findSession(
  client: GapFinderClient,
  sessionId: string,
  signal: AbortSignal,
): Promise<AssistantSession | null> {
  for (let page = 0; page < LOOKUP_MAX_PAGES; page += 1) {
    const response = await client.listSessions({ limit: LOOKUP_PAGE_SIZE, offset: page * LOOKUP_PAGE_SIZE }, { signal });
    const found = response.sessions.find((session) => session.id === sessionId);
    if (found !== undefined) return found;
    if (response.sessions.length < LOOKUP_PAGE_SIZE) return null;
  }
  return null;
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

  // Inputs of the last run. The request functions read them, so a retry resends the same call.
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
    // `applyHistory` only calls state setters.
  }, [runHistory]);

  const sessionActive = (session === null || isSessionActive(session)) && !endedByServer;
  const inputDisabled = !loaded || !sessionActive;
  const pending = send.pending;

  /** Shows the question, sends it and applies the outcome (Req 13.6-13.10). */
  async function dispatch(question: string, mode: "run" | "retry"): Promise<void> {
    pendingCounter.current += 1;
    const optimisticKey = `pending-${pendingCounter.current}`;
    questionRef.current = question;
    setMessages((current) => [
      ...current,
      {
        key: optimisticKey,
        role: "user",
        content: question,
        timestamp: new Date().toISOString(),
        citations: [],
        confidence: null,
        answerAvailable: true,
      },
    ]);
    setInput((current) => (current === question ? "" : current));

    const outcome = mode === "run" ? await send.run() : await send.retry();

    if (outcome?.kind === "answered") {
      const { answer } = outcome;
      setMessages((current) =>
        current
          .map((message) =>
            message.key === optimisticKey
              ? { ...message, key: answer.question_message_id, timestamp: answer.asked_at ?? message.timestamp }
              : message,
          )
          .concat({
            key: answer.answer_message_id,
            role: "assistant",
            content: answer.answer,
            timestamp: answer.answered_at ?? null,
            citations: toCitations(answer.citations),
            confidence: answer.confidence,
            answerAvailable: answer.answer_available,
          }),
      );
      return;
    }

    // Error, timeout or SESSION_ENDED: the unanswered question goes back to the input.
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
    const state: ChatLocationState = { session: outcome.session };
    navigate(`/assistant/${outcome.session.id}`, { state });
  }

  if (missing) return <NotFoundScreen resourceType="assistantSession" />;

  const remaining = remainingCharacters(input);
  const sendDisabled = inputDisabled || send.pending || send.submitDisabled || !canSendQuestion(input);
  const topicId = session?.topic_id ?? null;
  const entry = topicId === null ? undefined : getEntry(registry, topicId);
  const historyFailed = history.error !== null && !loaded;
  const retryOnBanner = history.error?.kind === "serviceUnavailable" || history.error?.kind === "network";

  return (
    <section aria-labelledby={`${baseId}-heading`} data-testid="assistant-chat">
      <h1 id={`${baseId}-heading`} tabIndex={-1}>
        Assistant chat
      </h1>
      <p data-testid="assistant-chat-topic">{`Topic: ${entry ? topicLabel(entry) : "No topic"}`}</p>
      <p>
        <Link to="/assistant">All sessions</Link>
      </p>

      {history.pending ? <PendingIndicator label="Loading messages" /> : null}
      {historyFailed ? (
        <>
          <ErrorBanner
            error={history.error}
            onRetry={() => void history.retry().then(applyHistory)}
            retryDisabled={history.retryDisabled}
          />
          {retryOnBanner ? null : (
            <button type="button" disabled={history.retryDisabled} onClick={() => void history.retry().then(applyHistory)}>
              Retry loading messages
            </button>
          )}
        </>
      ) : null}

      {loaded ? (
        messages.length === 0 ? (
          <p data-testid="assistant-empty-history">{EMPTY_HISTORY_PROMPT}</p>
        ) : (
          <ol aria-label="Conversation" data-testid="assistant-messages" style={{ listStyle: "none", margin: 0, padding: 0 }}>
            {messages.map((message) => (
              <li key={message.key} data-testid="assistant-message" data-role={message.role}>
                <p style={{ margin: "0.5rem 0 0" }}>
                  <strong data-testid="assistant-message-role">{roleLabel(message.role)}</strong>
                  {message.timestamp ? <span>{`, ${formatLocalDateTime(message.timestamp)}`}</span> : null}
                </p>
                <p style={{ margin: 0, whiteSpace: "pre-wrap" }} data-testid="assistant-message-content">
                  {message.content}
                </p>
                {message.role === "assistant" && message.confidence !== null ? (
                  <>
                    {message.answerAvailable ? null : (
                      <p data-testid="assistant-answer-unavailable">{ANSWER_NOT_AVAILABLE_NOTICE}</p>
                    )}
                    <p data-testid="assistant-confidence">{`Confidence: ${confidencePercent(message.confidence)}%`}</p>
                  </>
                ) : null}
                {message.role === "assistant" ? <Citations citations={message.citations} /> : null}
              </li>
            ))}
          </ol>
        )
      ) : null}

      {pending ? (
        <PendingIndicator label="Waiting for the answer" slowCall slowCallMessage={send.slowCallMessage ?? undefined} />
      ) : null}

      <ErrorBanner error={send.error} onRetry={handleRetrySend} retryDisabled={send.pending || send.retryDisabled} />

      {loaded && !sessionActive ? (
        <div data-testid="assistant-session-ended">
          <p role="status">{SESSION_ENDED_NOTICE}</p>
          <button
            type="button"
            disabled={newSession.pending || newSession.submitDisabled}
            onClick={() => {
              if (newSession.pending) return;
              setNewSessionError(null);
              void newSession.run().then(applyNewSession);
            }}
          >
            Start a new session with the same topic
          </button>
          {newSession.pending ? <PendingIndicator label="Starting session" /> : null}
          {newSessionError !== null ? (
            <p role="alert" data-testid="assistant-new-session-error">
              {newSessionError}
            </p>
          ) : null}
          <ErrorBanner
            error={newSession.error}
            onRetry={() => void newSession.retry().then(applyNewSession)}
            retryDisabled={newSession.retryDisabled}
          />
        </div>
      ) : null}

      <form onSubmit={handleSubmit} noValidate aria-label="Ask a question" data-testid="assistant-question-form">
        <label htmlFor={inputId}>Your question</label>
        <textarea
          id={inputId}
          rows={4}
          value={input}
          disabled={inputDisabled}
          readOnly={pending}
          aria-describedby={counterId}
          onChange={(event) => setInput(event.target.value)}
          style={{ display: "block", width: "100%" }}
        />
        <p id={counterId} data-testid="assistant-char-counter">
          {`${remaining} of ${MAX_QUESTION_LENGTH} characters remaining`}
        </p>
        <button type="submit" disabled={sendDisabled}>
          Send
        </button>
      </form>
    </section>
  );
}
