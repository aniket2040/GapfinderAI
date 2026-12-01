/**
 * Integration tests for the Assistant_Chat (SessionListScreen and ChatScreen).
 *
 * The real screens run inside the real SessionProvider, SessionManager, SDK client, request
 * runner and a MemoryRouter. Only the network (`fetch`) is replaced by a small in-memory backend.
 *
 * Validates: Requirements 13.6, 13.8, 13.9, 13.10, 13.12
 */
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ERROR_CODE_MESSAGES } from "../../src/errors/errorMessages";
import {
  ANSWER_NOT_AVAILABLE_NOTICE,
  ChatScreen,
  EMPTY_HISTORY_PROMPT,
  SESSION_ENDED_NOTICE,
} from "../../src/screens/assistant/ChatScreen";
import { SessionListScreen } from "../../src/screens/assistant/SessionListScreen";
import { SessionManager } from "../../src/session/SessionManager";
import { SessionProvider } from "../../src/session/SessionProvider";

const BASE = "http://api.test";
const USER_ID = "99999999-9999-4999-8999-999999999999";
const TOPIC_ID = "55555555-5555-4555-8555-555555555555";

// ---------------------------------------------------------------------------
// In-memory backend
// ---------------------------------------------------------------------------

function reply(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function codedError(status: number, code: string, message: string): Response {
  return reply(status, { detail: { code, message } });
}

function base64Url(value: unknown): string {
  return btoa(JSON.stringify(value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function accessToken(): string {
  return `${base64Url({ alg: "none" })}.${base64Url({ sub: USER_ID, role: "student" })}.sig`;
}

type Result = Response | Promise<Response>;

interface Backend {
  list: (url: URL) => Result;
  start: (body: Record<string, unknown>) => Result;
  history: (sessionId: string) => Result;
  ask: (sessionId: string, body: Record<string, unknown>) => Result;
}

interface RecordedRequest {
  method: string;
  url: URL;
  body: Record<string, unknown>;
}

function makeFetch(backend: Backend) {
  const requests: RecordedRequest[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = new URL(String(input));
    if (url.pathname === "/api/auth/login") {
      return reply(200, { access_token: accessToken(), refresh_token: "refresh-1", token_type: "bearer", expires_in: 900 });
    }
    const method = (init?.method ?? "GET").toUpperCase();
    const body = typeof init?.body === "string" && init.body !== "" ? (JSON.parse(init.body) as Record<string, unknown>) : {};
    requests.push({ method, url, body });

    if (url.pathname === "/api/assistant/sessions") {
      return method === "POST" ? backend.start(body) : backend.list(url);
    }
    const messages = /^\/api\/assistant\/sessions\/([^/]+)\/messages$/.exec(url.pathname);
    if (messages) {
      const id = decodeURIComponent(messages[1]);
      return method === "POST" ? backend.ask(id, body) : backend.history(id);
    }
    return reply(404, { detail: "unexpected request" });
  });
  const calls = (method: string, pattern: RegExp): RecordedRequest[] =>
    requests.filter((r) => r.method === method && pattern.test(r.url.pathname));
  return { fetchMock, calls };
}

// ---------------------------------------------------------------------------
// Response builders
// ---------------------------------------------------------------------------

// Session ids are unique per test because the "ended" marker lives for the whole test file.
let sessionCounter = 0;
function newSessionId(): string {
  sessionCounter += 1;
  return `aaaaaaaa-0000-4000-8000-${String(sessionCounter).padStart(12, "0")}`;
}

interface SessionJson {
  id: string;
  user_id: string;
  topic_id: string | null;
  started_at: string;
  ended_at: string | null;
  is_active: boolean;
}

function sessionJson(id: string, opts: { active?: boolean; topicId?: string | null; startedAt?: string } = {}): SessionJson {
  const active = opts.active ?? true;
  return {
    id,
    user_id: USER_ID,
    topic_id: opts.topicId ?? null,
    started_at: opts.startedAt ?? "2024-05-01T10:00:00Z",
    ended_at: active ? null : "2024-05-01T11:00:00Z",
    is_active: active,
  };
}

function historyJson(sessionId: string, messages: Array<[string, string, string]> = []): Record<string, unknown> {
  return {
    session_id: sessionId,
    messages: messages.map(([role, content, timestamp], index) => ({
      id: `${sessionId.slice(0, 24)}${String(index).padStart(12, "0")}`,
      session_id: sessionId,
      role,
      content,
      citations: [],
      timestamp,
    })),
  };
}

const EARLIER: Array<[string, string, string]> = [
  ["user", "What is a limit?", "2024-05-01T10:01:00Z"],
  ["assistant", "A limit is the value a function approaches.", "2024-05-01T10:01:30Z"],
];

function answerJson(
  sessionId: string,
  question: string,
  opts: { answer?: string; confidence?: number; available?: boolean; citations?: Array<Record<string, unknown>> } = {},
): Record<string, unknown> {
  return {
    session_id: sessionId,
    question_message_id: "bbbbbbbb-0000-4000-8000-000000000001",
    answer_message_id: "bbbbbbbb-0000-4000-8000-000000000002",
    question,
    answer: opts.answer ?? "A derivative is a rate of change.",
    citations: opts.citations ?? [],
    confidence: opts.confidence ?? 0.876,
    answer_available: opts.available ?? true,
    invalid_citations: [],
    asked_at: "2024-05-01T10:05:00Z",
    answered_at: "2024-05-01T10:05:03Z",
  };
}

function chatBackend(sessionId: string, overrides: Partial<Backend> = {}): Backend {
  return {
    list: () => reply(200, { sessions: [sessionJson(sessionId)] }),
    start: () => reply(201, sessionJson(newSessionId())),
    history: (id) => reply(200, historyJson(id, EARLIER)),
    ask: (id, body) => reply(200, answerJson(id, String(body.question))),
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

async function renderAssistant(backend: Backend, address: string, session?: SessionJson) {
  const { fetchMock, calls } = makeFetch(backend);
  const manager = new SessionManager({ baseUrl: BASE, fetch: fetchMock as unknown as typeof fetch });
  await manager.login("student@example.com", "Password1!");
  const user = userEvent.setup();
  const entry = session ? { pathname: address, state: { session } } : address;
  render(
    <SessionProvider manager={manager}>
      <MemoryRouter initialEntries={[entry]}>
        <Routes>
          <Route path="/assistant" element={<SessionListScreen />} />
          <Route path="/assistant/:sessionId" element={<ChatScreen />} />
        </Routes>
      </MemoryRouter>
    </SessionProvider>,
  );
  return { user, calls, fetchMock };
}

async function openChat(backend: Backend, session: SessionJson) {
  const result = await renderAssistant(backend, `/assistant/${session.id}`, session);
  // Wait for the history so the input is enabled (or the failure is shown).
  await waitFor(() => expect(screen.queryByText(/Loading messages/)).not.toBeInTheDocument());
  return result;
}

const question = () => screen.getByLabelText("Your question") as HTMLTextAreaElement;
const sendButton = () => screen.getByRole("button", { name: "Send" });
const messageContents = () => screen.queryAllByTestId("assistant-message-content").map((n) => n.textContent);

beforeEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
});

afterEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
});

// ---------------------------------------------------------------------------
// Send success (Req 13.6, 13.8)
// ---------------------------------------------------------------------------

describe("Assistant_Chat: send success", () => {
  it("clears the input and shows the question and a slow-call indicator at once, then shows the answer with confidence and sources", async () => {
    const session = sessionJson(newSessionId());
    let release: (response: Response) => void = () => undefined;
    const pending = new Promise<Response>((resolve) => {
      release = resolve;
    });
    const citations = [{ document_id: "cccccccc-0000-4000-8000-000000000001", file_name: "calculus.pdf", chunk_index: 2, snippet: "Rate of change of a function." }];
    const { user, calls } = await openChat(chatBackend(session.id, { ask: () => pending }), session);

    expect(messageContents()).toEqual(EARLIER.map((m) => m[1]));
    expect(sendButton()).toBeDisabled();

    await user.type(question(), "What is a derivative?");
    expect(screen.getByTestId("assistant-char-counter")).toHaveTextContent("1979 of 2000 characters remaining");
    await user.click(sendButton());

    // Before the response arrives (Req 13.6).
    await waitFor(() => expect(calls("POST", /\/messages$/)).toHaveLength(1));
    expect(calls("POST", /\/messages$/)[0].body).toEqual({ question: "What is a derivative?" });
    expect(question().value).toBe("");
    expect(messageContents()).toEqual([...EARLIER.map((m) => m[1]), "What is a derivative?"]);
    expect(screen.getByTestId("slow-call-message")).toBeInTheDocument();
    expect(sendButton()).toBeDisabled();

    release(reply(200, answerJson(session.id, "What is a derivative?", { citations })));

    expect(await screen.findByText("A derivative is a rate of change.")).toBeInTheDocument();
    expect(messageContents()).toEqual([...EARLIER.map((m) => m[1]), "What is a derivative?", "A derivative is a rate of change."]);
    expect(screen.getByTestId("assistant-confidence")).toHaveTextContent("Confidence: 88%");
    expect(screen.getByTestId("citation-file")).toHaveTextContent("calculus.pdf");
    expect(screen.getByTestId("citation-snippet")).toHaveTextContent("Rate of change of a function.");
    expect(screen.queryByTestId("slow-call-message")).not.toBeInTheDocument();
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(question().value).toBe("");
    expect(question()).toBeEnabled();
  });

  it("shows the answer with a notice and no error when answer_available is false", async () => {
    const session = sessionJson(newSessionId());
    const backend = chatBackend(session.id, {
      ask: (id, body) =>
        reply(200, answerJson(id, String(body.question), { answer: "I could not find this in your materials.", available: false, confidence: 0 })),
    });
    const { user } = await openChat(backend, session);

    await user.type(question(), "Who won the 1966 World Cup?");
    await user.click(sendButton());

    expect(await screen.findByText("I could not find this in your materials.")).toBeInTheDocument();
    expect(screen.getByTestId("assistant-answer-unavailable")).toHaveTextContent(ANSWER_NOT_AVAILABLE_NOTICE);
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(question()).toBeEnabled();
  });
});

// ---------------------------------------------------------------------------
// Rollback on error (Req 13.9)
// ---------------------------------------------------------------------------

describe("Assistant_Chat: rollback on error", () => {
  it("removes the unanswered question, restores the exact text, shows the presented error and keeps earlier messages", async () => {
    const session = sessionJson(newSessionId());
    const backend = chatBackend(session.id, {
      ask: () => codedError(500, "ASSISTANT_UNAVAILABLE", "raw server text"),
    });
    const { user, calls } = await openChat(backend, session);
    const text = "  What is   a derivative?  ";

    await user.type(question(), text);
    await user.click(sendButton());

    const banner = await screen.findByTestId("error-banner");
    expect(banner).toHaveTextContent(ERROR_CODE_MESSAGES.ASSISTANT_UNAVAILABLE);
    expect(calls("POST", /\/messages$/)).toHaveLength(1);
    expect(calls("POST", /\/messages$/)[0].body).toEqual({ question: text });

    // Question text is back in the input, byte for byte, and the conversation is as before.
    expect(question().value).toBe(text);
    expect(messageContents()).toEqual(EARLIER.map((m) => m[1]));
    expect(screen.getAllByTestId("assistant-message")).toHaveLength(EARLIER.length);
    expect(question()).toBeEnabled();
    expect(sendButton()).toBeEnabled();
    expect(screen.queryByTestId("assistant-session-ended")).not.toBeInTheDocument();
  });

  it("restores the question after a 503 and Retry resends the same text", async () => {
    const session = sessionJson(newSessionId());
    let asks = 0;
    const backend = chatBackend(session.id, {
      ask: (id, body) => {
        asks += 1;
        return asks === 1 ? codedError(503, "ASSISTANT_UNAVAILABLE", "try later") : reply(200, answerJson(id, String(body.question)));
      },
    });
    const { user, calls } = await openChat(backend, session);

    await user.type(question(), "Explain limits again");
    await user.click(sendButton());

    const banner = await screen.findByTestId("error-banner");
    expect(banner).toHaveAttribute("data-kind", "serviceUnavailable");
    expect(question().value).toBe("Explain limits again");
    expect(messageContents()).toEqual(EARLIER.map((m) => m[1]));

    await user.click(within(banner).getByRole("button", { name: /^Retry/ }));

    expect(await screen.findByText("A derivative is a rate of change.")).toBeInTheDocument();
    const sent = calls("POST", /\/messages$/);
    expect(sent).toHaveLength(2);
    expect(sent[1].body).toEqual({ question: "Explain limits again" });
    expect(messageContents()).toEqual([...EARLIER.map((m) => m[1]), "Explain limits again", "A derivative is a rate of change."]);
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// SESSION_ENDED (Req 13.10)
// ---------------------------------------------------------------------------

describe("Assistant_Chat: SESSION_ENDED", () => {
  it("restores the question, disables the input and send, shows no error banner and offers a new session with the same topic", async () => {
    const session = sessionJson(newSessionId(), { topicId: TOPIC_ID });
    const created = sessionJson(newSessionId(), { topicId: TOPIC_ID });
    const backend = chatBackend(session.id, {
      ask: () => codedError(409, "SESSION_ENDED", "ended"),
      start: () => reply(201, created),
      history: (id) => reply(200, id === created.id ? historyJson(id) : historyJson(id, EARLIER)),
    });
    const { user, calls } = await openChat(backend, session);

    await user.type(question(), "One more question");
    await user.click(sendButton());

    const ended = await screen.findByTestId("assistant-session-ended");
    expect(ended).toHaveTextContent(SESSION_ENDED_NOTICE);
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(question().value).toBe("One more question");
    expect(question()).toBeDisabled();
    expect(sendButton()).toBeDisabled();
    expect(messageContents()).toEqual(EARLIER.map((m) => m[1]));

    await user.click(within(ended).getByRole("button", { name: "Start a new session with the same topic" }));

    const starts = calls("POST", /\/api\/assistant\/sessions$/);
    expect(starts).toHaveLength(1);
    expect(starts[0].body).toEqual({ topic_id: TOPIC_ID });
    // The new session opens with an empty conversation and an enabled input.
    expect(await screen.findByTestId("assistant-empty-history")).toHaveTextContent(EMPTY_HISTORY_PROMPT);
    expect(question()).toBeEnabled();
    expect(question().value).toBe("");
    expect(screen.queryByTestId("assistant-session-ended")).not.toBeInTheDocument();
  });

  it("marks the session Ended in the session list even when the list still reports it as active", async () => {
    const session = sessionJson(newSessionId());
    const backend = chatBackend(session.id, { ask: () => codedError(409, "SESSION_ENDED", "ended") });
    const { user } = await openChat(backend, session);

    await user.type(question(), "Still there?");
    await user.click(sendButton());
    await screen.findByTestId("assistant-session-ended");

    await user.click(screen.getByRole("link", { name: "All sessions" }));

    const items = await screen.findAllByTestId("assistant-session-item");
    expect(items).toHaveLength(1);
    expect(within(items[0]).getByTestId("assistant-session-status")).toHaveTextContent("Ended");
  });
});

// ---------------------------------------------------------------------------
// History load failure (Req 13.12)
// ---------------------------------------------------------------------------

describe("Assistant_Chat: history load failure", () => {
  it("shows the presented error, keeps the input disabled and reloads the history on retry", async () => {
    const session = sessionJson(newSessionId());
    let loads = 0;
    const backend = chatBackend(session.id, {
      history: (id) => {
        loads += 1;
        return loads === 1 ? codedError(500, "ASSISTANT_UNAVAILABLE", "raw server text") : reply(200, historyJson(id, EARLIER));
      },
    });
    const { user, calls } = await openChat(backend, session);

    const banner = await screen.findByTestId("error-banner");
    expect(banner).toHaveTextContent(ERROR_CODE_MESSAGES.ASSISTANT_UNAVAILABLE);
    expect(question()).toBeDisabled();
    expect(sendButton()).toBeDisabled();
    expect(screen.queryByTestId("assistant-messages")).not.toBeInTheDocument();
    expect(screen.queryByTestId("assistant-empty-history")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Retry loading messages" }));

    expect(await screen.findByTestId("assistant-messages")).toBeInTheDocument();
    expect(messageContents()).toEqual(EARLIER.map((m) => m[1]));
    expect(calls("GET", /\/messages$/)).toHaveLength(2);
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Retry loading messages" })).not.toBeInTheDocument();
    expect(question()).toBeEnabled();

    await user.type(question(), "Now it works");
    expect(sendButton()).toBeEnabled();
  });

  it("offers the banner Retry for an unavailable service and keeps the input disabled until the reload succeeds", async () => {
    const session = sessionJson(newSessionId());
    let loads = 0;
    const backend = chatBackend(session.id, {
      history: (id) => {
        loads += 1;
        return loads === 1 ? codedError(503, "ASSISTANT_UNAVAILABLE", "try later") : reply(200, historyJson(id));
      },
    });
    const { user } = await openChat(backend, session);

    const banner = await screen.findByTestId("error-banner");
    expect(banner).toHaveAttribute("data-kind", "serviceUnavailable");
    expect(question()).toBeDisabled();

    await user.click(within(banner).getByRole("button", { name: /^Retry/ }));

    expect(await screen.findByTestId("assistant-empty-history")).toBeInTheDocument();
    expect(question()).toBeEnabled();
  });
});

// ---------------------------------------------------------------------------
// Session list to chat flow
// ---------------------------------------------------------------------------

describe("Assistant_Chat: session list", () => {
  it("lists sessions, opens one from the list and sends a question", async () => {
    const active = sessionJson(newSessionId(), { startedAt: "2024-05-02T10:00:00Z" });
    const done = sessionJson(newSessionId(), { active: false, startedAt: "2024-05-01T10:00:00Z" });
    const backend = chatBackend(active.id, { list: () => reply(200, { sessions: [active, done] }) });
    const { user } = await renderAssistant(backend, "/assistant");

    const items = await screen.findAllByTestId("assistant-session-item");
    expect(items.map((i) => within(i).getByTestId("assistant-session-status").textContent)).toEqual(["Active", "Ended"]);

    await user.click(within(items[0]).getByRole("link", { name: "No topic" }));
    expect(await screen.findByTestId("assistant-chat")).toBeInTheDocument();
    await waitFor(() => expect(messageContents()).toEqual(EARLIER.map((m) => m[1])));

    await user.type(question(), "What is a derivative?");
    await user.click(sendButton());
    expect(await screen.findByText("A derivative is a rate of change.")).toBeInTheDocument();
  });

  it("starts a session with no topic and opens it with an empty conversation", async () => {
    const created = sessionJson(newSessionId());
    const backend = chatBackend(created.id, {
      list: () => reply(200, { sessions: [] }),
      start: () => reply(201, created),
      history: (id) => reply(200, historyJson(id)),
    });
    const { user, calls } = await renderAssistant(backend, "/assistant");

    await screen.findByTestId("assistant-session-list-empty");
    await user.click(screen.getByRole("button", { name: "Start session" }));

    expect(await screen.findByTestId("assistant-empty-history")).toBeInTheDocument();
    expect(calls("POST", /\/api\/assistant\/sessions$/)[0].body).toEqual({});
    expect(await screen.findByLabelText("Your question")).toBeEnabled();
  });
});
