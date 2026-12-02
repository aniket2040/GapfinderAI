/**
 * Integration tests for the Quiz_Player (the real `QuizPlayerScreen`, the real
 * `SessionProvider`/`SessionManager`, the real SDK client and a fake `fetch` backend).
 *
 * Covers resume behaviour, the answer outcomes (failed and pending evaluation,
 * `ATTEMPT_EXPIRED`, `ATTEMPT_NOT_IN_PROGRESS`, `ANSWER_ALREADY_EVALUATED`), the remaining-time
 * display with fake timers, and reopening a stored attempt.
 *
 * Requirements: 9.2, 9.6, 9.8, 9.9, 9.10, 9.11, 9.12, 9.15, 9.18
 */
import { act, cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { QuizPlayerScreen } from "../../src/screens/quizzes/QuizPlayerScreen";
import { SessionManager } from "../../src/session/SessionManager";
import { SessionProvider } from "../../src/session/SessionProvider";
import { attemptsKey } from "../../src/stores/storage";

const BASE = "http://api.test";
const USER_ID = "11111111-1111-4111-8111-111111111111";
const QUIZ_ID = "aaaaaaaa-0000-4000-8000-00000000000a";
const ATTEMPT_ID = "bbbbbbbb-0000-4000-8000-00000000000b";
const Q1 = "q1000000-0000-4000-8000-000000000001";
const Q2 = "q2000000-0000-4000-8000-000000000002";
const Q3 = "q3000000-0000-4000-8000-000000000003";

// ---------------------------------------------------------------------------
// Fake backend
// ---------------------------------------------------------------------------

function b64url(value: unknown): string {
  return btoa(JSON.stringify(value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function accessToken(): string {
  return `${b64url({ alg: "none", typ: "JWT" })}.${b64url({ sub: USER_ID, role: "student" })}.sig`;
}

type Responder = () => Response | Promise<Response>;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

const ok = (body: unknown, status = 200): Responder => () => jsonResponse(body, status);
const domainError = (status: number, code: string, message: string): Responder => () =>
  jsonResponse({ detail: { code, message } }, status);

interface RecordedCall {
  method: string;
  path: string;
  body: unknown;
}

class FakeBackend {
  readonly calls: RecordedCall[] = [];
  private readonly queues = new Map<string, Responder[]>();

  on(method: string, path: string, ...responders: Responder[]): this {
    const key = `${method} ${path}`;
    this.queues.set(key, [...(this.queues.get(key) ?? []), ...responders]);
    return this;
  }

  callsTo(method: string, path: string): RecordedCall[] {
    return this.calls.filter((c) => c.method === method && c.path === path);
  }

  readonly fetch: typeof fetch = async (input, init) => {
    const url = new URL(String(input));
    const method = init?.method ?? "GET";
    const raw = init?.body;
    this.calls.push({
      method,
      path: url.pathname,
      body: typeof raw === "string" ? (JSON.parse(raw) as unknown) : undefined,
    });
    const next = this.queues.get(`${method} ${url.pathname}`)?.shift();
    if (next === undefined) return jsonResponse({ detail: "unexpected call" }, 500);
    return next();
  };
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const QUESTIONS = [
  {
    id: Q1,
    question_type: "multiple_choice",
    difficulty: "easy",
    topic_id: "t1",
    question_text: "Capital of France?",
    options: { A: "Paris", B: "Rome" },
    citations: [{ file_name: "geo.pdf", snippet: "Paris is the capital." }],
  },
  {
    id: Q2,
    question_type: "true_false",
    difficulty: "easy",
    topic_id: "t1",
    question_text: "The sky is green.",
    options: null,
    citations: [],
  },
  {
    id: Q3,
    question_type: "short_answer",
    difficulty: "medium",
    topic_id: "t1",
    question_text: "Explain gravity.",
    options: null,
    citations: [],
  },
];

function makeAttempt(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  const answered = (overrides.answered_question_ids as string[] | undefined) ?? [];
  return {
    attempt_id: ATTEMPT_ID,
    quiz_id: QUIZ_ID,
    quiz_title: "Geography basics",
    status: "in_progress",
    started_at: "2025-01-01T10:00:00Z",
    expires_at: null,
    questions: QUESTIONS,
    answered_question_ids: answered,
    progress: { answered: answered.length, total: QUESTIONS.length },
    ...overrides,
  };
}

function answerResponse(questionId: string, answer: string, answered: number, status = "evaluated") {
  return {
    answer_id: `ans-${questionId}`,
    attempt_id: ATTEMPT_ID,
    question_id: questionId,
    answer,
    submitted_at: "2025-01-01T10:01:00Z",
    evaluation_status: status,
    progress: { answered, total: QUESTIONS.length },
    updated: false,
  };
}

const ANSWERS_PATH = `/api/attempts/${ATTEMPT_ID}/answers`;
const START_PATH = `/api/quizzes/${QUIZ_ID}/attempts`;
const ATTEMPT_PATH = `/api/attempts/${ATTEMPT_ID}`;

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

async function signIn(backend: FakeBackend): Promise<SessionManager> {
  backend.on(
    "POST",
    "/api/auth/login",
    ok({ access_token: accessToken(), refresh_token: "refresh-token", token_type: "bearer" }),
  );
  const manager = new SessionManager({ baseUrl: BASE, fetch: backend.fetch });
  await manager.login("student@example.com", "password");
  return manager;
}

function tree(manager: SessionManager, path: string) {
  return (
    <SessionProvider manager={manager}>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path="/quizzes/:quizId" element={<QuizPlayerScreen />} />
          <Route path="/attempts/:attemptId" element={<QuizPlayerScreen />} />
          <Route path="/quizzes" element={<p>Quiz list</p>} />
          <Route path="/gaps" element={<p>Gap report page</p>} />
        </Routes>
      </MemoryRouter>
    </SessionProvider>
  );
}

async function renderAt(backend: FakeBackend, path: string) {
  const manager = await signIn(backend);
  return render(tree(manager, path));
}

/** Opens the attempt through the start control with the given start response. */
async function startWith(backend: FakeBackend, status: 200 | 201, attempt: Record<string, unknown>) {
  backend.on("POST", START_PATH, ok(attempt, status));
  const user = userEvent.setup();
  await renderAt(backend, `/quizzes/${QUIZ_ID}`);
  await user.click(await screen.findByRole("button", { name: "Start quiz" }));
  await screen.findByTestId("quiz-player");
  return user;
}

function questionHeading(): string {
  return screen.getByTestId("quiz-question-heading").textContent ?? "";
}

function progress(): string {
  return screen.getByTestId("quiz-progress").textContent ?? "";
}

beforeEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
});

afterEach(() => {
  vi.useRealTimers();
  window.localStorage.clear();
  window.sessionStorage.clear();
});

// ---------------------------------------------------------------------------
// Start and resume (9.1, 9.2, 9.15)
// ---------------------------------------------------------------------------

describe("Quiz_Player: start and resume", () => {
  it("opens the first question without a notice when the attempt is created (201)", async () => {
    await startWith(new FakeBackend(), 201, makeAttempt());

    expect(screen.queryByTestId("quiz-resume-notice")).not.toBeInTheDocument();
    expect(questionHeading()).toBe("Question 1 of 3");
    expect(screen.getByTestId("quiz-question-text")).toHaveTextContent("Capital of France?");
    expect(progress()).toBe("0 of 3 answered");

    // The player keeps the question, answer choices, sources and action in one focused surface.
    const surface = screen.getByTestId("quiz-answer-form");
    expect(surface).toHaveClass("card", "quiz-player__question-surface");
    expect(within(surface).getByLabelText("A. Paris").closest("label")).toHaveClass("quiz-player__answer-choice");
    expect(within(surface).getByRole("button", { name: "Submit answer" })).toHaveClass("btn--primary");
    const sources = within(surface).getByText("Sources (1)").closest("details");
    expect(sources).not.toHaveAttribute("open");
    expect(within(sources as HTMLElement).getByText("geo.pdf")).toBeInTheDocument();
  });

  it("shows the resume notice and opens the first unanswered question (200)", async () => {
    await startWith(new FakeBackend(), 200, makeAttempt({ answered_question_ids: [Q1] }));

    expect(screen.getByTestId("quiz-resume-notice")).toHaveTextContent("Resuming your earlier attempt");
    expect(questionHeading()).toBe("Question 2 of 3");
    expect(screen.getByTestId("quiz-question-text")).toHaveTextContent("The sky is green.");
    expect(progress()).toBe("1 of 3 answered");
  });

  it("skips answered questions that are not a prefix of the quiz order (200)", async () => {
    await startWith(new FakeBackend(), 200, makeAttempt({ answered_question_ids: [Q2, Q1] }));

    expect(questionHeading()).toBe("Question 3 of 3");
    expect(screen.getByLabelText("Your answer")).toBeInTheDocument();
  });

  it("opens the summary when every question is already answered (200)", async () => {
    await startWith(new FakeBackend(), 200, makeAttempt({ answered_question_ids: [Q1, Q2, Q3] }));

    expect(screen.getByTestId("quiz-resume-notice")).toHaveTextContent("Resuming your earlier attempt");
    const summary = screen.getByTestId("quiz-summary");
    expect(summary).toHaveTextContent("You answered 3 of 3 questions.");
    expect(within(summary).getByRole("link", { name: "Review gaps" })).toHaveAttribute("href", "/gaps");
    expect(within(summary).getByRole("link", { name: "Return to dashboard" })).toHaveAttribute("href", "/dashboard");
    expect(within(summary).getByRole("link", { name: "Review gaps" })).toHaveClass("btn--primary");
    expect(within(summary).getByRole("link", { name: "Return to dashboard" })).toHaveClass("btn--secondary");
    expect(screen.queryByTestId("quiz-answer-form")).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Answer outcomes
// ---------------------------------------------------------------------------

describe("Quiz_Player: answer submission outcomes", () => {
  it("moves on and updates the progress after a successful answer (9.6)", async () => {
    const backend = new FakeBackend().on("POST", ANSWERS_PATH, ok(answerResponse(Q1, "A", 1), 201));
    const user = await startWith(backend, 201, makeAttempt());

    await user.click(screen.getByLabelText("A. Paris"));
    await user.click(screen.getByRole("button", { name: "Submit answer" }));

    expect(await screen.findByText("1 of 3 answered")).toBeInTheDocument();
    expect(questionHeading()).toBe("Question 2 of 3");
    expect(backend.callsTo("POST", ANSWERS_PATH)[0]?.body).toEqual({ question_id: Q1, answer: "A" });
    expect(screen.queryByTestId("quiz-attention")).not.toBeInTheDocument();
  });

  it("labels a failed evaluation and resubmits the same answer without re-entry (9.8)", async () => {
    const backend = new FakeBackend().on(
      "POST",
      ANSWERS_PATH,
      ok(answerResponse(Q1, "A", 1, "failed"), 201),
      ok(answerResponse(Q1, "A", 1, "evaluated"), 200),
    );
    const user = await startWith(backend, 201, makeAttempt());

    await user.click(screen.getByLabelText("A. Paris"));
    await user.click(screen.getByRole("button", { name: "Submit answer" }));

    const attention = await screen.findByTestId("quiz-attention");
    expect(within(attention).getByTestId("quiz-attention-label")).toHaveTextContent("evaluation failed");
    const resubmit = within(attention).getByRole("button", { name: "Resubmit question 1" });
    expect(resubmit).toBeEnabled();

    await user.click(resubmit);

    await vi.waitFor(() => expect(backend.callsTo("POST", ANSWERS_PATH)).toHaveLength(2));
    const [first, second] = backend.callsTo("POST", ANSWERS_PATH);
    expect(second?.body).toEqual(first?.body);
    expect(second?.body).toEqual({ question_id: Q1, answer: "A" });
    // The evaluated answer no longer needs attention.
    await vi.waitFor(() => expect(screen.queryByTestId("quiz-attention")).not.toBeInTheDocument());
  });

  it("labels a pending evaluation as processing and disables its resubmit control (9.9)", async () => {
    const backend = new FakeBackend().on("POST", ANSWERS_PATH, ok(answerResponse(Q1, "A", 1, "pending"), 201));
    const user = await startWith(backend, 201, makeAttempt());

    await user.click(screen.getByLabelText("A. Paris"));
    await user.click(screen.getByRole("button", { name: "Submit answer" }));

    const attention = await screen.findByTestId("quiz-attention");
    expect(within(attention).getByTestId("quiz-attention-label")).toHaveTextContent("processing");
    expect(within(attention).getByRole("button", { name: "Resubmit question 1" })).toBeDisabled();
    expect(backend.callsTo("POST", ANSWERS_PATH)).toHaveLength(1);
  });

  it.each(["ATTEMPT_EXPIRED", "ATTEMPT_NOT_IN_PROGRESS"])(
    "%s ends the attempt, disables every question and keeps the answered count (9.10)",
    async (code) => {
      const backend = new FakeBackend().on(
        "POST",
        ANSWERS_PATH,
        ok(answerResponse(Q1, "A", 1), 201),
        domainError(409, code, "The attempt is over"),
      );
      const user = await startWith(backend, 201, makeAttempt());

      await user.click(screen.getByLabelText("A. Paris"));
      await user.click(screen.getByRole("button", { name: "Submit answer" }));
      await screen.findByText("1 of 3 answered");

      await user.click(screen.getByLabelText("True"));
      await user.click(screen.getByRole("button", { name: "Submit answer" }));

      expect(await screen.findByTestId("quiz-attempt-ended")).toHaveTextContent("This attempt has ended");
      expect(progress()).toBe("1 of 3 answered");
      expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
      expect(screen.getByLabelText("True")).toBeDisabled();
      expect(screen.getByLabelText("False")).toBeDisabled();
      expect(screen.getByRole("button", { name: "Submit answer" })).toBeDisabled();

      // Every other question of the attempt is locked too, including the answered one and a text question.
      await user.click(screen.getByRole("button", { name: "Question 3" }));
      expect(screen.getByLabelText("Your answer")).toBeDisabled();
      expect(screen.getByRole("button", { name: "Submit answer" })).toBeDisabled();
      await user.click(screen.getByRole("button", { name: "Question 1 (answered)" }));
      expect(screen.getByLabelText("A. Paris")).toBeDisabled();
      expect(backend.callsTo("POST", ANSWERS_PATH)).toHaveLength(2);
    },
  );

  it("ANSWER_ALREADY_EVALUATED adds the question to the answered set silently and opens the next one (9.11)", async () => {
    const backend = new FakeBackend().on(
      "POST",
      ANSWERS_PATH,
      domainError(409, "ANSWER_ALREADY_EVALUATED", "Already evaluated"),
    );
    const user = await startWith(backend, 201, makeAttempt());

    await user.click(screen.getByLabelText("A. Paris"));
    await user.click(screen.getByRole("button", { name: "Submit answer" }));

    await vi.waitFor(() => expect(questionHeading()).toBe("Question 2 of 3"));
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.queryByText(/Already evaluated/)).not.toBeInTheDocument();
    expect(screen.queryByTestId("quiz-attempt-ended")).not.toBeInTheDocument();
    expect(progress()).toBe("1 of 3 answered");
    expect(screen.getByRole("button", { name: "Question 1 (answered)" })).toBeInTheDocument();
  });

  it("ANSWER_ALREADY_EVALUATED on the last open question opens the summary (9.11)", async () => {
    const backend = new FakeBackend().on(
      "POST",
      ANSWERS_PATH,
      domainError(409, "ANSWER_ALREADY_EVALUATED", "Already evaluated"),
    );
    const user = await startWith(backend, 200, makeAttempt({ answered_question_ids: [Q1, Q2] }));

    await user.type(screen.getByLabelText("Your answer"), "Mass attracts mass.");
    await user.click(screen.getByRole("button", { name: "Submit answer" }));

    const summary = await screen.findByTestId("quiz-summary");
    expect(summary).toHaveTextContent("You answered 3 of 3 questions.");
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(progress()).toBe("3 of 3 answered");
    expect(backend.callsTo("POST", ANSWERS_PATH)[0]?.body).toEqual({
      question_id: Q3,
      answer: "Mass attracts mass.",
    });
  });
});

// ---------------------------------------------------------------------------
// Remaining time with fake timers (9.12)
// ---------------------------------------------------------------------------

describe("Quiz_Player: remaining time", () => {
  it("shows whole minutes rounded up, refreshes at least every 60 s and ends the attempt at 0", async () => {
    const backend = new FakeBackend();
    backend.on("GET", ATTEMPT_PATH, () => {
      // Built when the request is served, which is after the fake clock is set.
      return jsonResponse(makeAttempt({ expires_at: new Date(Date.now() + 150_000).toISOString() }));
    });
    const manager = await signIn(backend);

    vi.useFakeTimers({ toFake: ["Date", "setInterval", "clearInterval"] });
    vi.setSystemTime(new Date("2025-01-01T10:00:00Z"));

    render(tree(manager, `/attempts/${ATTEMPT_ID}`));

    const remaining = await screen.findByTestId("quiz-remaining-time");
    expect(remaining).toHaveTextContent("Time remaining: 3 minutes");
    expect(screen.queryByTestId("quiz-attempt-ended")).not.toBeInTheDocument();

    // Within 60 s the value has been refreshed: 90 s left is 2 minutes.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000);
    });
    expect(screen.getByTestId("quiz-remaining-time")).toHaveTextContent("Time remaining: 2 minutes");

    // 60 s left is one whole minute.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000);
    });
    expect(screen.getByTestId("quiz-remaining-time")).toHaveTextContent("Time remaining: 1 minute");
    expect(screen.queryByTestId("quiz-attempt-ended")).not.toBeInTheDocument();
    expect(screen.getByLabelText("A. Paris")).toBeEnabled();

    // At 0 the attempt has ended and the inputs are disabled.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000);
    });
    expect(screen.getByTestId("quiz-attempt-ended")).toHaveTextContent("This attempt has ended");
    expect(screen.queryByTestId("quiz-remaining-time")).not.toBeInTheDocument();
    expect(screen.getByLabelText("A. Paris")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Submit answer" })).toBeDisabled();
    expect(progress()).toBe("0 of 3 answered");
  });

  it("shows no remaining time for an attempt without expires_at", async () => {
    const backend = new FakeBackend().on("GET", ATTEMPT_PATH, ok(makeAttempt({ expires_at: null })));
    await renderAt(backend, `/attempts/${ATTEMPT_ID}`);

    await screen.findByTestId("quiz-player");
    expect(screen.queryByTestId("quiz-remaining-time")).not.toBeInTheDocument();
    expect(screen.queryByTestId("quiz-attempt-ended")).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Stored attempts (9.15, 9.18)
// ---------------------------------------------------------------------------

describe("Quiz_Player: stored attempts", () => {
  it("stores a started attempt and lets the user reopen it after a reload", async () => {
    const backend = new FakeBackend();
    await startWith(backend, 201, makeAttempt());

    const stored = JSON.parse(window.localStorage.getItem(attemptsKey(USER_ID)) ?? "[]") as Array<{
      attemptId: string;
      quizTitle: string;
    }>;
    expect(stored).toHaveLength(1);
    expect(stored[0]).toMatchObject({ attemptId: ATTEMPT_ID, quizTitle: "Geography basics" });

    // "Reload": drop the rendered tree and open the start page again with a new session manager.
    cleanup();
    window.sessionStorage.clear();
    backend.on("GET", ATTEMPT_PATH, ok(makeAttempt({ answered_question_ids: [Q1] })));
    const user = userEvent.setup();
    await renderAt(backend, `/quizzes/${QUIZ_ID}`);

    const entry = await screen.findByTestId("attempt-history-entry");
    expect(entry).toHaveTextContent("Geography basics");
    await user.click(within(entry).getByRole("link", { name: "Reopen Geography basics" }));

    expect(await screen.findByTestId("quiz-player")).toBeInTheDocument();
    expect(backend.callsTo("GET", ATTEMPT_PATH)).toHaveLength(1);
    expect(questionHeading()).toBe("Question 2 of 3");
    expect(progress()).toBe("1 of 3 answered");
  });

  it("reopens a completed stored attempt and shows its results", async () => {
    const backend = new FakeBackend().on(
      "GET",
      ATTEMPT_PATH,
      ok(
        makeAttempt({
          status: "completed",
          answered_question_ids: [Q1, Q2, Q3],
          total_score: 2.5,
          results: [
            {
              question_id: Q1,
              student_answer: "A",
              submitted_at: "2025-01-01T10:01:00Z",
              score: 1,
              is_correct: true,
              feedback: "Well done",
              citations: [{ file_name: "geo.pdf", snippet: "Paris is the capital." }],
            },
          ],
        }),
      ),
    );
    await renderAt(backend, `/attempts/${ATTEMPT_ID}`);

    expect(await screen.findByTestId("quiz-total-score")).toHaveTextContent("Total score: 2.5");
    const item = screen.getByTestId("quiz-result-item");
    expect(item).toHaveTextContent("Result: Correct");
    expect(item).toHaveTextContent("Feedback: Well done");
    expect(item).toHaveTextContent("geo.pdf");
  });

  it("removes the attempt from the stored list and says it is gone on ATTEMPT_NOT_FOUND (9.18)", async () => {
    const other = {
      attemptId: "cccccccc-0000-4000-8000-00000000000c",
      quizId: QUIZ_ID,
      quizTitle: "Other quiz",
      startedAt: "2025-01-02T10:00:00Z",
    };
    window.localStorage.setItem(
      attemptsKey(USER_ID),
      JSON.stringify([
        other,
        { attemptId: ATTEMPT_ID, quizId: QUIZ_ID, quizTitle: "Geography basics", startedAt: "2025-01-01T10:00:00Z" },
      ]),
    );
    const backend = new FakeBackend().on(
      "GET",
      ATTEMPT_PATH,
      domainError(404, "ATTEMPT_NOT_FOUND", "Attempt not found"),
    );
    await renderAt(backend, `/attempts/${ATTEMPT_ID}`);

    const gone = await screen.findByTestId("attempt-gone");
    expect(gone).toHaveTextContent("This attempt is no longer available.");
    expect(screen.queryByTestId("quiz-player")).not.toBeInTheDocument();

    const remaining = JSON.parse(window.localStorage.getItem(attemptsKey(USER_ID)) ?? "[]") as Array<{
      attemptId: string;
    }>;
    expect(remaining.map((e) => e.attemptId)).toEqual([other.attemptId]);
  });
});
