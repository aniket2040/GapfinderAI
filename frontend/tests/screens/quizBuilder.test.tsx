/**
 * Integration tests for the Quiz_Builder (the real QuizBuilderScreen, with the real
 * SessionProvider, SessionManager, SDK client, request runner, topic registry store and
 * router, and a fake `fetch` as the only mocked part).
 *
 * Covers form validation, the request body, the success result, the partial result and
 * the screen-specific codes INSUFFICIENT_CONTENT, TOPICS_NOT_FOUND and
 * QUIZ_GENERATION_UNAVAILABLE.
 *
 * Validates: Requirements 8.3, 8.5, 8.6, 8.7, 8.8, 8.9, 8.11
 */
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
  INSUFFICIENT_CONTENT_MESSAGE,
  QuizBuilderScreen,
  TOPICS_NOT_FOUND_MESSAGE,
} from "../../src/screens/quizzes/QuizBuilderScreen";
import { SessionProvider } from "../../src/session/SessionProvider";
import { SessionManager } from "../../src/session/SessionManager";
import {
  addManual,
  emptyRegistry,
  saveTopicRegistry,
  upsertFromResponse,
  type TopicRegistryState,
} from "../../src/stores/topicRegistry";

const BASE = "http://api.test";
const USER_ID = "11111111-1111-4111-8111-111111111111";
const QUIZ_ID = "99999999-9999-4999-8999-999999999999";

const ALGEBRA = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
const BIOLOGY = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";
const CHEMISTRY = "cccccccc-cccc-4ccc-8ccc-cccccccccccc";
const UNKNOWN_TOPIC = "dddddddd-dddd-4ddd-8ddd-dddddddddddd";

const GENERATE_PATH = "/api/quizzes/generate";

// ---------------------------------------------------------------------------
// Fake backend
// ---------------------------------------------------------------------------

function b64url(value: unknown): string {
  return btoa(JSON.stringify(value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function studentJwt(): string {
  return `${b64url({ alg: "none", typ: "JWT" })}.${b64url({ sub: USER_ID, role: "student" })}.sig`;
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

type Responder = () => Response | Promise<Response>;

const created = (body: Record<string, unknown> = {}): Responder => () =>
  jsonResponse(
    {
      quiz_id: QUIZ_ID,
      title: "Algebra diagnostic",
      requested_question_count: 10,
      generated_question_count: 10,
      is_partial: false,
      ...body,
    },
    201,
  );

const domainError = (status: number, code: string, message: string): Responder => () =>
  jsonResponse({ detail: { code, message } }, status);

class FakeBackend {
  /** Bodies of every request to the generate endpoint, in order. */
  readonly generateBodies: unknown[] = [];
  readonly topicRequests: string[] = [];
  private readonly generateQueue: Responder[] = [];
  private topicResponder: Responder = () => jsonResponse({ topics: [] });

  queueGenerate(...responders: Responder[]): this {
    this.generateQueue.push(...responders);
    return this;
  }

  respondTopics(responder: Responder): this {
    this.topicResponder = responder;
    return this;
  }

  readonly fetch: typeof fetch = async (input, init) => {
    const url = new URL(String(input));
    if (url.pathname === "/api/auth/login") {
      return jsonResponse({ access_token: studentJwt(), refresh_token: "refresh-1", token_type: "bearer" });
    }
    if (url.pathname === "/api/topics") {
      this.topicRequests.push(url.pathname);
      return this.topicResponder();
    }
    if (url.pathname === GENERATE_PATH) {
      const raw = init?.body;
      this.generateBodies.push(typeof raw === "string" ? (JSON.parse(raw) as unknown) : undefined);
      const next = this.generateQueue.shift();
      return next === undefined ? jsonResponse({ detail: "unexpected call" }, 500) : next();
    }
    return jsonResponse({ detail: "unexpected call" }, 500);
  };
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function Landing({ name }: { name: string }) {
  const location = useLocation();
  return (
    <p data-testid="landing">
      {name}:{location.pathname}
    </p>
  );
}

function registryOf(...topics: Array<[string, string]>): TopicRegistryState {
  return topics.reduce((state, [id, name]) => upsertFromResponse(state, id, name), emptyRegistry());
}

const DEFAULT_TOPICS: Array<[string, string]> = [
  [ALGEBRA, "Algebra"],
  [BIOLOGY, "Biology"],
  [CHEMISTRY, "Chemistry"],
];

async function renderBuilder(backend: FakeBackend, registry: TopicRegistryState = registryOf(...DEFAULT_TOPICS)) {
  saveTopicRegistry(USER_ID, registry);
  const manager = new SessionManager({ baseUrl: BASE, fetch: backend.fetch });
  await manager.login("student@example.com", "password1");
  const user = userEvent.setup();
  render(
    <SessionProvider manager={manager}>
      <MemoryRouter initialEntries={["/quizzes/build"]}>
        <Routes>
          <Route path="/quizzes/build" element={<QuizBuilderScreen />} />
          <Route path="/quizzes/:quizId" element={<Landing name="player" />} />
          <Route path="/materials" element={<Landing name="materials" />} />
        </Routes>
      </MemoryRouter>
    </SessionProvider>,
  );
  return { user, manager };
}

const countInput = () => screen.getByLabelText("Number of questions (1 to 100)") as HTMLInputElement;
const titleInput = () => screen.getByLabelText("Title (optional)") as HTMLInputElement;
const submitButton = () => screen.getByRole("button", { name: "Generate quiz" });
const topicBox = (name: string) => screen.getByRole("checkbox", { name }) as HTMLInputElement;
const difficultyGroup = () => screen.getByRole("group", { name: "Difficulty shares (%)" });
const typeGroup = () => screen.getByRole("group", { name: "Question type shares (%)" });
const shareInput = (group: HTMLElement, label: string) => within(group).getByLabelText(label) as HTMLInputElement;

async function setText(user: ReturnType<typeof userEvent.setup>, input: HTMLInputElement, text: string) {
  await user.clear(input);
  if (text !== "") await user.type(input, text);
}

async function submit(user: ReturnType<typeof userEvent.setup>) {
  await user.click(submitButton());
}

function noFieldErrors(): void {
  expect(document.querySelectorAll("[aria-invalid='true']")).toHaveLength(0);
  expect(document.querySelectorAll("[data-testid^='field-error-']")).toHaveLength(0);
}

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
});

afterEach(() => {
  localStorage.clear();
  sessionStorage.clear();
});

// ---------------------------------------------------------------------------
// Guided topic selection and generation flow (Req 20.4-20.10)
// ---------------------------------------------------------------------------

describe("Quiz_Builder guided workflow", () => {
  it("loads topics into the registry, reserves the topic area while loading and selects one loaded topic by default", async () => {
    let resolveTopics: (response: Response) => void = () => undefined;
    const backend = new FakeBackend().respondTopics(
      () => new Promise<Response>((resolve) => { resolveTopics = resolve; }),
    );

    await renderBuilder(backend, emptyRegistry());

    expect(await screen.findByTestId("quiz-topics-loading")).toHaveTextContent(/loading available topics/i);
    resolveTopics(jsonResponse({ topics: [{ topic_id: ALGEBRA, topic_name: "Algebra" }] }));

    const algebra = await screen.findByRole("checkbox", { name: "Algebra" });
    await waitFor(() => expect(algebra).toBeChecked());
    expect(backend.topicRequests).toEqual(["/api/topics"]);
  });

  it("keeps a merged multi-topic choice explicit", async () => {
    const backend = new FakeBackend().respondTopics(() =>
      jsonResponse({
        topics: [
          { topic_id: ALGEBRA, topic_name: "Algebra" },
          { topic_id: BIOLOGY, topic_name: "Biology" },
        ],
      }),
    );

    await renderBuilder(backend, emptyRegistry());

    const algebra = await screen.findByRole("checkbox", { name: "Algebra" });
    expect(algebra).not.toBeChecked();
    expect(topicBox("Biology")).not.toBeChecked();
    expect(screen.getByRole("button", { name: "Select all" })).toBeEnabled();
  });

  it("groups the builder, offers Select all for multiple topics and keeps toggles in Advanced settings", async () => {
    const backend = new FakeBackend();
    const { user } = await renderBuilder(backend);

    await screen.findByRole("checkbox", { name: "Algebra" });
    expect(screen.getByRole("heading", { name: "Topics" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Quiz length" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Difficulty" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Question types" })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Select all" }));
    expect(topicBox("Algebra")).toBeChecked();
    expect(topicBox("Biology")).toBeChecked();
    expect(topicBox("Chemistry")).toBeChecked();

    const advanced = screen.getByText("Advanced settings", { selector: "summary" }).parentElement;
    if (!(advanced instanceof HTMLDetailsElement)) throw new Error("Advanced settings disclosure was not rendered");
    expect(advanced.open).toBe(false);
    await user.click(screen.getByText("Advanced settings", { selector: "summary" }));
    expect(advanced.open).toBe(true);
    expect(screen.getByLabelText("Proportional coverage of topics")).toBeChecked();
    expect(screen.getByLabelText("Exclude questions I have already seen")).toBeChecked();
  });

  it("uses generation-specific pending and success actions", async () => {
    let resolveGeneration: (response: Response) => void = () => undefined;
    const backend = new FakeBackend().queueGenerate(
      () => new Promise<Response>((resolve) => { resolveGeneration = resolve; }),
    );
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    await submit(user);

    expect(screen.getByRole("button", { name: "Generating quiz…" })).toBeDisabled();
    expect(screen.getByTestId("pending-indicator")).toHaveTextContent(/generating quiz/i);
    expect(screen.getByTestId("pending-indicator")).toHaveTextContent(/can take up to a minute/i);

    resolveGeneration(jsonResponse({
      quiz_id: QUIZ_ID,
      title: "Algebra diagnostic",
      requested_question_count: 10,
      generated_question_count: 10,
      is_partial: false,
    }, 201));
    const result = await screen.findByTestId("quiz-result");
    expect(within(result).getByRole("link", { name: "Start quiz" })).toHaveAttribute("href", `/quizzes/${QUIZ_ID}`);
    expect(within(result).getByText(/quiz ready/i)).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Validation (Req 8.3, 8.9)
// ---------------------------------------------------------------------------

describe("Quiz_Builder validation", () => {
  it("shows a topic error and sends nothing when no topic is selected (8.9)", async () => {
    const backend = new FakeBackend();
    const { user } = await renderBuilder(backend);

    await submit(user);

    const error = await screen.findByTestId(/^field-error-.*-topics$/);
    expect(error).toHaveTextContent(/select between 1 and 50 topics/i);
    expect(screen.getByTestId("quiz-topics")).toHaveAttribute("aria-invalid", "true");
    expect(backend.generateBodies).toHaveLength(0);
  });

  it("shows a topic error and sends nothing when more than 50 topics are selected (8.9)", async () => {
    const many = Array.from({ length: 51 }, (_, i): [string, string] => [
      `00000000-0000-4000-8000-${String(i + 1).padStart(12, "0")}`,
      `Topic ${String(i + 1).padStart(2, "0")}`,
    ]);
    const backend = new FakeBackend();
    const { user } = await renderBuilder(backend, registryOf(...many));

    for (const [, name] of many) fireEvent.click(topicBox(name));
    await submit(user);

    expect(await screen.findByTestId(/^field-error-.*-topics$/)).toHaveTextContent(/between 1 and 50 topics/i);
    expect(backend.generateBodies).toHaveLength(0);
  });

  it.each([
    ["empty", ""],
    ["not a number", "abc"],
    ["a decimal", "2.5"],
    ["below 1", "0"],
    ["above 100", "101"],
  ])("rejects a question count that is %s (8.9)", async (_label, value) => {
    const backend = new FakeBackend();
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    await setText(user, countInput(), value);
    await submit(user);

    const error = await screen.findByTestId(/^field-error-.*-count$/);
    expect(error).toHaveTextContent(/whole number from 1 to 100/i);
    expect(countInput()).toHaveAttribute("aria-invalid", "true");
    expect(countInput().value).toBe(value);
    expect(backend.generateBodies).toHaveLength(0);
  });

  it("rejects a title longer than 255 characters and keeps it (8.9)", async () => {
    const backend = new FakeBackend();
    const { user } = await renderBuilder(backend);
    const longTitle = "t".repeat(256);

    await user.click(topicBox("Algebra"));
    fireEvent.change(titleInput(), { target: { value: longTitle } });
    await submit(user);

    expect(await screen.findByTestId(/^field-error-.*-title$/)).toHaveTextContent(/at most 255 characters/i);
    expect(titleInput()).toHaveAttribute("aria-invalid", "true");
    expect(titleInput().value).toBe(longTitle);
    expect(backend.generateBodies).toHaveLength(0);
  });

  it("accepts a title of exactly 255 characters (8.9)", async () => {
    const backend = new FakeBackend().queueGenerate(created());
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    fireEvent.change(titleInput(), { target: { value: "t".repeat(255) } });
    await submit(user);

    await screen.findByTestId("quiz-result");
    expect((backend.generateBodies[0] as { title: string }).title).toBe("t".repeat(255));
  });

  it("shows the sum next to a difficulty group that does not add up to 100 and keeps all values (8.3)", async () => {
    const backend = new FakeBackend();
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    await setText(user, countInput(), "25");
    await setText(user, titleInput(), "Kept title");
    await setText(user, shareInput(difficultyGroup(), "Easy"), "30");
    await setText(user, shareInput(difficultyGroup(), "Medium"), "60");
    await submit(user);

    // 30 + 60 + 0 = 90
    expect(within(difficultyGroup()).getByTestId(/-sum$/)).toHaveTextContent("Total: 90%");
    expect(within(difficultyGroup()).getByTestId(/^field-error-/)).toHaveTextContent(/add up to 90%/);
    // The type group is correct and shows no error.
    expect(within(typeGroup()).queryByTestId(/^field-error-/)).toBeNull();

    expect(backend.generateBodies).toHaveLength(0);
    expect(topicBox("Algebra")).toBeChecked();
    expect(countInput().value).toBe("25");
    expect(titleInput().value).toBe("Kept title");
    expect(shareInput(difficultyGroup(), "Easy").value).toBe("30");
    expect(shareInput(difficultyGroup(), "Medium").value).toBe("60");
    expect(shareInput(difficultyGroup(), "Hard").value).toBe("0");
  });

  it("shows the sum next to a question type group that does not add up to 100 (8.3)", async () => {
    const backend = new FakeBackend();
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    await setText(user, shareInput(typeGroup(), "True/false"), "50");
    await submit(user);

    // 60 + 30 + 50 = 140
    expect(within(typeGroup()).getByTestId(/-sum$/)).toHaveTextContent("Total: 140%");
    expect(within(typeGroup()).getByTestId(/^field-error-/)).toHaveTextContent(/add up to 140%/);
    expect(within(difficultyGroup()).queryByTestId(/^field-error-/)).toBeNull();
    expect(shareInput(typeGroup(), "True/false").value).toBe("50");
    expect(backend.generateBodies).toHaveLength(0);
  });

  it("shows an error on each failing control at once (8.9)", async () => {
    const backend = new FakeBackend();
    const { user } = await renderBuilder(backend);

    await setText(user, countInput(), "0");
    await submit(user);

    expect(await screen.findByTestId(/^field-error-.*-topics$/)).toBeInTheDocument();
    expect(screen.getByTestId(/^field-error-.*-count$/)).toBeInTheDocument();
    expect(backend.generateBodies).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// Success (Req 8.5, 8.10)
// ---------------------------------------------------------------------------

describe("Quiz_Builder success", () => {
  it("sends the default form values as proportions, with both toggles on and no title (8.10)", async () => {
    const backend = new FakeBackend().queueGenerate(created());
    const { user } = await renderBuilder(backend);

    expect(screen.getByLabelText("Proportional coverage of topics")).toBeChecked();
    expect(screen.getByLabelText("Exclude questions I have already seen")).toBeChecked();

    await user.click(topicBox("Algebra"));
    await user.click(topicBox("Chemistry"));
    await submit(user);
    await screen.findByTestId("quiz-result");

    expect(backend.generateBodies).toEqual([
      {
        topic_ids: [ALGEBRA, CHEMISTRY],
        question_count: 10,
        difficulty_distribution: { easy: 0, medium: 1, hard: 0 },
        question_type_distribution: { multiple_choice: 0.6, short_answer: 0.3, true_false: 0.1 },
        proportional_coverage: true,
        exclude_seen_questions: true,
      },
    ]);
  });

  it("sends the edited values, the trimmed title and the toggle states (8.10)", async () => {
    const backend = new FakeBackend().queueGenerate(created());
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Biology"));
    await setText(user, countInput(), "25");
    await setText(user, titleInput(), "  Midterm check  ");
    await setText(user, shareInput(difficultyGroup(), "Easy"), "25");
    await setText(user, shareInput(difficultyGroup(), "Medium"), "50");
    await setText(user, shareInput(difficultyGroup(), "Hard"), "25");
    await setText(user, shareInput(typeGroup(), "Multiple choice"), "50");
    await setText(user, shareInput(typeGroup(), "Short answer"), "25");
    await setText(user, shareInput(typeGroup(), "True/false"), "25");
    await user.click(screen.getByLabelText("Proportional coverage of topics"));
    await user.click(screen.getByLabelText("Exclude questions I have already seen"));
    await submit(user);
    await screen.findByTestId("quiz-result");

    expect(backend.generateBodies).toEqual([
      {
        topic_ids: [BIOLOGY],
        question_count: 25,
        title: "Midterm check",
        difficulty_distribution: { easy: 0.25, medium: 0.5, hard: 0.25 },
        question_type_distribution: { multiple_choice: 0.5, short_answer: 0.25, true_false: 0.25 },
        proportional_coverage: false,
        exclude_seen_questions: false,
      },
    ]);
  });

  it("sends no title when the title contains only whitespace (8.10)", async () => {
    const backend = new FakeBackend().queueGenerate(created());
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    await setText(user, titleInput(), "   ");
    await submit(user);
    await screen.findByTestId("quiz-result");

    expect(backend.generateBodies).toHaveLength(1);
    expect(backend.generateBodies[0]).not.toHaveProperty("title");
  });

  it("sends a manually added topic by its id (8.10)", async () => {
    const backend = new FakeBackend().queueGenerate(created());
    const manual = addManual(registryOf([ALGEBRA, "Algebra"]), UNKNOWN_TOPIC, "");
    if (!manual.ok) throw new Error("setup failed");
    const { user } = await renderBuilder(backend, manual.value);

    await user.click(topicBox(UNKNOWN_TOPIC));
    await submit(user);
    await screen.findByTestId("quiz-result");

    expect((backend.generateBodies[0] as { topic_ids: string[] }).topic_ids).toEqual([UNKNOWN_TOPIC]);
  });

  it("shows the quiz title, the generated count and a control that opens the Quiz_Player (8.5)", async () => {
    const backend = new FakeBackend().queueGenerate(
      created({ title: "Algebra diagnostic", requested_question_count: 12, generated_question_count: 12 }),
    );
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    await submit(user);

    const result = await screen.findByTestId("quiz-result");
    expect(within(result).getByRole("heading", { name: "Algebra diagnostic" })).toBeInTheDocument();
    expect(within(result).getByText("12 questions generated.")).toBeInTheDocument();
    expect(screen.queryByTestId("quiz-partial")).toBeNull();
    expect(screen.queryByTestId("error-banner")).toBeNull();

    await user.click(within(result).getByRole("link", { name: "Start quiz" }));
    expect(await screen.findByTestId("landing")).toHaveTextContent(`player:/quizzes/${QUIZ_ID}`);
  });
});

// ---------------------------------------------------------------------------
// Partial response (Req 8.6)
// ---------------------------------------------------------------------------

describe("Quiz_Builder partial response", () => {
  it("shows requested and generated counts, warnings, failed slots and skipped topics (8.6)", async () => {
    const backend = new FakeBackend().queueGenerate(
      created({
        title: "Partial quiz",
        requested_question_count: 10,
        generated_question_count: 7,
        is_partial: true,
        warnings: ["Only 7 questions could be generated.", "Chemistry has little material."],
        failed_slots: [
          { index: 3, topic_id: ALGEBRA, reason: "llm_error", message: "The model returned no question." },
          { index: 8, topic_id: UNKNOWN_TOPIC, reason: "timeout", message: "Generation took too long." },
        ],
        skipped_topics: [
          { topic_id: CHEMISTRY, reason: "no_content" },
          { topic_id: UNKNOWN_TOPIC, reason: "not_processed" },
        ],
      }),
    );
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    await user.click(topicBox("Chemistry"));
    await submit(user);

    const partial = await screen.findByTestId("quiz-partial");
    expect(partial).toHaveTextContent("10 questions requested, 7 generated");

    const warnings = within(screen.getByTestId("quiz-warnings")).getAllByRole("listitem");
    expect(warnings.map((li) => li.textContent)).toEqual([
      "Only 7 questions could be generated.",
      "Chemistry has little material.",
    ]);

    const failed = within(screen.getByTestId("quiz-failed-slots")).getAllByRole("listitem");
    expect(failed.map((li) => li.textContent)).toEqual([
      "Algebra: llm_error. The model returned no question.",
      `${UNKNOWN_TOPIC}: timeout. Generation took too long.`,
    ]);

    const skipped = within(screen.getByTestId("quiz-skipped-topics")).getAllByRole("listitem");
    expect(skipped.map((li) => li.textContent)).toEqual([
      "Chemistry: no_content",
      `${UNKNOWN_TOPIC}: not_processed`,
    ]);

    // The quiz that was generated is still openable.
    expect(screen.getByRole("link", { name: "Start quiz" })).toHaveAttribute("href", `/quizzes/${QUIZ_ID}`);
  });

  it("omits the lists that the partial response leaves empty (8.6)", async () => {
    const backend = new FakeBackend().queueGenerate(
      created({ requested_question_count: 5, generated_question_count: 4, is_partial: true, warnings: ["One short."] }),
    );
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    await submit(user);

    expect(await screen.findByTestId("quiz-partial")).toHaveTextContent("5 questions requested, 4 generated");
    expect(screen.getByTestId("quiz-warnings")).toBeInTheDocument();
    expect(screen.queryByTestId("quiz-failed-slots")).toBeNull();
    expect(screen.queryByTestId("quiz-skipped-topics")).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Named error codes (Req 8.7, 8.8, 8.11)
// ---------------------------------------------------------------------------

/** Fills the form with non-default values so that "unchanged" is meaningful. */
async function fillDistinctValues(user: ReturnType<typeof userEvent.setup>) {
  await user.click(topicBox("Algebra"));
  await user.click(topicBox("Biology"));
  await setText(user, countInput(), "25");
  await setText(user, titleInput(), "My quiz");
  await setText(user, shareInput(difficultyGroup(), "Easy"), "20");
  await setText(user, shareInput(difficultyGroup(), "Medium"), "50");
  await setText(user, shareInput(difficultyGroup(), "Hard"), "30");
  await user.click(screen.getByLabelText("Exclude questions I have already seen"));
}

function expectFormValuesUnchanged(): void {
  expect(topicBox("Algebra")).toBeChecked();
  expect(topicBox("Biology")).toBeChecked();
  expect(topicBox("Chemistry")).not.toBeChecked();
  expect(countInput().value).toBe("25");
  expect(titleInput().value).toBe("My quiz");
  expect(shareInput(difficultyGroup(), "Easy").value).toBe("20");
  expect(shareInput(difficultyGroup(), "Medium").value).toBe("50");
  expect(shareInput(difficultyGroup(), "Hard").value).toBe("30");
  expect(shareInput(typeGroup(), "Multiple choice").value).toBe("60");
  expect(shareInput(typeGroup(), "Short answer").value).toBe("30");
  expect(shareInput(typeGroup(), "True/false").value).toBe("10");
  expect(screen.getByLabelText("Proportional coverage of topics")).toBeChecked();
  expect(screen.getByLabelText("Exclude questions I have already seen")).not.toBeChecked();
}

describe("Quiz_Builder INSUFFICIENT_CONTENT", () => {
  it("explains the missing material, links to materials and keeps the form unchanged (8.7)", async () => {
    const backend = new FakeBackend().queueGenerate(
      domainError(422, "INSUFFICIENT_CONTENT", "Not enough content for the selected topics"),
    );
    const { user } = await renderBuilder(backend);

    await fillDistinctValues(user);
    await submit(user);

    const notice = await screen.findByTestId("quiz-insufficient-content");
    expect(notice).toHaveTextContent(INSUFFICIENT_CONTENT_MESSAGE);
    expect(notice).toHaveTextContent(/processed study material/i);

    const link = within(notice).getByRole("link", { name: "Go to Materials" });
    expect(link).toHaveAttribute("href", "/materials");

    expectFormValuesUnchanged();
    noFieldErrors();
    expect(screen.queryByTestId("error-banner")).toBeNull();
    expect(screen.queryByTestId("quiz-result")).toBeNull();
    expect(backend.generateBodies).toHaveLength(1);

    await user.click(link);
    expect(await screen.findByTestId("landing")).toHaveTextContent("materials:/materials");
  });

  it("is also shown for a 400 status with the same code (8.7)", async () => {
    const backend = new FakeBackend().queueGenerate(domainError(400, "INSUFFICIENT_CONTENT", "No content"));
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    await submit(user);

    expect(await screen.findByTestId("quiz-insufficient-content")).toBeInTheDocument();
    noFieldErrors();
  });
});

describe("Quiz_Builder TOPICS_NOT_FOUND", () => {
  it("stays on the form, states the topics do not exist and keeps the values (8.8)", async () => {
    const backend = new FakeBackend().queueGenerate(domainError(404, "TOPICS_NOT_FOUND", "Topics not found"));
    const { user } = await renderBuilder(backend);

    await fillDistinctValues(user);
    await submit(user);

    const notice = await screen.findByTestId("quiz-topics-not-found");
    expect(notice).toHaveTextContent(TOPICS_NOT_FOUND_MESSAGE);
    expect(notice).toHaveTextContent(/one or more of the selected topics do not exist/i);

    // Still the form, not a "not found" screen.
    expect(screen.getByTestId("quiz-builder-form")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Build a quiz" })).toBeInTheDocument();
    expect(screen.queryByTestId("landing")).toBeNull();
    expect(screen.queryByText(/page not found|not found screen/i)).toBeNull();
    expect(screen.queryByTestId("error-banner")).toBeNull();

    expectFormValuesUnchanged();
    noFieldErrors();
    expect(backend.generateBodies).toHaveLength(1);
  });

  it("clears the notice when the user submits again and the call succeeds (8.8)", async () => {
    const backend = new FakeBackend().queueGenerate(domainError(404, "TOPICS_NOT_FOUND", "Topics not found"), created());
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    await submit(user);
    await screen.findByTestId("quiz-topics-not-found");

    await submit(user);
    await screen.findByTestId("quiz-result");
    expect(screen.queryByTestId("quiz-topics-not-found")).toBeNull();
    expect(backend.generateBodies).toHaveLength(2);
  });
});

describe("Quiz_Builder QUIZ_GENERATION_UNAVAILABLE", () => {
  it("shows the unavailable message with a retry control that resubmits the same values (8.11)", async () => {
    const backend = new FakeBackend().queueGenerate(
      domainError(503, "QUIZ_GENERATION_UNAVAILABLE", "Generation backend down"),
      created({ title: "After retry" }),
    );
    const { user } = await renderBuilder(backend);

    await fillDistinctValues(user);
    await submit(user);

    const notice = await screen.findByTestId("quiz-generation-unavailable");
    expect(notice).toHaveTextContent(/temporarily unavailable/i);
    expectFormValuesUnchanged();
    noFieldErrors();
    expect(screen.queryByTestId("error-banner")).toBeNull();
    expect(backend.generateBodies).toHaveLength(1);

    // The retry resends the body of the last submit.
    await user.click(within(notice).getByRole("button", { name: "Retry" }));

    const result = await screen.findByTestId("quiz-result");
    expect(within(result).getByRole("heading", { name: "After retry" })).toBeInTheDocument();
    expect(screen.queryByTestId("quiz-generation-unavailable")).toBeNull();

    expect(backend.generateBodies).toHaveLength(2);
    expect(backend.generateBodies[1]).toEqual(backend.generateBodies[0]);
    expect(backend.generateBodies[0]).toEqual({
      topic_ids: [ALGEBRA, BIOLOGY],
      question_count: 25,
      title: "My quiz",
      difficulty_distribution: { easy: 0.2, medium: 0.5, hard: 0.3 },
      question_type_distribution: { multiple_choice: 0.6, short_answer: 0.3, true_false: 0.1 },
      proportional_coverage: true,
      exclude_seen_questions: false,
    });
  });

  it("keeps the retry control available when the retry fails again (8.11)", async () => {
    const backend = new FakeBackend().queueGenerate(
      domainError(503, "QUIZ_GENERATION_UNAVAILABLE", "down"),
      domainError(503, "QUIZ_GENERATION_UNAVAILABLE", "still down"),
      created(),
    );
    const { user } = await renderBuilder(backend);

    await user.click(topicBox("Algebra"));
    await submit(user);

    await user.click(await within(await screen.findByTestId("quiz-generation-unavailable")).findByRole("button", { name: "Retry" }));
    await waitFor(() => expect(backend.generateBodies).toHaveLength(2));

    const retry = await within(await screen.findByTestId("quiz-generation-unavailable")).findByRole("button", {
      name: "Retry",
    });
    await waitFor(() => expect(retry).toBeEnabled());
    await user.click(retry);

    await screen.findByTestId("quiz-result");
    expect(backend.generateBodies).toHaveLength(3);
    expect(backend.generateBodies[2]).toEqual(backend.generateBodies[0]);
  });
});
