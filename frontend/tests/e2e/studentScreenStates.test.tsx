/**
 * Loading, error, empty and loaded states of the redesigned student screens (task 30.4), through
 * the real router and the in-memory backend of the e2e harness.
 *
 * For every screen and state the tests check two things: the state keeps the actions that the
 * screen offered before the redesign (retry control, Recompute, link to the quiz builder, new
 * session control, close/back links) and the rendered tree has no axe violations. Responsive
 * stylesheet rules are checked separately in `tests/components/studentScreenResponsive.test.ts`.
 *
 * Validates: Requirements 10.1-14.15, 17.1-17.11, 19.9-19.14
 */
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { describe, expect, it } from "vitest";

import {
  FakeApi,
  PLAN_ID,
  SESSION_ID,
  STUDENT_ID,
  T_ALGEBRA,
  installE2eSetup,
  jsonResponse,
  renderApp,
  settle,
} from "./harness";

installE2eSetup();

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

type Json = Record<string, unknown>;

/** Server error in the shape the SDK turns into an `ApiError` with a code. */
function failure(status: number, code: string): Response {
  return jsonResponse({ detail: { code, message: "try later" } }, status);
}

/** Answers `method path` only after the returned function is called, so the loading state stays on screen. */
function hold(api: FakeApi, method: string, path: string, make: () => Response): () => void {
  let release: () => void = () => undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  api.on(method, path, async () => {
    await gate;
    return make();
  });
  return release;
}

const GENERATED_AT = "2024-05-01T10:00:00Z";

function gapAnalysis(hasData: boolean): Json {
  return {
    report: {
      version: 1,
      user_id: STUDENT_ID,
      generated_at: GENERATED_AT,
      filters: { topic_ids: null, since: null, until: null, completed_only: false },
      has_data: hasData,
      summary: {
        topics: hasData ? 1 : 0,
        answers: hasData ? 12 : 0,
        attempts: hasData ? 3 : 0,
        weak: hasData ? 1 : 0,
        medium: 0,
        strong: 0,
        insufficient_data: 0,
        overall_score_pct: hasData ? 40 : null,
      },
      weak_topic_ids: [],
      medium_topic_ids: [],
      strong_topic_ids: [],
      insufficient_topic_ids: [],
      topics: hasData ? [{ topic_id: T_ALGEBRA, topic_name: "Algebra", level: "weak", score_pct: 22.04, explanation: "Needs practice" }] : [],
      cross_topic_patterns: [],
      conceptual_gaps: [],
      recommendations: hasData
        ? [
            {
              id: "r1",
              title: "Revisit equations",
              priority: "high",
              priority_score: 9,
              description: "Work through linear equations",
              reason: "Low score",
              citations: [{ document_id: "d1", file_name: "algebra.pdf", chunk_index: 0, snippet: "Solve for x by isolating it." }],
            },
          ]
        : [],
      warnings: hasData ? ["Only three attempts were available."] : [],
    },
    cache: { source: "computed", generated_at: GENERATED_AT },
  };
}

const EMPTY_TOPIC_DETAIL: Json = {
  topic_id: T_ALGEBRA,
  topic: { topic_id: T_ALGEBRA, topic_name: "Algebra", level: "weak", score_pct: 20, misconceptions: [] },
  recommendations: [],
  cross_topic_patterns: [],
  conceptual_gaps: [],
  warnings: [],
  cache: { source: "computed" },
};

const FULL_TOPIC_DETAIL: Json = {
  topic_id: T_ALGEBRA,
  topic: {
    topic_id: T_ALGEBRA,
    topic_name: "Algebra",
    level: "weak",
    score_pct: 20,
    misconceptions: [{ description: "Sign errors", severity: "high", correction: "Track the sign", citations: [] }],
  },
  recommendations: [{ id: "r2", title: "Practise expansion", priority: "high", priority_score: 5, description: "Expand brackets", reason: "Errors", citations: [] }],
  cross_topic_patterns: [{ description: "Careless arithmetic", topic_names: ["Algebra", "Biology"] }],
  conceptual_gaps: [{ description: "Distributive law", explanation: "Not applied to negatives" }],
  warnings: ["Detail is based on few answers."],
  cache: { source: "stored" },
};

function activity(id: string, title: string, completed: boolean): Json {
  return {
    id,
    plan_id: PLAN_ID,
    topic_id: T_ALGEBRA,
    topic_name: "Algebra",
    activity_type: "study",
    kind: "study",
    title,
    description: `${title} description`,
    scheduled_date: "2030-01-10",
    estimated_minutes: 30,
    duration_minutes: null,
    status: completed ? "completed" : "pending",
    completed,
    completed_at: completed ? "2030-01-10T10:00:00Z" : null,
    notes: null,
    revision: 1,
    citations: [{ document_id: "d1", file_name: "algebra.pdf", chunk_index: 1, snippet: "Worked example" }],
  };
}

function planBody(status: "active" | "completed"): Json {
  return {
    id: PLAN_ID,
    user_id: STUDENT_ID,
    gap_report_id: null,
    status,
    revision: 2,
    total_minutes: 120,
    estimated_completion_date: "2030-01-12",
    created_at: "2030-01-01T09:00:00Z",
    updated_at: "2030-01-01T09:00:00Z",
    plan: {},
    progress: { total: 2, completed: status === "completed" ? 2 : 1, pending: status === "completed" ? 0 : 1 },
    warnings: ["Exam date is close."],
    changes: null,
    activities: [activity("act-1", "Algebra basics", status === "completed"), activity("act-2", "Equation practice", true)],
  };
}

function session(id: string, active: boolean): Json {
  return {
    id,
    user_id: STUDENT_ID,
    topic_id: null,
    started_at: GENERATED_AT,
    ended_at: active ? null : "2024-05-01T11:00:00Z",
    is_active: active,
  };
}

function messages(withCitation: boolean): Json {
  return {
    session_id: SESSION_ID,
    messages: [
      { id: "bbbbbbbb-0000-4000-8000-000000000000", session_id: SESSION_ID, role: "user", content: "What is a limit?", citations: [], timestamp: "2024-05-01T10:01:00Z" },
      {
        id: "bbbbbbbb-0000-4000-8000-000000000001",
        session_id: SESSION_ID,
        role: "assistant",
        content: "A limit is the value a function approaches.",
        citations: withCitation ? [{ document_id: "d2", file_name: "calculus.pdf", chunk_index: 3, snippet: "Limits describe approach." }] : [],
        timestamp: "2024-05-01T10:01:30Z",
      },
    ],
  };
}

async function openStudent(api: FakeApi, address: string) {
  const view = await renderApp(api, address, { signedInAs: "student" });
  await screen.findByRole("heading", { level: 1 });
  return view;
}

async function expectNoAxeViolations(container: HTMLElement): Promise<void> {
  await settle(50);
  expect(await axe(container)).toHaveNoViolations();
}

// ---------------------------------------------------------------------------
// Gap report
// ---------------------------------------------------------------------------

describe("gap report states", () => {
  it("loading: shows a pending indicator, keeps Recompute (disabled) and the filters, passes axe", async () => {
    const api = new FakeApi();
    const release = hold(api, "GET", "/api/gaps/analysis", () => jsonResponse(gapAnalysis(true)));
    const { container } = await openStudent(api, "/gaps");

    expect(await screen.findByText("Loading gap report…")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Recompute" })).toBeDisabled();
    expect(screen.getByText("Filters")).toBeInTheDocument();
    await expectNoAxeViolations(container);

    release();
    await screen.findByTestId("gap-analysis");
    expect(screen.getByRole("button", { name: "Recompute" })).toBeEnabled();
    expect(screen.queryByText("Loading gap report…")).not.toBeInTheDocument();
  });

  it("error (analysis unavailable): keeps Retry, Recompute and filters; Retry loads the report", async () => {
    const api = new FakeApi();
    let calls = 0;
    api.on("GET", "/api/gaps/analysis", () => (++calls === 1 ? failure(503, "GAP_ANALYSIS_UNAVAILABLE") : jsonResponse(gapAnalysis(true))));
    api.on("GET", "/api/gaps/trends", () => failure(503, "GAP_ANALYSIS_UNAVAILABLE"));
    const user = userEvent.setup();
    const { container } = await openStudent(api, "/gaps");

    const analysisFailure = await screen.findByTestId("gap-analysis-unavailable");
    const trendsFailure = await screen.findByTestId("gap-trends-unavailable");
    expect(within(trendsFailure).getByRole("button", { name: "Retry" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Recompute" })).toBeEnabled();
    expect(screen.getByText("Filters")).toBeInTheDocument();
    await expectNoAxeViolations(container);

    await user.click(within(analysisFailure).getByRole("button", { name: "Retry" }));
    await screen.findByTestId("gap-analysis");
    expect(screen.queryByTestId("gap-analysis-unavailable")).not.toBeInTheDocument();
  });

  it("error (service unavailable): the banner offers Retry and the screen keeps its header action", async () => {
    const api = new FakeApi();
    api.on("GET", "/api/gaps/analysis", () => failure(503, "SERVICE_UNAVAILABLE"));
    const { container } = await openStudent(api, "/gaps");

    const banners = await screen.findAllByTestId("error-banner");
    expect(banners[0]).toHaveAttribute("data-kind", "serviceUnavailable");
    expect(within(banners[0] as HTMLElement).getByRole("button", { name: "Retry" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Recompute" })).toBeEnabled();
    expect(screen.queryByTestId("gap-analysis")).not.toBeInTheDocument();
    await expectNoAxeViolations(container);
  });

  it("empty (no answered questions): explains why and links to the quiz builder; Recompute stays", async () => {
    const api = new FakeApi();
    api.on("GET", "/api/gaps/analysis", gapAnalysis(false));
    const { container } = await openStudent(api, "/gaps");

    const empty = await screen.findByTestId("gap-no-data");
    expect(within(empty).getByRole("link", { name: "Build a quiz" })).toHaveAttribute("href", "/quizzes");
    expect(screen.queryByTestId("gap-topic-groups")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Recompute" })).toBeEnabled();
    await expectNoAxeViolations(container);
  });

  it("loaded: topics, recommendation with sources and warnings pass axe, with a details action per topic", async () => {
    const api = new FakeApi();
    api.on("GET", "/api/gaps/analysis", gapAnalysis(true));
    const { container } = await openStudent(api, "/gaps");

    await screen.findByTestId("gap-topic-groups");
    expect(screen.getAllByTestId("gap-warning")).toHaveLength(1);
    expect(within(screen.getByTestId("gap-recommendations")).getByTestId("citations")).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Show details for Algebra" }).length).toBeGreaterThan(0);
    await expectNoAxeViolations(container);
  });

  it("responsive table: every trend cell carries its column label for the stacked layout", async () => {
    const api = new FakeApi();
    await openStudent(api, "/gaps");

    const table = await screen.findByRole("table", { name: "Topic trends" });
    expect(table).toHaveClass("data-table--stacked");
    expect(screen.getByRole("region", { name: "Topic trends table" })).toHaveAttribute("tabindex", "0");
    for (const cell of within(table).getAllByTestId("gap-trend-row").flatMap((row) => Array.from(row.children))) {
      expect(cell.getAttribute("data-label"), cell.outerHTML).toBeTruthy();
    }
    // The action is a real button in the row, not removed at any width.
    expect(within(table).getByRole("button", { name: "Show details for Algebra" })).toBeInTheDocument();
  });
});

describe("topic detail states", () => {
  async function openDetail(api: FakeApi) {
    api.on("GET", "/api/gaps/analysis", gapAnalysis(true));
    const user = userEvent.setup();
    const view = await openStudent(api, "/gaps");
    await screen.findByTestId("gap-topic-groups");
    await user.click(screen.getAllByRole("button", { name: "Show details for Algebra" })[0] as HTMLElement);
    return { ...view, user };
  }

  it("loading: shows a pending indicator and keeps Close topic detail", async () => {
    const api = new FakeApi();
    const release = hold(api, "GET", `/api/gaps/topics/${T_ALGEBRA}`, () => jsonResponse(EMPTY_TOPIC_DETAIL));
    const { container } = await openDetail(api);

    const panel = await screen.findByTestId("topic-detail");
    expect(await within(panel).findByText("Loading topic detail…")).toBeInTheDocument();
    expect(within(panel).getByRole("button", { name: "Close topic detail" })).toBeEnabled();
    await expectNoAxeViolations(container);
    release();
    await within(panel).findByTestId("topic-detail-misconceptions");
  });

  it("error: shows Retry and Close, and Retry loads the detail", async () => {
    const api = new FakeApi();
    let calls = 0;
    api.on("GET", `/api/gaps/topics/${T_ALGEBRA}`, () => (++calls === 1 ? failure(503, "GAP_ANALYSIS_UNAVAILABLE") : jsonResponse(EMPTY_TOPIC_DETAIL)));
    const { container, user } = await openDetail(api);

    const failed = await screen.findByTestId("topic-detail-unavailable");
    expect(within(screen.getByTestId("topic-detail")).getByRole("button", { name: "Close topic detail" })).toBeEnabled();
    await expectNoAxeViolations(container);

    await user.click(within(failed).getByRole("button", { name: "Retry" }));
    await screen.findByTestId("topic-detail-misconceptions");
    expect(screen.queryByTestId("topic-detail-unavailable")).not.toBeInTheDocument();
  });

  it("empty: each of the four lists says None found and Close stays available", async () => {
    const api = new FakeApi();
    api.on("GET", `/api/gaps/topics/${T_ALGEBRA}`, EMPTY_TOPIC_DETAIL);
    const { container, user } = await openDetail(api);

    const panel = await screen.findByTestId("topic-detail");
    await within(panel).findByTestId("topic-detail-misconceptions");
    expect(within(panel).getAllByText("None found")).toHaveLength(4);
    await expectNoAxeViolations(container);

    await user.click(within(panel).getByRole("button", { name: "Close topic detail" }));
    expect(screen.queryByTestId("topic-detail")).not.toBeInTheDocument();
  });

  it("loaded: lists misconceptions, recommendations, patterns, gaps and the warning, and passes axe", async () => {
    const api = new FakeApi();
    api.on("GET", `/api/gaps/topics/${T_ALGEBRA}`, FULL_TOPIC_DETAIL);
    const { container } = await openDetail(api);

    const panel = await screen.findByTestId("topic-detail");
    await within(panel).findByTestId("topic-detail-misconception");
    for (const testId of ["topic-detail-recommendation", "topic-detail-pattern", "topic-detail-gap", "topic-detail-warning"]) {
      expect(within(panel).getAllByTestId(testId)).toHaveLength(1);
    }
    expect(within(panel).queryByText("None found")).not.toBeInTheDocument();
    await expectNoAxeViolations(container);
  });
});

// ---------------------------------------------------------------------------
// Revision plans
// ---------------------------------------------------------------------------

describe("plan list states", () => {
  it("loading: shows a pending indicator and keeps Create a new plan and the status filter", async () => {
    const api = new FakeApi();
    const release = hold(api, "GET", "/api/plans", () => jsonResponse({ plans: [] }));
    const { container } = await openStudent(api, "/plans");

    expect(await screen.findByText("Loading plans…")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Create a new plan" })).toHaveAttribute("href", "/plans/new");
    expect(screen.getByLabelText("Status")).toBeEnabled();
    await expectNoAxeViolations(container);
    release();
    await screen.findByTestId("plan-list-empty");
  });

  it("error: shows Retry and keeps Create a new plan; Retry loads the list", async () => {
    const api = new FakeApi();
    let calls = 0;
    api.on("GET", "/api/plans", () => (++calls === 1 ? failure(503, "SERVICE_UNAVAILABLE") : jsonResponse({ plans: [] })));
    const user = userEvent.setup();
    const { container } = await openStudent(api, "/plans");

    const banner = await screen.findByTestId("error-banner");
    expect(screen.getByRole("link", { name: "Create a new plan" })).toBeInTheDocument();
    await expectNoAxeViolations(container);
    await user.click(within(banner).getByRole("button", { name: "Retry" }));
    await screen.findByTestId("plan-list-empty");
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
  });

  it("empty: explains the empty list and offers the plan form twice (primary and quiet)", async () => {
    const api = new FakeApi();
    api.on("GET", "/api/plans", { plans: [] });
    const { container } = await openStudent(api, "/plans");

    const empty = await screen.findByTestId("plan-list-empty");
    expect(within(empty).getByRole("link", { name: "Create a new plan" })).toHaveAttribute("href", "/plans/new");
    expect(within(empty).getByRole("link", { name: "Go to the plan form" })).toHaveAttribute("href", "/plans/new");
    await expectNoAxeViolations(container);
  });

  it("loaded: each row exposes a status badge with text, progress facts and a View plan link", async () => {
    const api = new FakeApi();
    const { container } = await openStudent(api, "/plans");

    const row = await screen.findByTestId("plan-list-item");
    expect(within(row).getByTestId("plan-item-status")).toHaveTextContent("active");
    expect(within(row).getByTestId("plan-item-progress")).toHaveTextContent("1 activity completed");
    expect(within(row).getByRole("link", { name: "View plan" })).toHaveAttribute("href", `/plans/${PLAN_ID}`);
    await expectNoAxeViolations(container);
  });
});

describe("plan form states", () => {
  const MINUTES = "Total available minutes (1 to 100000)";

  it("validation: an empty submit shows the field error, sends nothing and passes axe", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { container } = await openStudent(api, "/plans/new");

    await user.click(screen.getByRole("button", { name: "Generate plan" }));
    expect(await screen.findByLabelText(MINUTES)).toHaveAttribute("aria-invalid", "true");
    expect(api.callsTo("POST", "/api/plans/generate")).toHaveLength(0);
    expect(screen.getByRole("link", { name: "View revision plans" })).toHaveAttribute("href", "/plans");
    await expectNoAxeViolations(container);
  });

  it("pending: shows the slow-call indicator and disables only the submit control", async () => {
    const api = new FakeApi();
    const release = hold(api, "POST", "/api/plans/generate", () => jsonResponse(planBody("active"), 201));
    const user = userEvent.setup();
    const { container } = await openStudent(api, "/plans/new");

    await user.type(screen.getByLabelText(MINUTES), "120");
    await user.click(screen.getByRole("button", { name: "Generate plan" }));
    expect(await screen.findByText("Generating plan…")).toBeInTheDocument();
    expect(screen.getByTestId("slow-call-message")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate plan" })).toBeDisabled();
    expect(screen.getByRole("link", { name: "View revision plans" })).toBeInTheDocument();
    await expectNoAxeViolations(container);
    release();
    await screen.findByTestId("plan-detail-screen");
  });

  it("error: keeps the entered value and offers Retry, which resends the same request", async () => {
    const api = new FakeApi();
    let calls = 0;
    api.on("POST", "/api/plans/generate", () => (++calls === 1 ? failure(503, "SERVICE_UNAVAILABLE") : jsonResponse(planBody("active"), 201)));
    const user = userEvent.setup();
    const { container } = await openStudent(api, "/plans/new");

    await user.type(screen.getByLabelText(MINUTES), "120");
    await user.click(screen.getByRole("button", { name: "Generate plan" }));
    const banner = await screen.findByTestId("error-banner");
    expect(screen.getByLabelText(MINUTES)).toHaveValue("120");
    await expectNoAxeViolations(container);

    await user.click(within(banner).getByRole("button", { name: "Retry" }));
    await screen.findByTestId("plan-detail-screen");
    const bodies = api.callsTo("POST", "/api/plans/generate").map((call) => call.body);
    expect(bodies).toEqual([{ time_available: 120 }, { time_available: 120 }]);
  });

  it("gap report required: the notice keeps its recovery action", async () => {
    const api = new FakeApi();
    api.on("POST", "/api/plans/generate", () => failure(404, "GAP_REPORT_NOT_FOUND"));
    const user = userEvent.setup();
    const { container } = await openStudent(api, "/plans/new");

    await user.type(screen.getByLabelText(MINUTES), "90");
    await user.click(screen.getByRole("button", { name: "Generate plan" }));
    const notice = await screen.findByTestId("plan-gap-report-required");
    expect(within(notice).getByRole("button", { name: "Build gap report and create plan" })).toBeEnabled();
    await expectNoAxeViolations(container);
  });
});

describe("plan detail states", () => {
  it("loading: shows a pending indicator and keeps the link back to the plan list", async () => {
    const api = new FakeApi();
    const release = hold(api, "GET", `/api/plans/${PLAN_ID}`, () => jsonResponse(planBody("active")));
    const { container } = await openStudent(api, `/plans/${PLAN_ID}`);

    expect(await screen.findByText("Loading plan…")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Back to revision plans" })).toHaveAttribute("href", "/plans");
    await expectNoAxeViolations(container);
    release();
    await screen.findByTestId("plan-detail-screen");
  });

  it("error: shows Retry and the back link; Retry loads the plan", async () => {
    const api = new FakeApi();
    let calls = 0;
    api.on("GET", `/api/plans/${PLAN_ID}`, () => (++calls === 1 ? failure(503, "SERVICE_UNAVAILABLE") : jsonResponse(planBody("active"))));
    const user = userEvent.setup();
    const { container } = await openStudent(api, `/plans/${PLAN_ID}`);

    const banner = await screen.findByTestId("error-banner");
    expect(screen.getByRole("link", { name: "Back to revision plans" })).toBeInTheDocument();
    await expectNoAxeViolations(container);
    await user.click(within(banner).getByRole("button", { name: "Retry" }));
    await screen.findByTestId("plan-detail-screen");
  });

  it("loaded (active): groups activities by date, keeps completion and re-plan controls, passes axe", async () => {
    const api = new FakeApi();
    api.on("GET", `/api/plans/${PLAN_ID}`, planBody("active"));
    const user = userEvent.setup();
    const { container } = await openStudent(api, `/plans/${PLAN_ID}`);

    await screen.findByTestId("plan-detail-screen");
    expect(screen.getByTestId("plan-progress")).toHaveTextContent("1 of 2 activities completed");
    expect(screen.getAllByTestId("plan-warning")).toHaveLength(1);
    expect(screen.getAllByTestId("plan-activity-group")).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Re-plan" })).toBeEnabled();
    await expectNoAxeViolations(container);

    // The completion form of one activity is part of the loaded state.
    await user.click(screen.getByRole("button", { name: "Mark Algebra basics complete" }));
    expect(screen.getByRole("button", { name: "Confirm completion" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeEnabled();
    await expectNoAxeViolations(container);
  });

  it("loaded (completed): is read-only, with no completion or re-plan control, and passes axe", async () => {
    const api = new FakeApi();
    api.on("GET", `/api/plans/${PLAN_ID}`, planBody("completed"));
    const { container } = await openStudent(api, `/plans/${PLAN_ID}`);

    await screen.findByTestId("plan-read-only");
    expect(screen.queryByRole("button", { name: /complete$/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Re-plan" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "All plans" })).toHaveAttribute("href", "/plans");
    await expectNoAxeViolations(container);
  });
});

// ---------------------------------------------------------------------------
// Assistant
// ---------------------------------------------------------------------------

describe("assistant session list states", () => {
  it("loading: shows a pending indicator and keeps the new-session form", async () => {
    const api = new FakeApi();
    const release = hold(api, "GET", "/api/assistant/sessions", () => jsonResponse({ sessions: [] }));
    const { container } = await openStudent(api, "/assistant");

    expect(await screen.findAllByText("Loading sessions…")).not.toHaveLength(0);
    expect(screen.getByRole("button", { name: "Start session" })).toBeEnabled();
    expect(screen.getByLabelText("Topic")).toBeEnabled();
    await expectNoAxeViolations(container);
    release();
    await screen.findByTestId("assistant-session-list-empty");
  });

  it("error (unavailable): shows Retry and keeps the new-session form; Retry loads the sessions", async () => {
    const api = new FakeApi();
    let calls = 0;
    api.on("GET", "/api/assistant/sessions", () => (++calls === 1 ? failure(503, "SERVICE_UNAVAILABLE") : jsonResponse({ sessions: [session(SESSION_ID, true)] })));
    const user = userEvent.setup();
    const { container } = await openStudent(api, "/assistant");

    const banner = await screen.findByTestId("error-banner");
    expect(screen.getByRole("button", { name: "Start session" })).toBeEnabled();
    await expectNoAxeViolations(container);
    await user.click(within(banner).getByRole("button", { name: "Retry" }));
    await screen.findByTestId("assistant-sessions");
  });

  it("error (other failure): offers Retry loading sessions next to the message", async () => {
    const api = new FakeApi();
    api.on("GET", "/api/assistant/sessions", () => failure(500, "SERVER_BROKE"));
    const { container } = await openStudent(api, "/assistant");

    await screen.findByTestId("error-banner");
    expect(screen.getByRole("button", { name: "Retry loading sessions" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Start session" })).toBeEnabled();
    await expectNoAxeViolations(container);
  });

  it("empty: explains that there are no sessions and keeps the new-session control", async () => {
    const api = new FakeApi();
    api.on("GET", "/api/assistant/sessions", { sessions: [] });
    const { container } = await openStudent(api, "/assistant");

    const empty = await screen.findByTestId("assistant-session-list-empty");
    expect(empty).toHaveTextContent("You have no assistant sessions yet.");
    expect(screen.getByRole("button", { name: "Start session" })).toBeEnabled();
    await expectNoAxeViolations(container);
  });

  it("starting a session: shows the pending indicator and keeps the form in place", async () => {
    const api = new FakeApi();
    const release = hold(api, "POST", "/api/assistant/sessions", () => jsonResponse(session(SESSION_ID, true), 201));
    const user = userEvent.setup();
    const { container } = await openStudent(api, "/assistant");

    await screen.findByTestId("assistant-sessions");
    await user.click(screen.getByRole("button", { name: "Start session" }));
    expect(await screen.findByText("Starting session…")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start session" })).toBeDisabled();
    await expectNoAxeViolations(container);
    release();
    await screen.findByTestId("assistant-chat");
  });

  it("loaded: lists sessions with text status and passes axe, with a mixed Active and Ended list", async () => {
    const api = new FakeApi();
    api.on("GET", "/api/assistant/sessions", {
      sessions: [session(SESSION_ID, true), session("77777777-0000-4000-8000-000000000001", false)],
    });
    const { container } = await openStudent(api, "/assistant");

    const rows = await screen.findAllByTestId("assistant-session-item");
    expect(rows.map((row) => within(row).getByTestId("assistant-session-status").textContent)).toEqual(["Active", "Ended"]);
    await expectNoAxeViolations(container);
  });
});

describe("assistant chat states", () => {
  const CHAT = `/assistant/${SESSION_ID}`;
  const HISTORY = `/api/assistant/sessions/${SESSION_ID}/messages`;

  it("loading: shows a pending indicator, keeps All sessions and a disabled composer, passes axe", async () => {
    const api = new FakeApi();
    const release = hold(api, "GET", HISTORY, () => jsonResponse(messages(false)));
    const { container } = await openStudent(api, CHAT);

    expect(await screen.findByText("Loading messages…")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "All sessions" })).toHaveAttribute("href", "/assistant");
    expect(screen.getByLabelText("Your question")).toBeDisabled();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
    await expectNoAxeViolations(container);

    release();
    await screen.findByTestId("assistant-messages");
    expect(screen.getByLabelText("Your question")).toBeEnabled();
  });

  it("error (unavailable): shows Retry and All sessions; Retry loads the conversation", async () => {
    const api = new FakeApi();
    let calls = 0;
    api.on("GET", HISTORY, () => (++calls === 1 ? failure(503, "ASSISTANT_UNAVAILABLE") : jsonResponse(messages(false))));
    const user = userEvent.setup();
    const { container } = await openStudent(api, CHAT);

    const banner = await screen.findByTestId("error-banner");
    expect(screen.getByRole("link", { name: "All sessions" })).toBeInTheDocument();
    expect(screen.getByLabelText("Your question")).toBeDisabled();
    await expectNoAxeViolations(container);

    await user.click(within(banner).getByRole("button", { name: "Retry" }));
    await screen.findByTestId("assistant-messages");
    expect(screen.getByLabelText("Your question")).toBeEnabled();
  });

  it("error (other failure): offers Retry loading messages", async () => {
    const api = new FakeApi();
    api.on("GET", HISTORY, () => failure(500, "SERVER_BROKE"));
    const { container } = await openStudent(api, CHAT);

    await screen.findByTestId("error-banner");
    expect(screen.getByRole("button", { name: "Retry loading messages" })).toBeEnabled();
    await expectNoAxeViolations(container);
  });

  it("empty: invites the first question and keeps the composer enabled", async () => {
    const api = new FakeApi();
    api.on("GET", HISTORY, { session_id: SESSION_ID, messages: [] });
    const { container } = await openStudent(api, CHAT);

    expect(await screen.findByTestId("assistant-empty-history")).toHaveTextContent("No messages yet. Ask your first question below.");
    expect(screen.getByLabelText("Your question")).toBeEnabled();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled(); // nothing typed yet
    await expectNoAxeViolations(container);
  });

  it("loaded: shows both roles with timestamps and readable sources, and passes axe", async () => {
    const api = new FakeApi();
    api.on("GET", HISTORY, messages(true));
    const { container } = await openStudent(api, CHAT);

    const items = await screen.findAllByTestId("assistant-message");
    expect(items.map((item) => item.getAttribute("data-role"))).toEqual(["user", "assistant"]);
    expect(within(items[1] as HTMLElement).getByTestId("citations")).toHaveTextContent("calculus.pdf");
    expect(items.every((item) => item.querySelector("time") !== null)).toBe(true);
    await expectNoAxeViolations(container);
  });

  it("send failure: restores the question, shows Retry and passes axe", async () => {
    const api = new FakeApi();
    api.on("POST", HISTORY, () => failure(503, "ASSISTANT_UNAVAILABLE"));
    const user = userEvent.setup();
    const { container } = await openStudent(api, CHAT);

    await screen.findByTestId("assistant-messages");
    await user.type(screen.getByLabelText("Your question"), "What is continuity?");
    await user.click(screen.getByRole("button", { name: "Send" }));
    const banner = await screen.findByTestId("error-banner");
    expect(within(banner).getByRole("button", { name: "Retry" })).toBeEnabled();
    expect(screen.getByLabelText("Your question")).toHaveValue("What is continuity?");
    await expectNoAxeViolations(container);
  });

  it("ended session: explains it, offers a new session and disables the composer", async () => {
    const api = new FakeApi();
    api.on("GET", "/api/assistant/sessions", { sessions: [session(SESSION_ID, false)] });
    const { container } = await openStudent(api, CHAT);

    const ended = await screen.findByTestId("assistant-session-ended");
    expect(within(ended).getByRole("button", { name: "Start a new session with the same topic" })).toBeEnabled();
    expect(screen.getByLabelText("Your question")).toBeDisabled();
    expect(screen.getByRole("link", { name: "All sessions" })).toBeInTheDocument();
    await expectNoAxeViolations(container);
  });

  it("session pane: a failed session list keeps Retry sessions and the conversation usable", async () => {
    const api = new FakeApi();
    let listCalls = 0;
    api.on("GET", "/api/assistant/sessions", () => (++listCalls === 1 ? jsonResponse({ sessions: [session(SESSION_ID, true)] }) : failure(503, "SERVICE_UNAVAILABLE")));
    const user = userEvent.setup();
    const { container } = await openStudent(api, "/assistant");

    await user.click(await screen.findByRole("link", { name: "No topic" }));
    await screen.findByTestId("assistant-chat");
    const pane = await screen.findByRole("navigation", { name: "Sessions" });
    expect(await within(pane).findByRole("button", { name: "Retry sessions" })).toBeEnabled();
    expect(within(pane).getByRole("link", { name: "New session" })).toHaveAttribute("href", "/assistant");
    await screen.findByTestId("assistant-messages");
    expect(screen.getByLabelText("Your question")).toBeEnabled();
    await expectNoAxeViolations(container);
  });
});

describe("assistant responsive composition (semantic, no pixel snapshots)", () => {
  const CHAT = `/assistant/${SESSION_ID}`;

  it("renders the session pane before the conversation, with the composer after the thread", async () => {
    const api = new FakeApi();
    const { container } = await openStudent(api, CHAT);
    await screen.findByTestId("assistant-messages");

    const root = container.querySelector(".assistant-chat") as HTMLElement;
    expect(Array.from(root.children).map((child) => child.className.split(" ")[0])).toEqual([
      "assistant-chat__session-pane",
      "assistant-chat__conversation",
    ]);

    const pane = within(root).getByRole("navigation", { name: "Sessions" });
    await within(pane).findByRole("link", { name: /No topic/ });
    expect(within(pane).getByRole("link", { name: /No topic/ })).toHaveAttribute("aria-current", "page");

    // One conversation order for the single-pane layout: header, thread, composer.
    const heading = screen.getByRole("heading", { level: 1, name: "Assistant chat" });
    const thread = screen.getByTestId("assistant-messages");
    const composer = screen.getByRole("form", { name: "Ask a question" });
    expect(heading.compareDocumentPosition(thread) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(thread.compareDocumentPosition(composer) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("keeps an All sessions link in the conversation pane, so no action depends on the desktop pane", async () => {
    const api = new FakeApi();
    await openStudent(api, CHAT);
    await screen.findByTestId("assistant-messages");

    const conversation = document.querySelector(".assistant-chat__conversation") as HTMLElement;
    expect(within(conversation).getByRole("link", { name: "All sessions" })).toHaveAttribute("href", "/assistant");
    expect(within(conversation).getByRole("button", { name: "Send" })).toBeInTheDocument();
    expect(conversation.contains(document.querySelector(".assistant-chat__session-pane"))).toBe(false);
  });
});

// ---------------------------------------------------------------------------
// Dashboard
// ---------------------------------------------------------------------------

describe("dashboard states", () => {
  it("loading: every section shows its own indicator and the filters stay available", async () => {
    const api = new FakeApi();
    const releases = ["overview", "topics", "trends", "insights"].map((name) =>
      hold(api, "GET", `/api/dashboard/${name}`, () => jsonResponse({ has_data: false })),
    );
    const { container } = await openStudent(api, "/dashboard");

    expect(await screen.findByText("Loading overview…")).toBeInTheDocument();
    expect(screen.getByText("Filters")).toBeInTheDocument();
    await expectNoAxeViolations(container);
    for (const release of releases) release();
    await waitFor(() => expect(screen.queryByText("Loading overview…")).not.toBeInTheDocument());
  });

  it("error in one section: that section offers Retry and the others keep their data", async () => {
    const api = new FakeApi();
    let calls = 0;
    const insightsBody = {
      generated_at: GENERATED_AT,
      filters: {},
      has_data: true,
      total: 1,
      counts_by_severity: { high: 1 },
      insights: [{ type: "weak_topic", severity: "high", priority: 1, topic_id: T_ALGEBRA, topic_name: "Algebra", message: "Practise algebra", evidence: {} }],
    };
    api.on("GET", "/api/dashboard/insights", () => (++calls === 1 ? failure(503, "SERVICE_UNAVAILABLE") : jsonResponse(insightsBody)));
    const user = userEvent.setup();
    const { container } = await openStudent(api, "/dashboard");

    const insights = await screen.findByTestId("dashboard-insights");
    const retry = await within(insights).findByRole("button", { name: "Retry" });
    expect(await screen.findByTestId("dashboard-topics")).toBeInTheDocument();
    await expectNoAxeViolations(container);

    await user.click(retry);
    await waitFor(() => expect(within(screen.getByTestId("dashboard-insights")).queryByRole("button", { name: "Retry" })).not.toBeInTheDocument());
    await waitFor(() => expect(screen.getAllByTestId("dashboard-insight").length).toBeGreaterThan(0));
  });

  it("empty: the getting-started panel keeps Upload material as its primary action", async () => {
    const api = new FakeApi();
    for (const name of ["overview", "topics", "trends", "insights"]) api.on("GET", `/api/dashboard/${name}`, { has_data: false });
    const { container } = await openStudent(api, "/dashboard");

    const panel = await screen.findByTestId("dashboard-getting-started");
    expect(within(panel).getByRole("link", { name: "Upload material" })).toHaveClass("btn--primary");
    await expectNoAxeViolations(container);
  });
});
