/**
 * Integration tests for the Plan_View (PlanFormScreen, PlanListScreen and PlanDetailScreen).
 *
 * The real screens run inside the real SessionProvider, SessionManager, SDK client, request
 * runner and a MemoryRouter. Only the network (`fetch`) is replaced by a small in-memory backend.
 *
 * Validates: Requirements 12.3, 12.4, 12.9, 12.11, 12.13, 12.14, 12.15
 */
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { formatLocalDate } from "../../src/logic/format/dates";
import { GAP_REPORT_REQUIRED_MESSAGE, PlanFormScreen } from "../../src/screens/plans/PlanFormScreen";
import { NO_PLANS_MESSAGE, PlanListScreen } from "../../src/screens/plans/PlanListScreen";
import { PlanDetailScreen } from "../../src/screens/plans/PlanDetailScreen";
import { SessionManager } from "../../src/session/SessionManager";
import { SessionProvider } from "../../src/session/SessionProvider";

const BASE = "http://api.test";
const USER_ID = "99999999-9999-4999-8999-999999999999";
const T_ALGEBRA = "11111111-1111-4111-8111-111111111111";
const T_BIOLOGY = "22222222-2222-4222-8222-222222222222";
const T_CHEMISTRY = "33333333-3333-4333-8333-333333333333";

// ---------------------------------------------------------------------------
// In-memory backend
// ---------------------------------------------------------------------------

type JsonBody = Record<string, unknown>;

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

interface Call {
  method: string;
  path: string;
  search: URLSearchParams;
  body: JsonBody | null;
}

type Result = Response | Promise<Response>;

interface Backend {
  generate: (body: JsonBody) => Result;
  analysis: () => Result;
  list: (status: string | null) => Result;
  getPlan: (planId: string) => Result;
  updatePlan: (planId: string, body: JsonBody) => Result;
  complete: (planId: string, activityId: string, body: JsonBody) => Result;
}

function makeFetch(backend: Backend) {
  const requests: Call[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = new URL(String(input));
    const method = init?.method ?? "GET";
    if (url.pathname === "/api/auth/login") {
      return reply(200, { access_token: accessToken(), refresh_token: "refresh-1", token_type: "bearer", expires_in: 900 });
    }
    const body = typeof init?.body === "string" ? (JSON.parse(init.body) as JsonBody) : null;
    requests.push({ method, path: url.pathname, search: url.searchParams, body });

    if (url.pathname === "/api/plans/generate" && method === "POST") return backend.generate(body ?? {});
    if (url.pathname === "/api/gaps/analysis") return backend.analysis();
    if (url.pathname === "/api/plans" && method === "GET") return backend.list(url.searchParams.get("status"));
    const complete = /^\/api\/plans\/([^/]+)\/activities\/([^/]+)\/complete$/.exec(url.pathname);
    if (complete && method === "POST") {
      return backend.complete(decodeURIComponent(complete[1]), decodeURIComponent(complete[2]), body ?? {});
    }
    const one = /^\/api\/plans\/([^/]+)$/.exec(url.pathname);
    if (one && method === "GET") return backend.getPlan(decodeURIComponent(one[1]));
    if (one && method === "PUT") return backend.updatePlan(decodeURIComponent(one[1]), body ?? {});
    return reply(404, { detail: "unexpected request" });
  });
  const calls = (method: string, path: string): Call[] => requests.filter((r) => r.method === method && r.path === path);
  return { fetchMock, calls, requests };
}

// ---------------------------------------------------------------------------
// Response builders
// ---------------------------------------------------------------------------

function activityJson(id: string, title: string, over: JsonBody = {}): JsonBody {
  return {
    id,
    plan_id: "plan-1",
    topic_id: T_ALGEBRA,
    topic_name: "Algebra",
    activity_type: "study",
    kind: "study",
    title,
    description: `${title} description`,
    scheduled_date: null,
    estimated_minutes: 30,
    duration_minutes: null,
    status: "pending",
    completed: false,
    completed_at: null,
    notes: null,
    revision: 1,
    citations: [],
    ...over,
  };
}

function completedActivity(id: string, title: string, over: JsonBody = {}): JsonBody {
  return activityJson(id, title, { status: "completed", completed: true, completed_at: "2030-01-10T10:00:00Z", ...over });
}

function planJson(over: JsonBody = {}): JsonBody {
  const activities = (over.activities as JsonBody[] | undefined) ?? [
    activityJson("act-1", "Algebra basics", { scheduled_date: "2030-01-10" }),
    activityJson("act-2", "Biology recap", { topic_id: T_BIOLOGY, topic_name: "Biology", activity_type: "review" }),
  ];
  const done = activities.filter((a) => a.completed === true).length;
  return {
    id: "plan-1",
    user_id: USER_ID,
    gap_report_id: null,
    status: "active",
    revision: 1,
    total_minutes: 120,
    estimated_completion_date: "2030-01-12",
    created_at: "2030-01-01T09:00:00Z",
    updated_at: "2030-01-01T09:00:00Z",
    plan: {},
    progress: { total: activities.length, completed: done, pending: activities.length - done },
    warnings: [],
    changes: null,
    ...over,
    activities,
  };
}

function analysisResponse(): JsonBody {
  return {
    report: {
      version: 1,
      user_id: USER_ID,
      generated_at: "2030-01-01T08:00:00Z",
      filters: { topic_ids: null, since: null, until: null, completed_only: false },
      has_data: true,
      summary: { topics: 1, answers: 5, attempts: 1, weak: 1, medium: 0, strong: 0, insufficient_data: 0, overall_score_pct: 40 },
      weak_topic_ids: [T_ALGEBRA],
      medium_topic_ids: [],
      strong_topic_ids: [],
      insufficient_topic_ids: [],
      topics: [{ topic_id: T_ALGEBRA, topic_name: "Algebra", level: "weak", score_pct: 40, explanation: "" }],
      cross_topic_patterns: [],
      conceptual_gaps: [],
      recommendations: [],
      warnings: [],
    },
    cache: { source: "computed", generated_at: "2030-01-01T08:00:00Z" },
  };
}

function summaryJson(id: string, status: string, createdAt: string, over: JsonBody = {}): JsonBody {
  return {
    id,
    gap_report_id: null,
    status,
    revision: 1,
    total_minutes: 90,
    estimated_completion_date: null,
    created_at: createdAt,
    updated_at: createdAt,
    exam_date: null,
    topic_count: 2,
    progress: { completed_activities: 1, completed_minutes: 30, remaining_minutes: 60 },
    ...over,
  };
}

const unexpected = (what: string) => (): Result => {
  throw new Error(`Unexpected request: ${what}`);
};

const baseBackend = (overrides: Partial<Backend> = {}): Backend => ({
  generate: unexpected("generate"),
  analysis: unexpected("analysis"),
  list: unexpected("list"),
  getPlan: () => reply(200, planJson()),
  updatePlan: unexpected("updatePlan"),
  complete: unexpected("complete"),
  ...overrides,
});

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function LocationProbe() {
  const location = useLocation();
  return <output data-testid="location">{location.pathname}</output>;
}

async function renderPlans(backend: Backend, address: string) {
  const { fetchMock, calls, requests } = makeFetch(backend);
  const manager = new SessionManager({ baseUrl: BASE, fetch: fetchMock as unknown as typeof fetch });
  await manager.login("student@example.com", "Password1!");
  const user = userEvent.setup();
  render(
    <SessionProvider manager={manager}>
      <MemoryRouter initialEntries={[address]}>
        <Routes>
          <Route path="/plans" element={<PlanListScreen />} />
          <Route path="/plans/new" element={<PlanFormScreen />} />
          <Route path="/plans/:planId" element={<PlanDetailScreen />} />
        </Routes>
        <LocationProbe />
      </MemoryRouter>
    </SessionProvider>,
  );
  return { user, calls, requests };
}

function activityItem(id: string): HTMLElement {
  const item = screen.getAllByTestId("plan-activity").find((el) => el.getAttribute("data-activity-id") === id);
  if (!item) throw new Error(`Activity ${id} is not shown`);
  return item;
}

beforeEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
});

afterEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
});

// ---------------------------------------------------------------------------
// Generation and recovery (Req 12.3, 12.4)
// ---------------------------------------------------------------------------

describe("Plan_View: plan generation", () => {
  it("sends the form values and opens the plan detail of the returned plan id on 201", async () => {
    const created = planJson({ id: "plan-new" });
    const { user, calls } = await renderPlans(
      baseBackend({ generate: () => reply(201, created), getPlan: (id) => reply(200, id === "plan-new" ? created : planJson()) }),
      "/plans/new",
    );

    await user.type(screen.getByLabelText(/Total available minutes/), "120");
    await user.type(screen.getByLabelText(/Exam date/), "2030-02-01");
    await user.type(screen.getByLabelText(/Start date/), "2030-01-05");
    await user.type(screen.getByLabelText(/Daily minutes/), "45");
    await user.click(screen.getByRole("button", { name: "Generate plan" }));

    expect(await screen.findByTestId("plan-detail-screen")).toBeInTheDocument();
    expect(screen.getByTestId("location")).toHaveTextContent("/plans/plan-new");
    expect(calls("POST", "/api/plans/generate")).toHaveLength(1);
    expect(calls("POST", "/api/plans/generate")[0].body).toEqual({
      time_available: 120,
      exam_date: "2030-02-01",
      start_date: "2030-01-05",
      daily_minutes: 45,
    });
    await waitFor(() => expect(calls("GET", "/api/plans/plan-new")).toHaveLength(1));
  });

  it("explains that a gap report is required on GAP_REPORT_NOT_FOUND, without a generic error", async () => {
    const { user, calls } = await renderPlans(
      baseBackend({ generate: () => codedError(404, "GAP_REPORT_NOT_FOUND", "no gap report") }),
      "/plans/new",
    );

    await user.type(screen.getByLabelText(/Total available minutes/), "90");
    await user.click(screen.getByRole("button", { name: "Generate plan" }));

    const required = await screen.findByTestId("plan-gap-report-required");
    expect(required).toHaveTextContent(GAP_REPORT_REQUIRED_MESSAGE);
    expect(within(required).getAllByRole("button")).toHaveLength(1);
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(calls("GET", "/api/gaps/analysis")).toHaveLength(0);
    expect(screen.getByLabelText(/Total available minutes/)).toHaveValue("90");
  });

  it("runs the unfiltered gap analysis and then repeats the same plan request with one click", async () => {
    const created = planJson({ id: "plan-recovered" });
    let generateCalls = 0;
    const { user, calls, requests } = await renderPlans(
      baseBackend({
        generate: () => {
          generateCalls += 1;
          return generateCalls === 1 ? codedError(404, "GAP_REPORT_NOT_FOUND", "no gap report") : reply(201, created);
        },
        analysis: () => reply(200, analysisResponse()),
        getPlan: () => reply(200, created),
      }),
      "/plans/new",
    );

    await user.type(screen.getByLabelText(/Total available minutes/), "90");
    await user.type(screen.getByLabelText(/Exam date/), "2030-03-01");
    await user.type(screen.getByLabelText(/Daily minutes/), "30");
    await user.click(screen.getByRole("button", { name: "Generate plan" }));

    await user.click(await screen.findByRole("button", { name: "Build gap report and create plan" }));

    expect(await screen.findByTestId("plan-detail-screen")).toBeInTheDocument();
    expect(screen.getByTestId("location")).toHaveTextContent("/plans/plan-recovered");

    // Order: generate, analysis, generate. The analysis has no filters and no refresh.
    const sequence = requests
      .filter((r) => r.path === "/api/plans/generate" || r.path === "/api/gaps/analysis")
      .map((r) => r.path);
    expect(sequence).toEqual(["/api/plans/generate", "/api/gaps/analysis", "/api/plans/generate"]);
    const analysis = calls("GET", "/api/gaps/analysis")[0];
    expect([...analysis.search.keys()]).toEqual([]);

    const [first, second] = calls("POST", "/api/plans/generate");
    expect(second.body).toEqual(first.body);
    expect(second.body).toEqual({ time_available: 90, exam_date: "2030-03-01", daily_minutes: 30 });
  });

  it("shows the new error when the repeated plan request fails and offers no second recovery control", async () => {
    let generateCalls = 0;
    const { user } = await renderPlans(
      baseBackend({
        generate: () => {
          generateCalls += 1;
          return generateCalls === 1
            ? codedError(404, "GAP_REPORT_NOT_FOUND", "no gap report")
            : reply(500, { detail: "Plan generation exploded" });
        },
        analysis: () => reply(200, analysisResponse()),
      }),
      "/plans/new",
    );

    await user.type(screen.getByLabelText(/Total available minutes/), "75");
    await user.click(screen.getByRole("button", { name: "Generate plan" }));
    await user.click(await screen.findByRole("button", { name: "Build gap report and create plan" }));

    expect(await screen.findByTestId("error-banner")).toBeInTheDocument();
    expect(screen.queryByTestId("plan-gap-report-required")).not.toBeInTheDocument();
    expect(screen.queryByTestId("plan-detail-screen")).not.toBeInTheDocument();
    expect(screen.getByLabelText(/Total available minutes/)).toHaveValue("75");
  });

  it("shows the analysis error and sends no second plan request when the gap analysis fails", async () => {
    const { user, calls } = await renderPlans(
      baseBackend({
        generate: () => codedError(404, "GAP_REPORT_NOT_FOUND", "no gap report"),
        analysis: () => reply(500, { detail: "Analysis exploded" }),
      }),
      "/plans/new",
    );

    await user.type(screen.getByLabelText(/Total available minutes/), "60");
    await user.click(screen.getByRole("button", { name: "Generate plan" }));
    await user.click(await screen.findByRole("button", { name: "Build gap report and create plan" }));

    expect(await screen.findByTestId("error-banner")).toBeInTheDocument();
    expect(calls("POST", "/api/plans/generate")).toHaveLength(1);
    expect(screen.queryByTestId("plan-detail-screen")).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Plan list (Req 12.5, 12.6)
// ---------------------------------------------------------------------------

describe("Plan_View: plan list", () => {
  it("lists plans newest first, requests the chosen status and links to the plan form when empty", async () => {
    const all = [
      summaryJson("old", "completed", "2030-01-01T09:00:00Z"),
      summaryJson("new", "active", "2030-02-01T09:00:00Z", { exam_date: "2030-03-01", estimated_completion_date: "2030-02-20" }),
    ];
    const { user, calls } = await renderPlans(
      baseBackend({ list: (status) => reply(200, { plans: status === null ? all : status === "completed" ? [all[0]] : [] }) }),
      "/plans",
    );

    const items = await screen.findAllByTestId("plan-list-item");
    expect(items).toHaveLength(2);
    expect(within(items[0]).getByTestId("plan-item-status")).toHaveTextContent("active");
    expect(within(items[0]).getByTestId("plan-item-exam-date")).toHaveTextContent(formatLocalDate("2030-03-01"));
    expect(within(items[1]).getByTestId("plan-item-exam-date")).toHaveTextContent("none");
    expect(within(items[1]).getByTestId("plan-item-completion")).toHaveTextContent("none");
    expect(within(items[0]).getByTestId("plan-item-progress")).toHaveTextContent("1 activity completed, 30 min done, 60 min remaining");
    expect(calls("GET", "/api/plans")[0].search.has("status")).toBe(false);
    expect(screen.getByTestId("plan-status-filter")).toHaveValue("all");

    await user.selectOptions(screen.getByTestId("plan-status-filter"), "completed");
    await waitFor(() => expect(calls("GET", "/api/plans").at(-1)?.search.get("status")).toBe("completed"));
    await waitFor(() => expect(screen.getAllByTestId("plan-list-item")).toHaveLength(1));

    await user.selectOptions(screen.getByTestId("plan-status-filter"), "abandoned");
    const empty = await screen.findByTestId("plan-list-empty");
    expect(empty).toHaveTextContent(NO_PLANS_MESSAGE);
    await user.click(within(empty).getByRole("link", { name: "Go to the plan form" }));
    expect(await screen.findByTestId("plan-form-screen")).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Activity completion (Req 12.9, 12.11, 12.15)
// ---------------------------------------------------------------------------

describe("Plan_View: activity completion", () => {
  it("sends minutes and notes, replaces the activity and shows the new progress and plan status", async () => {
    const { user, calls } = await renderPlans(
      baseBackend({
        complete: (_planId, activityId) =>
          reply(200, {
            activity:
              activityId === "act-1"
                ? completedActivity("act-1", "Algebra basics", { scheduled_date: "2030-01-10", duration_minutes: 25, notes: "Went well" })
                : completedActivity("act-2", "Biology recap", { topic_id: T_BIOLOGY, topic_name: "Biology", activity_type: "review" }),
            plan_status: activityId === "act-1" ? "active" : "completed",
            pending_count: activityId === "act-1" ? 1 : 0,
            already_completed: false,
          }),
      }),
      "/plans/plan-1",
    );

    await screen.findByTestId("plan-detail-screen");
    expect(screen.getByTestId("plan-progress")).toHaveTextContent("0 of 2 activities completed");
    expect(screen.getByTestId("plan-replan")).toBeInTheDocument();

    // The activity with a date comes first, the unscheduled one last.
    const groups = screen.getAllByTestId("plan-activity-group");
    expect(groups.map((g) => g.getAttribute("data-group"))).toEqual(["2030-01-10", "unscheduled"]);

    await user.click(within(activityItem("act-1")).getByRole("button", { name: "Mark Algebra basics complete" }));
    await user.type(screen.getByLabelText(/Actual minutes/), "25");
    await user.type(screen.getByLabelText(/Notes/), "Went well");
    await user.click(screen.getByRole("button", { name: "Confirm completion" }));

    await waitFor(() => expect(within(activityItem("act-1")).getByTestId("plan-activity-status")).toHaveTextContent("completed"));
    expect(calls("POST", "/api/plans/plan-1/activities/act-1/complete")[0].body).toEqual({
      duration_minutes: 25,
      notes: "Went well",
    });
    expect(screen.getByTestId("plan-progress")).toHaveTextContent("1 of 2 activities completed");
    expect(screen.getByTestId("plan-status")).toHaveTextContent("active");
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    // A completed activity has no completion control any more.
    expect(within(activityItem("act-1")).queryByRole("button")).not.toBeInTheDocument();

    // Completing the last activity ends the plan: the response status is shown and the controls go.
    await user.click(within(activityItem("act-2")).getByRole("button", { name: "Mark Biology recap complete" }));
    await user.click(screen.getByRole("button", { name: "Confirm completion" }));

    await waitFor(() => expect(screen.getByTestId("plan-status")).toHaveTextContent("completed"));
    expect(screen.getByTestId("plan-progress")).toHaveTextContent("2 of 2 activities completed");
    expect(calls("POST", "/api/plans/plan-1/activities/act-2/complete")[0].body).toEqual({});
    expect(screen.getByTestId("plan-read-only")).toBeInTheDocument();
    expect(screen.queryByTestId("plan-replan")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Mark .* complete/ })).not.toBeInTheDocument();
  });

  it("shows the activity as completed without an error when already_completed is true", async () => {
    const { user, calls } = await renderPlans(
      baseBackend({
        complete: () =>
          reply(200, {
            activity: completedActivity("act-1", "Algebra basics", { scheduled_date: "2030-01-10" }),
            plan_status: "active",
            pending_count: 1,
            already_completed: true,
          }),
      }),
      "/plans/plan-1",
    );

    await screen.findByTestId("plan-detail-screen");
    await user.click(within(activityItem("act-1")).getByRole("button", { name: "Mark Algebra basics complete" }));
    await user.click(screen.getByRole("button", { name: "Confirm completion" }));

    await waitFor(() => expect(within(activityItem("act-1")).getByTestId("plan-activity-status")).toHaveTextContent("completed"));
    expect(calls("POST", "/api/plans/plan-1/activities/act-1/complete")).toHaveLength(1);
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByTestId("plan-progress")).toHaveTextContent("1 of 2 activities completed");
    // The completion form is closed again.
    expect(screen.queryByRole("button", { name: "Confirm completion" })).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Re-plan (Req 12.13, 12.14)
// ---------------------------------------------------------------------------

describe("Plan_View: re-plan", () => {
  it("replaces the plan with the returned one and shows the change record", async () => {
    const updated = planJson({
      revision: 2,
      total_minutes: 150,
      estimated_completion_date: "2030-01-20",
      warnings: ["Exam is close", "Few minutes left"],
      activities: [
        completedActivity("act-1", "Algebra basics", { scheduled_date: "2030-01-10" }),
        activityJson("act-3", "Chemistry drill", {
          topic_id: T_CHEMISTRY,
          topic_name: "Chemistry",
          activity_type: "practice",
          scheduled_date: "2030-01-15",
        }),
      ],
      changes: {
        revision: 2,
        topics_added: [T_CHEMISTRY],
        topics_removed: [T_BIOLOGY],
        completed_minutes: 30,
        remaining_minutes: 120,
      },
    });
    const { user, calls } = await renderPlans(baseBackend({ updatePlan: () => reply(200, updated) }), "/plans/plan-1");

    await screen.findByTestId("plan-detail-screen");
    expect(screen.queryByTestId("plan-warnings")).not.toBeInTheDocument();
    expect(screen.queryByTestId("plan-change-record")).not.toBeInTheDocument();

    await user.type(screen.getByLabelText(/Remaining minutes/), "120");
    await user.type(screen.getByLabelText(/Daily minutes/), "40");
    await user.click(screen.getByLabelText("Re-analyze gaps first"));
    await user.click(screen.getByRole("button", { name: "Re-plan" }));

    await waitFor(() => expect(screen.getByTestId("plan-revision")).toHaveTextContent("2"));
    expect(calls("PUT", "/api/plans/plan-1")[0].body).toEqual({ reanalyze: true, time_available: 120, daily_minutes: 40 });

    expect(screen.getByTestId("plan-total-minutes")).toHaveTextContent("150");
    expect(screen.getByTestId("plan-completion-date")).toHaveTextContent(formatLocalDate("2030-01-20"));
    expect(screen.getByTestId("plan-progress")).toHaveTextContent("1 of 2 activities completed");
    expect(screen.getAllByTestId("plan-warning").map((w) => w.textContent)).toEqual(["Exam is close", "Few minutes left"]);
    expect(screen.getAllByTestId("plan-activity").map((a) => a.getAttribute("data-activity-id"))).toEqual(["act-1", "act-3"]);

    const record = screen.getByTestId("plan-change-record");
    expect(within(record).getByTestId("plan-change-revision")).toHaveTextContent("2");
    expect(within(record).getByTestId("plan-change-added")).toHaveTextContent("Chemistry");
    expect(within(record).getByTestId("plan-change-removed")).toHaveTextContent("Biology");
    expect(within(record).getByTestId("plan-change-completed-minutes")).toHaveTextContent("30");
    expect(within(record).getByTestId("plan-change-remaining-minutes")).toHaveTextContent("120");

    // The form is reset after success.
    expect(screen.getByLabelText(/Remaining minutes/)).toHaveValue("");
    expect(screen.getByLabelText("Re-analyze gaps first")).not.toBeChecked();
  });

  it("shows the server message, keeps the form values and reloads the plan on INVALID_PLAN_REQUEST", async () => {
    let loads = 0;
    const { user, calls } = await renderPlans(
      baseBackend({
        getPlan: () => {
          loads += 1;
          return reply(200, planJson({ revision: loads }));
        },
        updatePlan: () => codedError(400, "INVALID_PLAN_REQUEST", "Exam date is in the past"),
      }),
      "/plans/plan-1",
    );

    await screen.findByTestId("plan-detail-screen");
    expect(screen.getByTestId("plan-revision")).toHaveTextContent("1");

    await user.type(screen.getByLabelText(/Remaining minutes/), "60");
    await user.type(screen.getByLabelText(/Exam date/), "2020-01-01");
    await user.click(screen.getByRole("button", { name: "Re-plan" }));

    expect(await screen.findByTestId("plan-replan-invalid")).toHaveTextContent("Exam date is in the past");
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.getByLabelText(/Remaining minutes/)).toHaveValue("60");
    expect(screen.getByLabelText(/Exam date/)).toHaveValue("2020-01-01");

    // The plan was loaded again; the screen shows what the server returned.
    await waitFor(() => expect(calls("GET", "/api/plans/plan-1")).toHaveLength(2));
    await waitFor(() => expect(screen.getByTestId("plan-revision")).toHaveTextContent("2"));
    expect(screen.getByTestId("plan-status")).toHaveTextContent("active");
  });

  it("shows the status the server returns after a rejected re-plan and hides the controls when it is no longer active", async () => {
    let loads = 0;
    const { user, calls } = await renderPlans(
      baseBackend({
        getPlan: () => {
          loads += 1;
          return reply(200, planJson({ status: loads === 1 ? "active" : "abandoned" }));
        },
        updatePlan: () => codedError(400, "INVALID_PLAN_REQUEST", "Plan is not active"),
      }),
      "/plans/plan-1",
    );

    await screen.findByTestId("plan-detail-screen");
    await user.click(screen.getByRole("button", { name: "Re-plan" }));

    await waitFor(() => expect(screen.getByTestId("plan-status")).toHaveTextContent("abandoned"));
    expect(calls("GET", "/api/plans/plan-1")).toHaveLength(2);
    expect(screen.queryByTestId("plan-replan")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Mark .* complete/ })).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Read-only plans (Req 12.15)
// ---------------------------------------------------------------------------

describe("Plan_View: read-only plan states", () => {
  it("offers the re-plan form and the completion controls while the plan is active", async () => {
    await renderPlans(baseBackend(), "/plans/plan-1");

    await screen.findByTestId("plan-detail-screen");
    expect(screen.getByTestId("plan-replan")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Re-plan" })).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /Mark .* complete/ })).toHaveLength(2);
    expect(screen.queryByTestId("plan-read-only")).not.toBeInTheDocument();
  });

  it.each(["completed", "abandoned"] as const)(
    "hides the re-plan form and all completion controls when the plan is %s",
    async (status) => {
      await renderPlans(baseBackend({ getPlan: () => reply(200, planJson({ status })) }), "/plans/plan-1");

      await screen.findByTestId("plan-detail-screen");
      expect(screen.getByTestId("plan-status")).toHaveTextContent(status);

      // The activities are still listed, including the ones that are not completed.
      expect(screen.getAllByTestId("plan-activity")).toHaveLength(2);
      expect(within(activityItem("act-1")).getByTestId("plan-activity-status")).toHaveTextContent("pending");

      expect(screen.queryByTestId("plan-replan")).not.toBeInTheDocument();
      expect(screen.queryByRole("form", { name: "Re-plan settings" })).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Re-plan" })).not.toBeInTheDocument();
      expect(screen.queryByLabelText("Re-analyze gaps first")).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /Mark .* complete/ })).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Confirm completion" })).not.toBeInTheDocument();
      expect(screen.getByTestId("plan-read-only")).toHaveTextContent(`This plan is ${status}`);
    },
  );
});
