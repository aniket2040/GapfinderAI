/**
 * Integration tests for the Dashboard_View (DashboardScreen).
 *
 * The real screen runs inside the real SessionProvider, SessionManager, SDK client, request
 * runner and a MemoryRouter. Only the network (`fetch`) is replaced by a small in-memory backend.
 * The 60 second focus threshold is tested with fake timers that fake only `Date`, so the
 * screen's own clock moves while promises, `waitFor` and user-event keep running normally.
 *
 * Validates: Requirements 14.11, 14.12, 14.13, 14.14
 */
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DashboardScreen, FOCUS_RELOAD_AFTER_MS } from "../../src/screens/dashboard/DashboardScreen";
import { SessionManager } from "../../src/session/SessionManager";
import { SessionProvider } from "../../src/session/SessionProvider";

const BASE = "http://api.test";
const USER_ID = "99999999-9999-4999-8999-999999999999";
const T_ALGEBRA = "11111111-1111-4111-8111-111111111111";
const T_BIOLOGY = "22222222-2222-4222-8222-222222222222";

const PATHS = {
  overview: "/api/dashboard/overview",
  topics: "/api/dashboard/topics",
  trends: "/api/dashboard/trends",
  insights: "/api/dashboard/insights",
} as const;
const ALL_PATHS = Object.values(PATHS);

// ---------------------------------------------------------------------------
// In-memory backend
// ---------------------------------------------------------------------------

type JsonBody = Record<string, unknown>;
type Handler = (url: URL, callNumber: number) => Response | Promise<Response>;

function reply(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function base64Url(value: unknown): string {
  return btoa(JSON.stringify(value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function accessToken(): string {
  return `${base64Url({ alg: "none" })}.${base64Url({ sub: USER_ID, role: "student" })}.sig`;
}

interface Backend {
  overview: Handler;
  topics: Handler;
  trends: Handler;
  insights: Handler;
}

function makeFetch(backend: Backend) {
  const requests: URL[] = [];
  const counters = new Map<string, number>();
  const fetchMock = vi.fn(async (input: RequestInfo | URL): Promise<Response> => {
    const url = new URL(String(input));
    if (url.pathname === "/api/auth/login") {
      return reply(200, { access_token: accessToken(), refresh_token: "refresh-1", token_type: "bearer", expires_in: 900 });
    }
    requests.push(url);
    const number = (counters.get(url.pathname) ?? 0) + 1;
    counters.set(url.pathname, number);
    switch (url.pathname) {
      case PATHS.overview:
        return backend.overview(url, number);
      case PATHS.topics:
        return backend.topics(url, number);
      case PATHS.trends:
        return backend.trends(url, number);
      case PATHS.insights:
        return backend.insights(url, number);
      default:
        return reply(404, { detail: "unexpected request" });
    }
  });
  const calls = (path: string): URL[] => requests.filter((u) => u.pathname === path);
  const total = (): number => requests.length;
  return { fetchMock, calls, total };
}

// ---------------------------------------------------------------------------
// Response builders
// ---------------------------------------------------------------------------

const TREND = { direction: "improving", n_points: 2, slope: 1, r_squared: 1 };

function overviewResponse(opts: { score?: number; hasData?: boolean } = {}): JsonBody {
  return {
    generated_at: "2024-05-01T10:00:00Z",
    filters: {},
    has_data: opts.hasData ?? true,
    performance: {
      overall_score_pct: opts.score ?? 50,
      total_answered: 20,
      attempts: 4,
      overall_change_pct: 3,
      overall_trend: TREND,
    },
    topic_distribution: { total_topics: 2, counts: {}, percentages: {} },
    improvement: {
      tracked_topics: 2,
      significant_improvements: 0,
      significant_declines: 0,
      most_improved_topic: null,
      most_declined_topic: null,
    },
    attention: { needs_attention: 1, stagnant: 0 },
    study: { tracking_enabled: true, total_study_minutes: 90 },
  };
}

function topicRow(id: string, name: string, level: string, score: number): JsonBody {
  return { topic_id: id, topic_name: name, score_pct: score, answered: 5, level, low_confidence: false, remaining_gap_pct: 10 };
}

function topicsResponse(opts: { hasData?: boolean } = {}): JsonBody {
  return {
    generated_at: "2024-05-01T10:00:00Z",
    filters: {},
    has_data: opts.hasData ?? true,
    total_topics: 2,
    total_answered: 10,
    overall_score_pct: 50,
    counts: { weak: 1, medium: 0, strong: 1, insufficient_data: 0 },
    percentages: {},
    levels: {
      weak: [topicRow(T_ALGEBRA, "Algebra", "weak", 22)],
      medium: [],
      strong: [topicRow(T_BIOLOGY, "Biology", "strong", 91)],
      insufficient_data: [],
    },
    remaining_gaps: [],
  };
}

function trendsResponse(opts: { hasData?: boolean } = {}): JsonBody {
  return {
    generated_at: "2024-05-01T10:00:00Z",
    filters: {},
    has_data: opts.hasData ?? true,
    attempts: 2,
    target_score_pct: 80,
    overall: {
      points: [
        { attempt_id: "a1", at: "2024-04-01T10:00:00Z", score_pct: 40, answered: 5 },
        { attempt_id: "a2", at: "2024-04-08T10:00:00Z", score_pct: 55, answered: 5 },
      ],
      trend: TREND,
    },
    topics: [],
    improvement_summary: {
      tracked_topics: 0,
      significant_improvements: 0,
      significant_declines: 0,
      most_improved_topic: null,
      most_declined_topic: null,
    },
  };
}

function insightsResponse(opts: { hasData?: boolean } = {}): JsonBody {
  return {
    generated_at: "2024-05-01T10:00:00Z",
    filters: {},
    has_data: opts.hasData ?? true,
    total: 1,
    counts_by_severity: { high: 1 },
    insights: [{ type: "weak_topic", severity: "high", priority: 1, topic_id: T_ALGEBRA, topic_name: "Algebra", message: "Practise algebra", evidence: {} }],
  };
}

const okBackend = (overrides: Partial<Backend> = {}): Backend => ({
  overview: () => reply(200, overviewResponse()),
  topics: () => reply(200, topicsResponse()),
  trends: () => reply(200, trendsResponse()),
  insights: () => reply(200, insightsResponse()),
  ...overrides,
});

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

async function renderDashboard(backend: Backend) {
  const { fetchMock, calls, total } = makeFetch(backend);
  const manager = new SessionManager({ baseUrl: BASE, fetch: fetchMock as unknown as typeof fetch });
  await manager.login("student@example.com", "Password1!");
  const user = userEvent.setup();
  render(
    <SessionProvider manager={manager}>
      <MemoryRouter initialEntries={["/dashboard"]}>
        <Routes>
          <Route path="/dashboard" element={<DashboardScreen />} />
          <Route path="/materials" element={<h1>Materials page</h1>} />
          <Route path="/quizzes" element={<h1>Quiz builder page</h1>} />
        </Routes>
      </MemoryRouter>
    </SessionProvider>,
  );
  return { user, calls, total };
}

/** Waits until every section shows its data. */
async function waitForFullDashboard(): Promise<void> {
  await screen.findByTestId("dashboard-card-overall-score");
  await screen.findByTestId("dashboard-level-weak");
  await screen.findByTestId("dashboard-insight");
}

/** Lets pending promises settle; used to assert that nothing happened. */
async function settle(): Promise<void> {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 50));
  });
}

function focusWindow(): void {
  fireEvent(window, new Event("focus"));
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
// Section isolation on failure (Req 14.12)
// ---------------------------------------------------------------------------

describe("Dashboard_View: section isolation on failure", () => {
  it("shows the error only in the failed section, keeps the others, and retries only that request", async () => {
    const { user, calls } = await renderDashboard(
      okBackend({
        topics: (_url, n) => (n === 1 ? reply(500, { detail: "Topics exploded" }) : reply(200, topicsResponse())),
      }),
    );

    const topicsSection = await screen.findByTestId("dashboard-topics");
    expect(await within(topicsSection).findByTestId("error-banner")).toHaveAttribute("data-kind", "generic");
    expect(within(topicsSection).queryByTestId("dashboard-level-weak")).not.toBeInTheDocument();

    // The sections whose requests succeeded stay on screen without an error.
    await screen.findByTestId("dashboard-card-overall-score");
    await screen.findByTestId("dashboard-insight");
    await screen.findByTestId("line-chart");
    for (const id of ["dashboard-overview", "dashboard-trends", "dashboard-insights"]) {
      expect(within(screen.getByTestId(id)).queryByTestId("error-banner")).not.toBeInTheDocument();
    }
    expect(screen.getAllByTestId("error-banner")).toHaveLength(1);
    expect(screen.getByTestId("dashboard-card-overall-score")).toHaveTextContent("50.0%");

    for (const path of ALL_PATHS) expect(calls(path)).toHaveLength(1);

    await user.click(within(topicsSection).getByRole("button", { name: "Retry topics needing attention" }));

    expect(await screen.findByTestId("dashboard-level-weak")).toHaveTextContent("Algebra");
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    // Only the failed request was resent.
    expect(calls(PATHS.topics)).toHaveLength(2);
    expect(calls(PATHS.overview)).toHaveLength(1);
    expect(calls(PATHS.trends)).toHaveLength(1);
    expect(calls(PATHS.insights)).toHaveLength(1);
  });

  it("keeps the other sections when several different requests fail and each retries on its own", async () => {
    const { user, calls } = await renderDashboard(
      okBackend({
        overview: (_url, n) => (n === 1 ? reply(500, { detail: "no overview" }) : reply(200, overviewResponse())),
        insights: (_url, n) => (n === 1 ? reply(500, { detail: "no insights" }) : reply(200, insightsResponse())),
      }),
    );

    await screen.findByTestId("dashboard-level-weak");
    const overview = await screen.findByTestId("dashboard-overview");
    const insights = await screen.findByTestId("dashboard-insights");
    await within(overview).findByTestId("error-banner");
    await within(insights).findByTestId("error-banner");
    expect(screen.getAllByTestId("error-banner")).toHaveLength(2);
    expect(screen.getByTestId("dashboard-topics")).toBeInTheDocument();
    expect(screen.getByTestId("dashboard-trends")).toBeInTheDocument();

    await user.click(within(insights).getByRole("button", { name: "Retry insights" }));

    expect(await screen.findByTestId("dashboard-insight")).toHaveTextContent("Practise algebra");
    // The overview error is still shown, and its request was not resent.
    expect(within(screen.getByTestId("dashboard-overview")).getByTestId("error-banner")).toBeInTheDocument();
    expect(calls(PATHS.insights)).toHaveLength(2);
    expect(calls(PATHS.overview)).toHaveLength(1);
  });

  it("applies the same isolation when a filter application fails for one request", async () => {
    const { user, calls } = await renderDashboard(
      okBackend({
        topics: (url) => (url.searchParams.has("since") ? reply(500, { detail: "Filtered topics failed" }) : reply(200, topicsResponse())),
        overview: (url) => reply(200, overviewResponse({ score: url.searchParams.has("since") ? 75 : 50 })),
      }),
    );

    await waitForFullDashboard();

    await user.type(screen.getByLabelText("Start date"), "2024-03-01");
    await user.click(screen.getByRole("button", { name: "Apply filters" }));

    const topicsSection = await screen.findByTestId("dashboard-topics");
    await within(topicsSection).findByTestId("error-banner");
    await waitFor(() => expect(screen.getByTestId("dashboard-card-overall-score")).toHaveTextContent("75.0%"));

    for (const path of ALL_PATHS) {
      expect(calls(path)).toHaveLength(2);
      expect(calls(path)[0].searchParams.has("since")).toBe(false);
      expect(calls(path)[1].searchParams.has("since")).toBe(true);
    }
    expect(screen.getAllByTestId("error-banner")).toHaveLength(1);
    expect(screen.getByTestId("dashboard-insight")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Retry topics needing attention" })).toBeEnabled();
  });
});

// ---------------------------------------------------------------------------
// Focus reload (Req 14.13, 14.14)
// ---------------------------------------------------------------------------

describe("Dashboard_View: focus reload", () => {
  const START = new Date("2024-05-01T10:00:00Z");

  function advance(ms: number): void {
    vi.advanceTimersByTime(ms);
  }

  async function renderWithClock(backend: Backend) {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.setSystemTime(START);
    return renderDashboard(backend);
  }

  it("does nothing on focus until more than 60 seconds have passed, then resends all four requests", async () => {
    expect(FOCUS_RELOAD_AFTER_MS).toBe(60_000);
    const { calls, total } = await renderWithClock(
      okBackend({ overview: (_url, n) => reply(200, overviewResponse({ score: n === 1 ? 50 : 75 })) }),
    );
    await waitForFullDashboard();
    expect(total()).toBe(4);
    expect(screen.getByTestId("dashboard-card-overall-score")).toHaveTextContent("50.0%");

    advance(FOCUS_RELOAD_AFTER_MS - 1_000);
    focusWindow();
    await settle();
    expect(total()).toBe(4);

    // Exactly 60 seconds is not "more than 60 seconds".
    advance(1_000);
    focusWindow();
    await settle();
    expect(total()).toBe(4);

    advance(1);
    focusWindow();
    await waitFor(() => expect(total()).toBe(8));
    for (const path of ALL_PATHS) {
      expect(calls(path)).toHaveLength(2);
      expect(calls(path)[1].search).toBe(calls(path)[0].search);
    }
    await waitFor(() => expect(screen.getByTestId("dashboard-card-overall-score")).toHaveTextContent("75.0%"));
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
  });

  it("measures the threshold from the last successful reload", async () => {
    const { total } = await renderWithClock(okBackend());
    await waitForFullDashboard();

    advance(FOCUS_RELOAD_AFTER_MS + 1);
    focusWindow();
    await waitFor(() => expect(total()).toBe(8));
    await settle();

    // 30 seconds after the successful reload: no new requests.
    advance(30_000);
    focusWindow();
    await settle();
    expect(total()).toBe(8);

    // More than 60 seconds after the reload: reloads again.
    advance(30_001);
    focusWindow();
    await waitFor(() => expect(total()).toBe(12));
  });

  it("also reloads when the page becomes visible again after more than 60 seconds", async () => {
    const { total } = await renderWithClock(okBackend());
    await waitForFullDashboard();

    advance(FOCUS_RELOAD_AFTER_MS + 1);
    act(() => {
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await waitFor(() => expect(total()).toBe(8));
  });

  it("shows no error and keeps the last data when focus reload requests fail", async () => {
    const failFrom = 2;
    const { total } = await renderWithClock(
      okBackend({
        overview: (_url, n) => (n >= failFrom ? reply(500, { detail: "overview down" }) : reply(200, overviewResponse())),
        topics: (_url, n) => (n >= failFrom ? reply(500, { detail: "topics down" }) : reply(200, topicsResponse())),
        trends: (_url, n) => (n >= failFrom ? reply(503, { detail: "trends down" }) : reply(200, trendsResponse())),
        insights: (_url, n) => (n >= failFrom ? Promise.reject(new TypeError("network down")) : reply(200, insightsResponse())),
      }),
    );
    await waitForFullDashboard();

    advance(FOCUS_RELOAD_AFTER_MS + 1);
    focusWindow();
    await waitFor(() => expect(total()).toBe(8));
    await settle();

    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^Retry/ })).not.toBeInTheDocument();
    expect(screen.getByTestId("dashboard-card-overall-score")).toHaveTextContent("50.0%");
    expect(screen.getByTestId("dashboard-level-weak")).toHaveTextContent("Algebra");
    expect(screen.getByTestId("dashboard-trends")).toBeInTheDocument();
    expect(screen.getByTestId("dashboard-insight")).toHaveTextContent("Practise algebra");

    // The last successful load is still the old one, so the next focus tries again.
    focusWindow();
    await waitFor(() => expect(total()).toBe(12));
    await settle();
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.getByTestId("dashboard-card-overall-score")).toHaveTextContent("50.0%");
  });

  it("keeps the sections of failed reload requests while the others show their newer data", async () => {
    const { total } = await renderWithClock(
      okBackend({
        overview: (_url, n) => reply(200, overviewResponse({ score: n === 1 ? 50 : 75 })),
        topics: (_url, n) => (n === 1 ? reply(200, topicsResponse()) : reply(500, { detail: "topics down" })),
      }),
    );
    await waitForFullDashboard();

    advance(FOCUS_RELOAD_AFTER_MS + 1);
    focusWindow();
    await waitFor(() => expect(total()).toBe(8));

    await waitFor(() => expect(screen.getByTestId("dashboard-card-overall-score")).toHaveTextContent("75.0%"));
    await settle();
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.getByTestId("dashboard-level-weak")).toHaveTextContent("Algebra");
  });
});

// ---------------------------------------------------------------------------
// Empty data (Req 14.11)
// ---------------------------------------------------------------------------

describe("Dashboard_View: empty data", () => {
  it("shows the getting-started panel with links to materials and the quiz builder instead of the sections", async () => {
    const { user } = await renderDashboard(
      okBackend({
        overview: () => reply(200, overviewResponse({ hasData: false })),
        topics: () => reply(200, topicsResponse({ hasData: false })),
        trends: () => reply(200, trendsResponse({ hasData: false })),
        insights: () => reply(200, insightsResponse({ hasData: false })),
      }),
    );

    const panel = await screen.findByTestId("dashboard-getting-started");
    expect(within(panel).getAllByRole("link")).toHaveLength(2);
    expect(within(panel).getByRole("list")).toHaveClass("progress-steps");
    expect(within(panel).getByRole("listitem", { current: "step" })).toHaveTextContent("Upload material");
    expect(within(panel).getByRole("link", { name: "Upload material" })).toHaveAttribute("href", "/materials");
    expect(within(panel).getByRole("link", { name: "Upload material" })).toHaveClass("btn--primary");
    expect(within(panel).getByRole("link", { name: "Generate quiz" })).toHaveAttribute("href", "/quizzes");
    expect(within(panel).getByRole("link", { name: "Generate quiz" })).toHaveClass("btn--secondary");

    await waitFor(() => expect(screen.queryByTestId("pending-indicator")).not.toBeInTheDocument());
    expect(screen.queryByTestId("dashboard-card-overall-score")).not.toBeInTheDocument();
    expect(screen.queryByTestId("dashboard-level-weak")).not.toBeInTheDocument();
    expect(screen.queryByTestId("dashboard-insight")).not.toBeInTheDocument();
    expect(screen.queryByTestId("dashboard-no-insights")).not.toBeInTheDocument();
    for (const id of ["dashboard-overview", "dashboard-topics", "dashboard-trends", "dashboard-insights"]) {
      expect(screen.queryByTestId(id)).not.toBeInTheDocument();
    }

    await user.click(within(panel).getByRole("link", { name: "Upload material" }));
    expect(await screen.findByRole("heading", { name: "Materials page" })).toBeInTheDocument();
  });

  it("opens the quiz builder from the getting-started panel", async () => {
    const { user } = await renderDashboard(okBackend({ overview: () => reply(200, overviewResponse({ hasData: false })) }));

    const panel = await screen.findByTestId("dashboard-getting-started");
    await user.click(within(panel).getByRole("link", { name: "Generate quiz" }));
    expect(await screen.findByRole("heading", { name: "Quiz builder page" })).toBeInTheDocument();
  });

  it("replaces the content of every section when only one response has has_data false", async () => {
    await renderDashboard(okBackend({ insights: () => reply(200, insightsResponse({ hasData: false })) }));

    await screen.findByTestId("dashboard-getting-started");
    await waitFor(() => expect(screen.queryByTestId("pending-indicator")).not.toBeInTheDocument());
    expect(screen.queryByTestId("dashboard-card-overall-score")).not.toBeInTheDocument();
    expect(screen.queryByTestId("dashboard-level-weak")).not.toBeInTheDocument();
    expect(screen.queryByTestId("dashboard-trends")).not.toBeInTheDocument();
    expect(screen.queryByTestId("dashboard-insight")).not.toBeInTheDocument();
  });

  it("shows no getting-started panel when every response has data", async () => {
    await renderDashboard(okBackend());

    await waitForFullDashboard();
    expect(screen.queryByTestId("dashboard-getting-started")).not.toBeInTheDocument();
  });
});
