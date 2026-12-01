/**
 * Integration tests for the Gap_Report_View (GapReportScreen and TopicDetailPanel).
 *
 * The real screen runs inside the real SessionProvider, SessionManager, SDK client, request
 * runner and a MemoryRouter. Only the network (`fetch`) is replaced by a small in-memory backend.
 *
 * Validates: Requirements 10.3, 10.6, 10.9, 10.11, 10.12, 10.13
 */
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  GAP_ANALYSIS_UNAVAILABLE_MESSAGE,
  TOPICS_NOT_FOUND_MESSAGE,
} from "../../src/screens/gaps/gapRequest";
import { GapReportScreen, NO_DATA_MESSAGE, NO_RECOMMENDATIONS_MESSAGE, STALE_REPORT_NOTICE } from "../../src/screens/gaps/GapReportScreen";
import { SessionManager } from "../../src/session/SessionManager";
import { SessionProvider } from "../../src/session/SessionProvider";

const BASE = "http://api.test";
const USER_ID = "99999999-9999-4999-8999-999999999999";
const T_ALGEBRA = "11111111-1111-4111-8111-111111111111";
const T_BIOLOGY = "22222222-2222-4222-8222-222222222222";
const T_CHEMISTRY = "33333333-3333-4333-8333-333333333333";
const T_DRAMA = "44444444-4444-4444-8444-444444444444";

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

type Handler = (url: URL) => Response | Promise<Response>;

interface Backend {
  analysis: Handler;
  trends: Handler;
  topic: (topicId: string, url: URL) => Response | Promise<Response>;
}

function makeFetch(backend: Backend) {
  const requests: URL[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL): Promise<Response> => {
    const url = new URL(String(input));
    if (url.pathname === "/api/auth/login") {
      return reply(200, { access_token: accessToken(), refresh_token: "refresh-1", token_type: "bearer", expires_in: 900 });
    }
    requests.push(url);
    if (url.pathname === "/api/gaps/analysis") return backend.analysis(url);
    if (url.pathname === "/api/gaps/trends") return backend.trends(url);
    const topicMatch = /^\/api\/gaps\/topics\/(.+)$/.exec(url.pathname);
    if (topicMatch) return backend.topic(decodeURIComponent(topicMatch[1]), url);
    return reply(404, { detail: "unexpected request" });
  });
  const calls = (path: string): URL[] => requests.filter((u) => u.pathname === path);
  return { fetchMock, calls };
}

// ---------------------------------------------------------------------------
// Response builders
// ---------------------------------------------------------------------------

interface TopicSpec {
  id: string;
  name: string | null;
  level: string;
  score: number | null;
  explanation?: string;
}

function topicJson(t: TopicSpec): JsonBody {
  return { topic_id: t.id, topic_name: t.name, level: t.level, score_pct: t.score, explanation: t.explanation ?? "" };
}

function analysisResponse(opts: {
  topics?: TopicSpec[];
  recommendations?: JsonBody[];
  hasData?: boolean;
  source?: string;
  filters?: JsonBody;
  warnings?: string[];
}): JsonBody {
  const topics = opts.topics ?? [];
  return {
    report: {
      version: 1,
      user_id: USER_ID,
      generated_at: "2024-05-01T10:00:00Z",
      filters: opts.filters ?? { topic_ids: null, since: null, until: null, completed_only: false },
      has_data: opts.hasData ?? true,
      summary: {
        topics: topics.length,
        answers: 12,
        attempts: 3,
        weak: topics.filter((t) => t.level === "weak").length,
        medium: topics.filter((t) => t.level === "medium").length,
        strong: topics.filter((t) => t.level === "strong").length,
        insufficient_data: topics.filter((t) => t.level === "insufficient_data").length,
        overall_score_pct: 55.55,
      },
      weak_topic_ids: [],
      medium_topic_ids: [],
      strong_topic_ids: [],
      insufficient_topic_ids: [],
      topics: topics.map(topicJson),
      cross_topic_patterns: [],
      conceptual_gaps: [],
      recommendations: opts.recommendations ?? [],
      warnings: opts.warnings ?? [],
    },
    cache: { source: opts.source ?? "computed", generated_at: "2024-05-01T10:00:00Z" },
  };
}

function trendsResponse(topics: TopicSpec[] = []): JsonBody {
  return {
    generated_at: "2024-05-01T10:00:00Z",
    filters: {},
    topics: topics.map((t) => ({
      topic_id: t.id,
      topic_name: t.name,
      level: t.level,
      score_pct: t.score,
      answered: 4,
    })),
    warnings: [],
  };
}

function topicDetailResponse(topicId: string, name: string): JsonBody {
  return {
    topic_id: topicId,
    topic: { topic_id: topicId, topic_name: name, level: "weak", score_pct: 20, misconceptions: [] },
    recommendations: [],
    cross_topic_patterns: [],
    conceptual_gaps: [],
    warnings: [],
    cache: { source: "computed" },
  };
}

function rec(id: string, title: string, priorityScore: number, priority = "medium"): JsonBody {
  return { id, title, priority, priority_score: priorityScore, description: `${title} description`, reason: `${title} reason`, citations: [] };
}

const MIXED_TOPICS: TopicSpec[] = [
  { id: T_DRAMA, name: "Drama", level: "insufficient_data", score: null },
  { id: T_CHEMISTRY, name: "Chemistry", level: "strong", score: 91.26, explanation: "Solid grasp" },
  { id: T_ALGEBRA, name: "Algebra", level: "weak", score: 22.04, explanation: "Needs practice" },
  { id: T_BIOLOGY, name: "Biology", level: "medium", score: 58, explanation: "Getting there" },
];

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function LocationProbe() {
  const location = useLocation();
  return <output data-testid="location">{location.search}</output>;
}

async function renderGapReport(backend: Backend, address = "/gaps") {
  const { fetchMock, calls } = makeFetch(backend);
  const manager = new SessionManager({ baseUrl: BASE, fetch: fetchMock as unknown as typeof fetch });
  await manager.login("student@example.com", "Password1!");
  const user = userEvent.setup();
  render(
    <SessionProvider manager={manager}>
      <MemoryRouter initialEntries={[address]}>
        <Routes>
          <Route
            path="/gaps"
            element={
              <>
                <GapReportScreen />
                <LocationProbe />
              </>
            }
          />
          <Route path="/quizzes" element={<h1>Quiz builder page</h1>} />
        </Routes>
      </MemoryRouter>
    </SessionProvider>,
  );
  return { user, calls, fetchMock };
}

function locationSearch(): URLSearchParams {
  return new URLSearchParams(screen.getByTestId("location").textContent ?? "");
}

beforeEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
});

afterEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
});

const okBackend = (overrides: Partial<Backend> = {}): Backend => ({
  analysis: () => reply(200, analysisResponse({ topics: MIXED_TOPICS })),
  trends: () => reply(200, trendsResponse(MIXED_TOPICS)),
  topic: (id) => reply(200, topicDetailResponse(id, "Detail name")),
  ...overrides,
});

// ---------------------------------------------------------------------------
// Grouping and ordering (Req 10.3, 10.4, 10.9)
// ---------------------------------------------------------------------------

describe("Gap_Report_View: grouping and ordering", () => {
  it("sends analysis and trends without refresh and groups topics weak, medium, strong, insufficient data", async () => {
    const { calls } = await renderGapReport(okBackend());

    const groups = await screen.findByTestId("gap-topic-groups");
    const headings = within(groups)
      .getAllByRole("heading", { level: 2 })
      .map((h) => h.textContent);
    expect(headings).toEqual(["Weak 1", "Medium 1", "Strong 1", "Insufficient data 1"]);

    await waitFor(() => expect(calls("/api/gaps/trends")).toHaveLength(1));
    expect(calls("/api/gaps/analysis")).toHaveLength(1);
    expect(calls("/api/gaps/analysis")[0].searchParams.has("refresh")).toBe(false);
    expect(calls("/api/gaps/trends")[0].searchParams.has("refresh")).toBe(false);

    const weak = within(screen.getByTestId("gap-group-weak"));
    expect(weak.getByText("Algebra")).toBeInTheDocument();
    expect(weak.getByText(/22\.0%/)).toBeInTheDocument();
    expect(weak.getByText("Needs practice")).toBeInTheDocument();
    expect(within(screen.getByTestId("gap-group-strong")).getByText(/91\.3%/)).toBeInTheDocument();
    expect(within(screen.getByTestId("gap-group-insufficient_data")).getByText(/No score yet/)).toBeInTheDocument();
  });

  it("omits groups that contain no topics and counts the topics of a group", async () => {
    const topics: TopicSpec[] = [
      { id: T_ALGEBRA, name: "Algebra", level: "weak", score: 10 },
      { id: T_BIOLOGY, name: "Biology", level: "weak", score: 15 },
      { id: T_CHEMISTRY, name: "Chemistry", level: "strong", score: 95 },
    ];
    await renderGapReport(okBackend({ analysis: () => reply(200, analysisResponse({ topics })) }));

    const groups = await screen.findByTestId("gap-topic-groups");
    const headings = within(groups)
      .getAllByRole("heading", { level: 2 })
      .map((h) => h.textContent);
    expect(headings).toEqual(["Weak 2", "Strong 1"]);
    expect(screen.queryByTestId("gap-group-medium")).not.toBeInTheDocument();
    expect(screen.queryByTestId("gap-group-insufficient_data")).not.toBeInTheDocument();
  });

  it("lists recommendations in descending priority_score order, or says there are none", async () => {
    const recommendations = [rec("a", "Low one", 10, "low"), rec("b", "Top one", 90, "high"), rec("c", "Middle one", 50)];
    await renderGapReport(okBackend({ analysis: () => reply(200, analysisResponse({ topics: MIXED_TOPICS, recommendations })) }));

    await screen.findByTestId("gap-recommendations");
    const titles = within(screen.getByTestId("gap-recommendations"))
      .getAllByTestId("gap-recommendation")
      .map((item) => within(item).getByText(/one$/).textContent);
    expect(titles).toEqual(["Top one", "Middle one", "Low one"]);
  });

  it("shows 'No recommendations' when the recommendation list is empty", async () => {
    await renderGapReport(okBackend());
    expect(await screen.findByTestId("gap-no-recommendations")).toHaveTextContent(NO_RECOMMENDATIONS_MESSAGE);
  });

  it("hides topic groups and recommendations when has_data is false and links to the quiz builder", async () => {
    const { user } = await renderGapReport(
      okBackend({ analysis: () => reply(200, analysisResponse({ hasData: false, topics: MIXED_TOPICS, recommendations: [rec("a", "Hidden", 5)] })) }),
    );

    const noData = await screen.findByTestId("gap-no-data");
    expect(noData).toHaveTextContent(NO_DATA_MESSAGE);
    expect(screen.queryByTestId("gap-topic-groups")).not.toBeInTheDocument();
    expect(screen.queryByTestId("gap-recommendations")).not.toBeInTheDocument();

    await user.click(within(noData).getByRole("link", { name: "Build a quiz" }));
    expect(await screen.findByRole("heading", { name: "Quiz builder page" })).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Recompute (Req 10.6, 10.11)
// ---------------------------------------------------------------------------

describe("Gap_Report_View: recompute", () => {
  it("sends refresh=true, disables Recompute until the response arrives and replaces the report", async () => {
    let release: (response: Response) => void = () => undefined;
    const pending = new Promise<Response>((resolve) => {
      release = resolve;
    });
    const second: TopicSpec[] = [{ id: T_DRAMA, name: "Drama", level: "medium", score: 61.5 }];
    const { user, calls } = await renderGapReport(
      okBackend({
        analysis: (url) => (url.searchParams.get("refresh") === "true" ? pending : reply(200, analysisResponse({ topics: MIXED_TOPICS, source: "cache" }))),
      }),
    );

    await screen.findByTestId("gap-topic-groups");
    expect(screen.getByTestId("gap-cache-source")).toHaveTextContent("From stored report");
    const button = screen.getByRole("button", { name: "Recompute" });
    expect(button).toBeEnabled();

    await user.click(button);

    await waitFor(() => expect(calls("/api/gaps/analysis")).toHaveLength(2));
    expect(calls("/api/gaps/analysis")[1].searchParams.get("refresh")).toBe("true");
    expect(screen.getByRole("button", { name: "Recompute" })).toBeDisabled();
    // The previous report stays visible while the request runs.
    expect(screen.getByTestId("gap-group-weak")).toBeInTheDocument();

    release(reply(200, analysisResponse({ topics: second, source: "computed" })));

    await waitFor(() => expect(screen.getByRole("button", { name: "Recompute" })).toBeEnabled());
    expect(screen.queryByTestId("gap-group-weak")).not.toBeInTheDocument();
    expect(within(screen.getByTestId("gap-group-medium")).getByText("Drama")).toBeInTheDocument();
    expect(screen.getByTestId("gap-cache-source")).toHaveTextContent("Computed now");
  });

  it("keeps the previous report and filters and shows the error when Recompute fails", async () => {
    const { user } = await renderGapReport(
      okBackend({
        analysis: (url) =>
          url.searchParams.get("refresh") === "true"
            ? reply(500, { detail: "Recompute exploded" })
            : reply(200, analysisResponse({ topics: MIXED_TOPICS, filters: { topic_ids: [T_ALGEBRA], completed_only: false } })),
      }),
      `/gaps?topic_ids=${T_ALGEBRA}`,
    );

    await screen.findByTestId("gap-topic-groups");
    expect(screen.getByTestId("gap-report-filters")).toHaveTextContent("1 topic selected");

    await user.click(screen.getByRole("button", { name: "Recompute" }));

    const failure = await screen.findByTestId("error-banner");
    expect(failure).toHaveAttribute("data-kind", "generic");

    // Report, filters and grouping remain.
    expect(screen.getByTestId("gap-topic-groups")).toBeInTheDocument();
    expect(within(screen.getByTestId("gap-group-weak")).getByText("Algebra")).toBeInTheDocument();
    expect(screen.getByTestId("gap-report-filters")).toHaveTextContent("1 topic selected");
    expect(screen.queryByTestId("gap-stale-notice")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Recompute" })).toBeEnabled();
  });

  it("keeps the previous report with a notice when a request for new filters fails", async () => {
    const { user, calls } = await renderGapReport(
      okBackend({
        analysis: (url) =>
          url.searchParams.has("since")
            ? reply(500, { detail: "Filter request failed" })
            : reply(200, analysisResponse({ topics: MIXED_TOPICS })),
      }),
    );

    await screen.findByTestId("gap-topic-groups");
    expect(screen.getByTestId("gap-report-filters")).toHaveTextContent(/^Report filters: All topics$/);

    const start = screen.getByLabelText("Start date");
    await user.type(start, "2024-03-01");
    await user.click(screen.getByRole("button", { name: "Apply filters" }));

    await waitFor(() => expect(calls("/api/gaps/analysis")).toHaveLength(2));
    expect(calls("/api/gaps/analysis")[1].searchParams.has("since")).toBe(true);
    expect(await screen.findByTestId("error-banner")).toBeInTheDocument();
    expect(await screen.findByTestId("gap-stale-notice")).toHaveTextContent(STALE_REPORT_NOTICE);
    expect(screen.getByTestId("gap-topic-groups")).toBeInTheDocument();
    expect(screen.getByTestId("gap-report-filters")).toHaveTextContent(/^Report filters: All topics$/);
  });
});

// ---------------------------------------------------------------------------
// Error code branches (Req 10.12, 10.13)
// ---------------------------------------------------------------------------

describe("Gap_Report_View: TOPICS_NOT_FOUND", () => {
  it("states that topics do not exist and clears the topic selection from the address", async () => {
    const { user, calls } = await renderGapReport(
      okBackend({
        analysis: (url) =>
          url.searchParams.has("topic_ids")
            ? codedError(404, "TOPICS_NOT_FOUND", "unknown topics")
            : reply(200, analysisResponse({ topics: MIXED_TOPICS })),
        trends: (url) =>
          url.searchParams.has("topic_ids")
            ? codedError(404, "TOPICS_NOT_FOUND", "unknown topics")
            : reply(200, trendsResponse(MIXED_TOPICS)),
      }),
      `/gaps?topic_ids=${T_ALGEBRA}&since=2024-01-01`,
    );

    const failure = await screen.findByTestId("gap-analysis-topics-not-found");
    expect(failure).toHaveTextContent(TOPICS_NOT_FOUND_MESSAGE);
    expect(await screen.findByTestId("gap-trends-topics-not-found")).toHaveTextContent(TOPICS_NOT_FOUND_MESSAGE);
    // No generic error banner and no report yet.
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.queryByTestId("gap-analysis")).not.toBeInTheDocument();

    await user.click(within(failure).getByRole("button", { name: "Clear topic selection" }));

    await waitFor(() => expect(locationSearch().has("topic_ids")).toBe(false));
    expect(locationSearch().get("since")).toBe("2024-01-01");

    // The requests are sent again for the new filters and succeed.
    expect(await screen.findByTestId("gap-topic-groups")).toBeInTheDocument();
    const last = calls("/api/gaps/analysis").at(-1) as URL;
    expect(last.searchParams.has("topic_ids")).toBe(false);
    expect(screen.queryByTestId("gap-analysis-topics-not-found")).not.toBeInTheDocument();
    expect(screen.queryByTestId("gap-trends-topics-not-found")).not.toBeInTheDocument();
  });

  it("offers the clear control for a failed topic detail request", async () => {
    const { user } = await renderGapReport(
      okBackend({ topic: () => codedError(404, "TOPICS_NOT_FOUND", "unknown topic") }),
      `/gaps?topic_ids=${T_BIOLOGY}`,
    );

    await screen.findByTestId("gap-topic-groups");
    await user.click(screen.getAllByRole("button", { name: "Show details for Algebra" })[0]);

    const failure = await screen.findByTestId("topic-detail-topics-not-found");
    expect(failure).toHaveTextContent(TOPICS_NOT_FOUND_MESSAGE);
    expect(within(screen.getByTestId("topic-detail")).queryByTestId("error-banner")).not.toBeInTheDocument();

    await user.click(within(failure).getByRole("button", { name: "Clear topic selection" }));
    await waitFor(() => expect(locationSearch().has("topic_ids")).toBe(false));
  });
});

describe("Gap_Report_View: GAP_ANALYSIS_UNAVAILABLE", () => {
  it("states that analysis is unavailable and Retry repeats the request with the same parameters", async () => {
    let analysisCalls = 0;
    const { user, calls } = await renderGapReport(
      okBackend({
        analysis: () => {
          analysisCalls += 1;
          return analysisCalls === 1
            ? codedError(503, "GAP_ANALYSIS_UNAVAILABLE", "try later")
            : reply(200, analysisResponse({ topics: MIXED_TOPICS }));
        },
      }),
      `/gaps?topic_ids=${T_ALGEBRA}&completed_only=true`,
    );

    const failure = await screen.findByTestId("gap-analysis-unavailable");
    expect(failure).toHaveTextContent(GAP_ANALYSIS_UNAVAILABLE_MESSAGE);
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.queryByTestId("gap-analysis")).not.toBeInTheDocument();

    await user.click(within(failure).getByRole("button", { name: "Retry" }));

    expect(await screen.findByTestId("gap-topic-groups")).toBeInTheDocument();
    expect(screen.queryByTestId("gap-analysis-unavailable")).not.toBeInTheDocument();
    const [first, second] = calls("/api/gaps/analysis");
    expect(calls("/api/gaps/analysis")).toHaveLength(2);
    expect(second.search).toBe(first.search);
    expect(second.searchParams.get("topic_ids")).toBe(T_ALGEBRA);
    expect(second.searchParams.get("completed_only")).toBe("true");
    expect(second.searchParams.has("refresh")).toBe(false);
  });

  it("keeps the previous report when Recompute is unavailable and Retry repeats refresh=true", async () => {
    let recomputeCalls = 0;
    const { user, calls } = await renderGapReport(
      okBackend({
        analysis: (url) => {
          if (url.searchParams.get("refresh") !== "true") return reply(200, analysisResponse({ topics: MIXED_TOPICS, source: "cache" }));
          recomputeCalls += 1;
          return recomputeCalls === 1
            ? codedError(503, "GAP_ANALYSIS_UNAVAILABLE", "try later")
            : reply(200, analysisResponse({ topics: MIXED_TOPICS, source: "computed" }));
        },
      }),
    );

    await screen.findByTestId("gap-topic-groups");
    await user.click(screen.getByRole("button", { name: "Recompute" }));

    const failure = await screen.findByTestId("gap-recompute-unavailable");
    expect(failure).toHaveTextContent(GAP_ANALYSIS_UNAVAILABLE_MESSAGE);
    expect(screen.getByTestId("gap-topic-groups")).toBeInTheDocument();
    expect(screen.getByTestId("gap-cache-source")).toHaveTextContent("From stored report");

    await user.click(within(failure).getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(screen.getByTestId("gap-cache-source")).toHaveTextContent("Computed now"));
    const refreshCalls = calls("/api/gaps/analysis").filter((u) => u.searchParams.get("refresh") === "true");
    expect(refreshCalls).toHaveLength(2);
    expect(refreshCalls[1].search).toBe(refreshCalls[0].search);
    expect(screen.queryByTestId("gap-recompute-unavailable")).not.toBeInTheDocument();
  });

  it("offers Retry for the gap trends request and repeats it", async () => {
    let trendCalls = 0;
    const { user, calls } = await renderGapReport(
      okBackend({
        trends: () => {
          trendCalls += 1;
          return trendCalls === 1
            ? codedError(503, "GAP_ANALYSIS_UNAVAILABLE", "try later")
            : reply(200, trendsResponse(MIXED_TOPICS));
        },
      }),
    );

    const failure = await screen.findByTestId("gap-trends-unavailable");
    expect(failure).toHaveTextContent(GAP_ANALYSIS_UNAVAILABLE_MESSAGE);
    // The analysis part is not affected.
    expect(await screen.findByTestId("gap-topic-groups")).toBeInTheDocument();

    await user.click(within(failure).getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(screen.getAllByTestId("gap-trend-row")).toHaveLength(MIXED_TOPICS.length));
    expect(calls("/api/gaps/trends")).toHaveLength(2);
    expect(calls("/api/gaps/trends")[1].search).toBe(calls("/api/gaps/trends")[0].search);
  });

  it("offers Retry for the topic detail request and repeats it", async () => {
    let detailCalls = 0;
    const { user, calls } = await renderGapReport(
      okBackend({
        topic: (id) => {
          detailCalls += 1;
          return detailCalls === 1
            ? codedError(503, "GAP_ANALYSIS_UNAVAILABLE", "try later")
            : reply(200, topicDetailResponse(id, "Algebra"));
        },
      }),
    );

    await screen.findByTestId("gap-topic-groups");
    await user.click(screen.getAllByRole("button", { name: "Show details for Algebra" })[0]);

    const failure = await screen.findByTestId("topic-detail-unavailable");
    expect(failure).toHaveTextContent(GAP_ANALYSIS_UNAVAILABLE_MESSAGE);

    await user.click(within(failure).getByRole("button", { name: "Retry" }));

    const detail = screen.getByTestId("topic-detail");
    expect(await within(detail).findByTestId("topic-detail-misconceptions")).toBeInTheDocument();
    expect(within(detail).getAllByText("None found")).toHaveLength(4);
    const detailRequests = calls(`/api/gaps/topics/${T_ALGEBRA}`);
    expect(detailRequests).toHaveLength(2);
    expect(detailRequests[1].search).toBe(detailRequests[0].search);
  });
});
