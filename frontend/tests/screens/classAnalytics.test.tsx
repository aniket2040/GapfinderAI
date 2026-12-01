/**
 * Integration tests for the Class_Analytics_View (ClassAnalyticsScreen).
 *
 * The real screen runs inside the real SessionProvider, SessionManager, SDK client, request
 * runner and a MemoryRouter, signed in as a teacher. Only the network (`fetch`) is replaced by a
 * small in-memory backend.
 *
 * Validates: Requirements 16.3, 16.5, 16.6, 16.7, 16.11
 */
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  ClassAnalyticsScreen,
  FLAGGED_NOT_EVALUATED_FALLBACK,
  FLAGGED_PRIVACY_NOTICE,
  NO_FLAGGED_STUDENTS_MESSAGE,
  NOT_ENOUGH_DATA_TEXT,
} from "../../src/screens/teacher/ClassAnalyticsScreen";
import { SessionManager } from "../../src/session/SessionManager";
import { SessionProvider } from "../../src/session/SessionProvider";

const BASE = "http://api.test";
const USER_ID = "99999999-9999-4999-8999-999999999999";
const CLASS_ID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc";

// ---------------------------------------------------------------------------
// In-memory backend
// ---------------------------------------------------------------------------

type JsonBody = Record<string, unknown>;

function reply(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function base64Url(value: unknown): string {
  return btoa(JSON.stringify(value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function accessToken(): string {
  return `${base64Url({ alg: "none" })}.${base64Url({ sub: USER_ID, role: "teacher" })}.sig`;
}

type Handler = (url: URL) => Response | Promise<Response>;

interface Backend {
  analytics: Handler;
  weak: Handler;
  report: Handler;
}

function makeFetch(backend: Backend) {
  const requests: URL[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL): Promise<Response> => {
    const url = new URL(String(input));
    if (url.pathname === "/api/auth/login") {
      return reply(200, { access_token: accessToken(), refresh_token: "refresh-1", token_type: "bearer", expires_in: 900 });
    }
    requests.push(url);
    const base = `/api/teacher/classes/${CLASS_ID}`;
    if (url.pathname === `${base}/analytics`) return backend.analytics(url);
    if (url.pathname === `${base}/weak-topics`) return backend.weak(url);
    if (url.pathname === `${base}/reports`) return backend.report(url);
    return reply(404, { detail: "unexpected request" });
  });
  const calls = (suffix: "analytics" | "weak-topics" | "reports"): URL[] =>
    requests.filter((u) => u.pathname === `/api/teacher/classes/${CLASS_ID}/${suffix}`);
  return { fetchMock, calls };
}

// ---------------------------------------------------------------------------
// Response builders
// ---------------------------------------------------------------------------

const FILTERS = { topic_ids: null, since: null, until: null, completed_only: false };

interface TopicSpec {
  key: string;
  name: string;
  suppressed?: boolean;
  mean?: number | null;
  level?: string;
  withData?: number;
}

function classTopic(t: TopicSpec): JsonBody {
  const suppressed = t.suppressed === true;
  return {
    topic_key: t.key,
    topic_name: t.name,
    students_with_data: t.withData ?? (suppressed ? 2 : 12),
    suppressed,
    answered: suppressed ? null : 30,
    mean_score_pct: suppressed ? null : (t.mean ?? null),
    level: suppressed ? "insufficient_data" : (t.level ?? "medium"),
    mastery: suppressed ? null : { weak: 3, medium: 5, strong: 4 },
  };
}

function analyticsResponse(topics: TopicSpec[], minStudents = 5): JsonBody {
  return {
    class_id: CLASS_ID,
    generated_at: "2024-05-01T10:00:00Z",
    filters: FILTERS,
    has_data: true,
    students_enrolled: 20,
    students_with_data: 12,
    participation_pct: 60,
    overall_score_pct: 55.55,
    overall_level: "medium",
    total_answers: 300,
    topics: topics.map(classTopic),
    topic_level_counts: {},
    suppressed_topics: topics.filter((t) => t.suppressed).length,
    privacy: { min_students_for_topic_stats: minStudents, contains_individual_data: false },
  };
}

const WEAK_RESPONSE: JsonBody = {
  class_id: CLASS_ID,
  generated_at: "2024-05-01T10:00:00Z",
  filters: FILTERS,
  has_data: true,
  students_enrolled: 20,
  students_with_data: 12,
  weak_share_threshold_pct: 40,
  include_misconceptions: true,
  suppressed_topics: 0,
  topics: [
    {
      topic_key: "algebra",
      topic_name: "Algebra",
      students_with_data: 12,
      weak_students: 8,
      weak_share_pct: 66.7,
      class_mean_score_pct: 31.2,
      class_level: "weak",
      severity: "high",
      misconceptions: [{ description: "Sign errors when expanding", students_affected: 6 }],
    },
  ],
  privacy: { min_students_for_topic_stats: 5 },
};

interface FlaggedStudent {
  id: string;
  name: string;
  score: number;
  average: number;
  gap: number;
}

const ANNA: FlaggedStudent = { id: "a1111111-1111-4111-8111-111111111111", name: "Anna Alvarez", score: 28.5, average: 55.5, gap: 27 };
const BEN: FlaggedStudent = { id: "b2222222-2222-4222-8222-222222222222", name: "Ben Brooks", score: 31, average: 55.5, gap: 24.5 };

function flaggedSection(opts: { evaluated: boolean; reason?: string | null; students?: FlaggedStudent[] }): JsonBody {
  return {
    contains_individual_data: true,
    evaluated: opts.evaluated,
    reason: opts.reason ?? null,
    students_enrolled: 20,
    eligible_students: 12,
    class_average_pct: 55.5,
    std_dev_pct: 10,
    min_gap_pct: 20,
    min_std_devs: 1,
    min_answers: 5,
    students: (opts.students ?? []).map((s) => ({
      student_id: s.id,
      full_name: s.name,
      overall_score_pct: s.score,
      class_average_pct: s.average,
      gap_pct: s.gap,
      answered: 10,
      weakest_topics: [],
    })),
  };
}

function reportResponse(url: URL, flagged: JsonBody | null = null): JsonBody {
  const include = url.searchParams.get("include_flagged") === "true";
  return {
    class_id: CLASS_ID,
    class_name: "Year 9 Maths",
    generated_at: "2024-05-01T10:00:00Z",
    filters: FILTERS,
    has_data: true,
    summary: { students_enrolled: 20, students_with_data: 12, topics_analyzed: 4, topics_suppressed: 1, common_weak_topic_count: 1 },
    topic_mastery: [],
    common_weak_topics: [],
    common_misconceptions: [],
    include_flagged: include,
    flagged_students: include ? flagged : null,
    privacy: { min_students_for_topic_stats: 5, min_students_per_misconception: 3 },
  };
}

const MIXED_TOPICS: TopicSpec[] = [
  { key: "history", name: "History", suppressed: true },
  { key: "geometry", name: "Geometry", mean: 80.4, level: "strong" },
  { key: "algebra", name: "Algebra", mean: 31.2, level: "weak" },
  { key: "art", name: "Art", suppressed: true },
  { key: "biology", name: "Biology", mean: 55.1, level: "medium" },
];

const okBackend = (overrides: Partial<Backend> = {}): Backend => ({
  analytics: () => reply(200, analyticsResponse(MIXED_TOPICS)),
  weak: () => reply(200, WEAK_RESPONSE),
  report: (url) => reply(200, reportResponse(url, flaggedSection({ evaluated: true, students: [ANNA, BEN] }))),
  ...overrides,
});

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

async function renderAnalytics(backend: Backend, search = "") {
  const { fetchMock, calls } = makeFetch(backend);
  const manager = new SessionManager({ baseUrl: BASE, fetch: fetchMock as unknown as typeof fetch });
  await manager.login("teacher@example.com", "Password1!");
  const user = userEvent.setup();
  render(
    <SessionProvider manager={manager}>
      <MemoryRouter initialEntries={[`/classes/${CLASS_ID}/analytics${search}`]}>
        <Routes>
          <Route path="/classes/:classId/analytics" element={<ClassAnalyticsScreen />} />
        </Routes>
      </MemoryRouter>
    </SessionProvider>,
  );
  return { user, calls, fetchMock };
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
// Suppressed topics (Req 16.2, 16.3)
// ---------------------------------------------------------------------------

describe("Class_Analytics_View: suppressed topics", () => {
  it("lists suppressed topics last and shows 'Not enough data' with the minimum student count", async () => {
    await renderAnalytics(okBackend());

    const list = await screen.findByTestId("class-topics");
    const items = within(list).getAllByTestId("class-topic");
    expect(items.map((item) => item.querySelector("strong")?.textContent)).toEqual([
      "Algebra",
      "Biology",
      "Geometry",
      "History",
      "Art",
    ]);
    expect(items.map((item) => item.getAttribute("data-suppressed"))).toEqual(["false", "false", "false", "true", "true"]);

    for (const item of items.slice(3)) {
      const note = within(item).getByTestId("class-topic-suppressed");
      expect(note).toHaveTextContent(NOT_ENOUGH_DATA_TEXT);
      expect(note).toHaveTextContent("Minimum students required: 5");
      // Mean score, Level and mastery distribution are replaced, not shown next to the notice.
      expect(within(item).queryByText("Mean score")).not.toBeInTheDocument();
      expect(within(item).queryByText("Level")).not.toBeInTheDocument();
      expect(within(item).queryByTestId("class-topic-mastery")).not.toBeInTheDocument();
    }

    // A non-suppressed topic shows its statistics.
    const algebra = items[0];
    expect(within(algebra).queryByTestId("class-topic-suppressed")).not.toBeInTheDocument();
    expect(algebra).toHaveTextContent("31.2%");
    expect(within(algebra).getByTestId("class-topic-mastery")).toHaveTextContent("Weak: 3, Medium: 5, Strong: 4");
  });

  it("uses the min_students_for_topic_stats value of the response", async () => {
    await renderAnalytics(
      okBackend({ analytics: () => reply(200, analyticsResponse([{ key: "art", name: "Art", suppressed: true }], 8)) }),
    );

    const note = await screen.findByTestId("class-topic-suppressed");
    expect(note).toHaveTextContent("Minimum students required: 8");
  });
});

// ---------------------------------------------------------------------------
// Flagged students opt-in (Req 16.5, 16.6, 16.7)
// ---------------------------------------------------------------------------

describe("Class_Analytics_View: flagged students opt-in", () => {
  it("requests the report with flagged students excluded and shows no names or notice", async () => {
    // The backend (wrongly) returns names even when excluded; the screen must still not show them.
    const { calls } = await renderAnalytics(
      okBackend({
        report: (url) =>
          reply(200, { ...reportResponse(url), flagged_students: flaggedSection({ evaluated: true, students: [ANNA] }) }),
      }),
    );

    await screen.findByTestId("class-report-name");
    expect(calls("reports")).toHaveLength(1);
    expect(calls("reports")[0].searchParams.get("include_flagged")).toBe("false");

    const section = screen.getByTestId("class-flagged");
    expect(within(section).getByRole("button", { name: "Include flagged students" })).toBeEnabled();
    expect(within(section).getByText("Flagged students are not included in this report.")).toBeInTheDocument();
    expect(screen.queryByTestId("class-flagged-notice")).not.toBeInTheDocument();
    expect(screen.queryByTestId("class-flagged-student")).not.toBeInTheDocument();
    expect(screen.queryByText("Anna Alvarez")).not.toBeInTheDocument();
  });

  it("includes flagged students on request and shows the privacy notice before any name", async () => {
    const { user, calls } = await renderAnalytics(okBackend());

    await screen.findByTestId("class-report-name");
    await user.click(screen.getByRole("button", { name: "Include flagged students" }));

    const students = await screen.findAllByTestId("class-flagged-student");
    expect(calls("reports")).toHaveLength(2);
    expect(calls("reports")[1].searchParams.get("include_flagged")).toBe("true");

    const notice = screen.getByTestId("class-flagged-notice");
    expect(notice).toHaveTextContent(FLAGGED_PRIVACY_NOTICE);
    // The notice precedes every student name in the document.
    for (const student of students) {
      expect(notice.compareDocumentPosition(student) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    }

    expect(students).toHaveLength(2);
    expect(students[0]).toHaveTextContent("Anna Alvarez");
    expect(students[0]).toHaveTextContent("28.5%");
    expect(students[0]).toHaveTextContent("55.5%");
    expect(students[0]).toHaveTextContent("27.0%");
    expect(students[1]).toHaveTextContent("Ben Brooks");
    expect(screen.queryByRole("button", { name: "Include flagged students" })).not.toBeInTheDocument();
  });

  it("shows a message when no students met the flagging criteria", async () => {
    const { user } = await renderAnalytics(
      okBackend({ report: (url) => reply(200, reportResponse(url, flaggedSection({ evaluated: true, students: [] }))) }),
    );

    await screen.findByTestId("class-report-name");
    await user.click(screen.getByRole("button", { name: "Include flagged students" }));

    expect(await screen.findByTestId("class-flagged-empty")).toHaveTextContent(NO_FLAGGED_STUDENTS_MESSAGE);
    expect(screen.queryByTestId("class-flagged-student")).not.toBeInTheDocument();
  });

  it("shows the reason and no names when the flagged section was not evaluated", async () => {
    const reason = "Fewer than 5 students have enough answers.";
    const { user } = await renderAnalytics(
      okBackend({
        report: (url) => reply(200, reportResponse(url, flaggedSection({ evaluated: false, reason, students: [ANNA] }))),
      }),
    );

    await screen.findByTestId("class-report-name");
    await user.click(screen.getByRole("button", { name: "Include flagged students" }));

    expect(await screen.findByTestId("class-flagged-reason")).toHaveTextContent(reason);
    expect(screen.getByTestId("class-flagged-notice")).toHaveTextContent(FLAGGED_PRIVACY_NOTICE);
    expect(screen.queryByTestId("class-flagged-student")).not.toBeInTheDocument();
    expect(screen.queryByText("Anna Alvarez")).not.toBeInTheDocument();
  });

  it("falls back to a fixed text when an unevaluated section has no reason", async () => {
    const { user } = await renderAnalytics(
      okBackend({ report: (url) => reply(200, reportResponse(url, flaggedSection({ evaluated: false, reason: "  " }))) }),
    );

    await screen.findByTestId("class-report-name");
    await user.click(screen.getByRole("button", { name: "Include flagged students" }));

    expect(await screen.findByTestId("class-flagged-reason")).toHaveTextContent(FLAGGED_NOT_EVALUATED_FALLBACK);
  });

  it("returns to the excluded report when the Teacher hides flagged students", async () => {
    const { user, calls } = await renderAnalytics(okBackend());

    await screen.findByTestId("class-report-name");
    await user.click(screen.getByRole("button", { name: "Include flagged students" }));
    await screen.findAllByTestId("class-flagged-student");

    await user.click(screen.getByRole("button", { name: "Hide flagged students" }));

    await waitFor(() => expect(calls("reports")).toHaveLength(3));
    expect(calls("reports")[2].searchParams.get("include_flagged")).toBe("false");
    expect(await screen.findByRole("button", { name: "Include flagged students" })).toBeInTheDocument();
    expect(screen.queryByTestId("class-flagged-notice")).not.toBeInTheDocument();
    expect(screen.queryByText("Anna Alvarez")).not.toBeInTheDocument();
  });

  it("returns to the excluded report when other filters are applied", async () => {
    const { user, calls } = await renderAnalytics(okBackend());

    await screen.findByTestId("class-report-name");
    await user.click(screen.getByRole("button", { name: "Include flagged students" }));
    await screen.findAllByTestId("class-flagged-student");

    await user.type(screen.getByLabelText("Start date"), "2024-03-01");
    await user.click(screen.getByRole("button", { name: "Apply filters" }));

    await waitFor(() => expect(calls("reports").some((u) => u.searchParams.has("since"))).toBe(true));
    const filtered = calls("reports").filter((u) => u.searchParams.has("since"));
    expect(filtered.every((u) => u.searchParams.get("include_flagged") === "false")).toBe(true);
    expect(await screen.findByRole("button", { name: "Include flagged students" })).toBeInTheDocument();
    expect(screen.queryByText("Anna Alvarez")).not.toBeInTheDocument();
    expect(screen.queryByTestId("class-flagged-notice")).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Section failure isolation and retry (Req 16.11)
// ---------------------------------------------------------------------------

describe("Class_Analytics_View: section failure isolation", () => {
  it("shows the error in the overview only and retry resends only that request", async () => {
    let analyticsCalls = 0;
    const { user, calls } = await renderAnalytics(
      okBackend({
        analytics: () => {
          analyticsCalls += 1;
          return analyticsCalls === 1 ? reply(500, { detail: "Overview exploded" }) : reply(200, analyticsResponse(MIXED_TOPICS));
        },
      }),
    );

    const overview = screen.getByTestId("class-overview");
    expect(await within(overview).findByTestId("error-banner")).toBeInTheDocument();
    expect(within(overview).queryByTestId("class-topics")).not.toBeInTheDocument();

    // The other sections loaded and show no error.
    expect(await screen.findAllByTestId("class-weak-topic")).toHaveLength(1);
    expect(await screen.findByTestId("class-report-name")).toHaveTextContent("Year 9 Maths");
    expect(within(screen.getByTestId("class-weak-topics")).queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(within(screen.getByTestId("class-report")).queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.getAllByTestId("error-banner")).toHaveLength(1);

    await user.click(within(overview).getByRole("button", { name: "Retry class overview" }));

    expect(await within(overview).findByTestId("class-topics")).toBeInTheDocument();
    expect(within(overview).queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(calls("analytics")).toHaveLength(2);
    expect(calls("analytics")[1].search).toBe(calls("analytics")[0].search);
    expect(calls("weak-topics")).toHaveLength(1);
    expect(calls("reports")).toHaveLength(1);
    // The sections that were loaded stay as they were.
    expect(screen.getAllByTestId("class-weak-topic")).toHaveLength(1);
    expect(screen.getByTestId("class-report-name")).toBeInTheDocument();
  });

  it("shows a 503 in the weak topics section only, with the banner retry control", async () => {
    let weakCalls = 0;
    const { user, calls } = await renderAnalytics(
      okBackend({
        weak: () => {
          weakCalls += 1;
          return weakCalls === 1
            ? reply(503, { detail: { code: "SERVICE_UNAVAILABLE", message: "try later" } })
            : reply(200, WEAK_RESPONSE);
        },
      }),
    );

    const weak = screen.getByTestId("class-weak-topics");
    expect(await within(weak).findByTestId("error-banner")).toBeInTheDocument();
    expect(await screen.findByTestId("class-topics")).toBeInTheDocument();
    expect(await screen.findByTestId("class-report-name")).toBeInTheDocument();
    expect(screen.getAllByTestId("error-banner")).toHaveLength(1);

    await user.click(within(weak).getByRole("button", { name: "Retry" }));

    expect(await within(weak).findByTestId("class-weak-topic")).toBeInTheDocument();
    expect(within(weak).queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(calls("weak-topics")).toHaveLength(2);
    expect(calls("analytics")).toHaveLength(1);
    expect(calls("reports")).toHaveLength(1);
  });

  it("keeps the overview and weak topics when the report fails, and retry repeats the same excluded request", async () => {
    let reportCalls = 0;
    const { user, calls } = await renderAnalytics(
      okBackend({
        report: (url) => {
          reportCalls += 1;
          return reportCalls === 1 ? reply(500, { detail: "Report exploded" }) : reply(200, reportResponse(url));
        },
      }),
    );

    const report = screen.getByTestId("class-report");
    expect(await within(report).findByTestId("error-banner")).toBeInTheDocument();
    expect(await screen.findByTestId("class-topics")).toBeInTheDocument();
    expect(await screen.findAllByTestId("class-weak-topic")).toHaveLength(1);
    expect(screen.getAllByTestId("error-banner")).toHaveLength(1);
    expect(within(report).queryByTestId("class-report-name")).not.toBeInTheDocument();

    await user.click(within(report).getByRole("button", { name: "Retry class report" }));

    expect(await within(report).findByTestId("class-report-name")).toHaveTextContent("Year 9 Maths");
    expect(calls("reports")).toHaveLength(2);
    expect(calls("reports")[1].searchParams.get("include_flagged")).toBe("false");
    expect(calls("analytics")).toHaveLength(1);
    expect(calls("weak-topics")).toHaveLength(1);
  });

  it("isolates simultaneous failures and recovers each section independently", async () => {
    const attempts = { analytics: 0, weak: 0 };
    const { user, calls } = await renderAnalytics(
      okBackend({
        analytics: () => {
          attempts.analytics += 1;
          return attempts.analytics === 1 ? reply(500, { detail: "a" }) : reply(200, analyticsResponse(MIXED_TOPICS));
        },
        weak: () => {
          attempts.weak += 1;
          return attempts.weak === 1 ? reply(500, { detail: "w" }) : reply(200, WEAK_RESPONSE);
        },
      }),
    );

    const overview = screen.getByTestId("class-overview");
    const weak = screen.getByTestId("class-weak-topics");
    expect(await within(overview).findByTestId("error-banner")).toBeInTheDocument();
    expect(await within(weak).findByTestId("error-banner")).toBeInTheDocument();
    expect(await screen.findByTestId("class-report-name")).toBeInTheDocument();

    await user.click(within(weak).getByRole("button", { name: "Retry common weak topics" }));

    expect(await within(weak).findByTestId("class-weak-topic")).toBeInTheDocument();
    // The overview error is still shown until it is retried itself.
    expect(within(overview).getByTestId("error-banner")).toBeInTheDocument();
    expect(calls("analytics")).toHaveLength(1);

    await user.click(within(overview).getByRole("button", { name: "Retry class overview" }));
    expect(await within(overview).findByTestId("class-topics")).toBeInTheDocument();
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(calls("weak-topics")).toHaveLength(2);
    expect(calls("reports")).toHaveLength(1);
  });
});
