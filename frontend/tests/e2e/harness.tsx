/**
 * Shared harness for the end-to-end integration and accessibility tests (task 25.2).
 *
 * - `FakeApi`: an in-memory backend behind `fetch`. It answers the sign-in, refresh and logout
 *   calls and every list and detail call that a screen makes on load, with fixtures of the right
 *   shape. Calls to paths that nobody registered answer 404 and are recorded in `unhandled`.
 * - `renderApp`: renders the real router (`createAppMemoryRouter` with every real screen from
 *   `createScreenElements`), the real layout and route guard, and a real `SessionManager` wired
 *   to the in-memory API cache the same way `createAppSessionManager` wires it in `App.tsx`.
 * - `installRequestWorkaround`: under jsdom, React Router builds a native `Request` with jsdom's
 *   `AbortSignal`, which Node's `Request` rejects. The workaround drops the signal.
 *
 * This file is not a test file (no `.test` suffix), so Vitest does not run it on its own.
 */
import { configure, render } from "@testing-library/react";
import { RouterProvider } from "react-router-dom";
import { afterAll, afterEach, beforeAll, beforeEach } from "vitest";

import { clearAll, setCacheUser } from "../../src/requests/cache";
import { createAppMemoryRouter } from "../../src/routing/routes";
import { createScreenElements } from "../../src/routing/screenElements";
import { SessionManager } from "../../src/session/SessionManager";
import { SessionProvider } from "../../src/session/SessionProvider";

export const BASE = "http://api.test";

export const STUDENT_ID = "11111111-1111-4111-8111-111111111111";
export const TEACHER_ID = "22222222-2222-4222-8222-222222222222";
export const QUIZ_ID = "33333333-3333-4333-8333-333333333333";
export const ATTEMPT_ID = "44444444-4444-4444-8444-444444444444";
export const PLAN_ID = "55555555-5555-4555-8555-555555555555";
export const SESSION_ID = "66666666-6666-4666-8666-666666666666";
export const CLASS_ID = "77777777-7777-4777-8777-777777777777";
export const T_ALGEBRA = "88888888-8888-4888-8888-888888888888";
export const T_BIOLOGY = "99999999-9999-4999-8999-999999999999";
const Q1 = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa1";
const Q2 = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa2";

export const GOOD_PASSWORD = "correct horse";

export type Role = "student" | "teacher" | "admin";

export function emailFor(role: Role): string {
  return `${role}@example.com`;
}

export function userIdFor(role: Role): string {
  return role === "student" ? STUDENT_ID : TEACHER_ID;
}

// ---------------------------------------------------------------------------
// Responses
// ---------------------------------------------------------------------------

type JsonBody = Record<string, unknown>;

function b64url(value: unknown): string {
  return btoa(JSON.stringify(value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function tokenPair(role: Role): JsonBody {
  const access = `${b64url({ alg: "none", typ: "JWT" })}.${b64url({ sub: userIdFor(role), role })}.sig`;
  return { access_token: access, refresh_token: `refresh-token-${role}`, token_type: "bearer", expires_in: 900 };
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

export interface RecordedCall {
  method: string;
  path: string;
  search: string;
  body: unknown;
  /** Present for multipart requests such as material uploads. */
  formData: FormData | null;
}

export type Responder = (call: RecordedCall) => Response | Promise<Response>;

/** In-memory backend. A route answers every call to its method and path. */
export class FakeApi {
  readonly calls: RecordedCall[] = [];
  readonly unhandled: string[] = [];
  private readonly routes = new Map<string, Responder>();

  constructor() {
    this.on("POST", "/api/auth/login", (call) => {
      const email = String((call.body as { email?: unknown } | undefined)?.email ?? "");
      const role: Role = email.startsWith("teacher") ? "teacher" : email.startsWith("admin") ? "admin" : "student";
      return jsonResponse(tokenPair(role));
    });
    this.on("POST", "/api/auth/logout", () => new Response(null, { status: 204 }));
    this.registerScreenFixtures();
  }

  on(method: string, path: string, responder: Responder | Response | JsonBody): this {
    const fn: Responder =
      typeof responder === "function"
        ? responder
        : responder instanceof Response
          ? () => responder.clone()
          : () => jsonResponse(responder);
    this.routes.set(`${method} ${path}`, fn);
    return this;
  }

  callsTo(method: string, path: string): RecordedCall[] {
    return this.calls.filter((call) => call.method === method && call.path === path);
  }

  callsUnder(prefix: string): RecordedCall[] {
    return this.calls.filter((call) => call.path.startsWith(prefix));
  }

  readonly fetch: typeof fetch = async (input, init) => {
    const url = new URL(String(input));
    const method = (init?.method ?? "GET").toUpperCase();
    const raw = init?.body;
    let body: unknown;
    if (typeof raw === "string") {
      try {
        body = JSON.parse(raw) as unknown;
      } catch {
        body = raw;
      }
    }
    const call: RecordedCall = {
      method,
      path: url.pathname,
      search: url.search,
      body,
      formData: raw instanceof FormData ? raw : null,
    };
    this.calls.push(call);
    const route = this.routes.get(`${method} ${url.pathname}`);
    if (route === undefined) {
      this.unhandled.push(`${method} ${url.pathname}`);
      return jsonResponse({ detail: "unexpected call" }, 404);
    }
    return route(call);
  };

  // -------------------------------------------------------------------------
  // Fixtures: what each screen asks for when it opens
  // -------------------------------------------------------------------------

  private registerScreenFixtures(): void {
    const trend = { direction: "improving", n_points: 2, slope: 1, r_squared: 1 };
    const generatedAt = "2024-05-01T10:00:00Z";
    const filters = { topic_ids: null, since: null, until: null, completed_only: false };

    // Materials: the upload history asks for the status of the user's documents.
    this.on("GET", "/api/materials", { documents: [] });

    // Quiz builder: the topic list is requested when the screen opens.
    this.on("GET", "/api/topics", { topics: [] });

    // Dashboard
    this.on("GET", "/api/dashboard/overview", {
      generated_at: generatedAt,
      filters: {},
      has_data: true,
      performance: { overall_score_pct: 50, total_answered: 20, attempts: 4, overall_change_pct: 3, overall_trend: trend },
      topic_distribution: { total_topics: 2, counts: {}, percentages: {} },
      improvement: { tracked_topics: 2, significant_improvements: 0, significant_declines: 0, most_improved_topic: null, most_declined_topic: null },
      attention: { needs_attention: 1, stagnant: 0 },
      study: { tracking_enabled: true, total_study_minutes: 90 },
    });
    const topicRow = (id: string, name: string, level: string, score: number): JsonBody => ({
      topic_id: id,
      topic_name: name,
      score_pct: score,
      answered: 5,
      level,
      low_confidence: false,
      remaining_gap_pct: 10,
    });
    this.on("GET", "/api/dashboard/topics", {
      generated_at: generatedAt,
      filters: {},
      has_data: true,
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
    });
    this.on("GET", "/api/dashboard/trends", {
      generated_at: generatedAt,
      filters: {},
      has_data: true,
      attempts: 2,
      target_score_pct: 80,
      overall: {
        points: [
          { attempt_id: "a1", at: "2024-04-01T10:00:00Z", score_pct: 40, answered: 5 },
          { attempt_id: "a2", at: "2024-04-08T10:00:00Z", score_pct: 55, answered: 5 },
        ],
        trend,
      },
      topics: [],
      improvement_summary: { tracked_topics: 0, significant_improvements: 0, significant_declines: 0, most_improved_topic: null, most_declined_topic: null },
    });
    this.on("GET", "/api/dashboard/insights", {
      generated_at: generatedAt,
      filters: {},
      has_data: true,
      total: 1,
      counts_by_severity: { high: 1 },
      insights: [{ type: "weak_topic", severity: "high", priority: 1, topic_id: T_ALGEBRA, topic_name: "Algebra", message: "Practise algebra", evidence: {} }],
    });

    // Gap report
    this.on("GET", "/api/gaps/analysis", {
      report: {
        version: 1,
        user_id: STUDENT_ID,
        generated_at: generatedAt,
        filters,
        has_data: true,
        summary: { topics: 1, answers: 12, attempts: 3, weak: 1, medium: 0, strong: 0, insufficient_data: 0, overall_score_pct: 40 },
        weak_topic_ids: [T_ALGEBRA],
        medium_topic_ids: [],
        strong_topic_ids: [],
        insufficient_topic_ids: [],
        topics: [{ topic_id: T_ALGEBRA, topic_name: "Algebra", level: "weak", score_pct: 22.04, explanation: "Needs practice" }],
        cross_topic_patterns: [],
        conceptual_gaps: [],
        recommendations: [
          { id: "r1", title: "Revisit equations", priority: "high", priority_score: 9, description: "Work through linear equations", reason: "Low score", citations: [] },
        ],
        warnings: [],
      },
      cache: { source: "computed", generated_at: generatedAt },
    });
    this.on("GET", "/api/gaps/trends", {
      generated_at: generatedAt,
      filters: {},
      topics: [{ topic_id: T_ALGEBRA, topic_name: "Algebra", level: "weak", score_pct: 22.04, answered: 4 }],
      warnings: [],
    });

    // Quiz player: start (201) and a stored attempt
    const attempt = {
      attempt_id: ATTEMPT_ID,
      quiz_id: QUIZ_ID,
      quiz_title: "Algebra basics",
      status: "in_progress",
      started_at: "2025-01-01T10:00:00Z",
      expires_at: null,
      questions: [
        {
          id: Q1,
          question_type: "multiple_choice",
          difficulty: "easy",
          topic_id: T_ALGEBRA,
          question_text: "What is 2 + 2?",
          options: { A: "3", B: "4" },
          citations: [],
        },
        {
          id: Q2,
          question_type: "short_answer",
          difficulty: "medium",
          topic_id: T_ALGEBRA,
          question_text: "Define a variable.",
          options: null,
          citations: [],
        },
      ],
      answered_question_ids: [],
      progress: { answered: 0, total: 2 },
    };
    this.on("POST", `/api/quizzes/${QUIZ_ID}/attempts`, () => jsonResponse(attempt, 201));
    this.on("GET", `/api/attempts/${ATTEMPT_ID}`, attempt);

    // Revision plans
    const activity = {
      id: "act-1",
      plan_id: PLAN_ID,
      topic_id: T_ALGEBRA,
      topic_name: "Algebra",
      activity_type: "study",
      kind: "study",
      title: "Algebra basics",
      description: "Algebra basics description",
      scheduled_date: "2030-01-10",
      estimated_minutes: 30,
      duration_minutes: null,
      status: "pending",
      completed: false,
      completed_at: null,
      notes: null,
      revision: 1,
      citations: [],
    };
    this.on("GET", "/api/plans", {
      plans: [
        {
          id: PLAN_ID,
          gap_report_id: null,
          status: "active",
          revision: 1,
          total_minutes: 90,
          estimated_completion_date: null,
          created_at: "2030-01-01T09:00:00Z",
          updated_at: "2030-01-01T09:00:00Z",
          exam_date: null,
          topic_count: 2,
          progress: { completed_activities: 1, completed_minutes: 30, remaining_minutes: 60 },
        },
      ],
    });
    this.on("GET", `/api/plans/${PLAN_ID}`, {
      id: PLAN_ID,
      user_id: STUDENT_ID,
      gap_report_id: null,
      status: "active",
      revision: 1,
      total_minutes: 120,
      estimated_completion_date: "2030-01-12",
      created_at: "2030-01-01T09:00:00Z",
      updated_at: "2030-01-01T09:00:00Z",
      plan: {},
      progress: { total: 1, completed: 0, pending: 1 },
      warnings: [],
      changes: null,
      activities: [activity],
    });

    // Assistant
    const session = {
      id: SESSION_ID,
      user_id: STUDENT_ID,
      topic_id: null,
      started_at: "2024-05-01T10:00:00Z",
      ended_at: null,
      is_active: true,
    };
    this.on("GET", "/api/assistant/sessions", { sessions: [session] });
    this.on("GET", `/api/assistant/sessions/${SESSION_ID}/messages`, {
      session_id: SESSION_ID,
      messages: [
        { id: "bbbbbbbb-0000-4000-8000-000000000000", session_id: SESSION_ID, role: "user", content: "What is a limit?", citations: [], timestamp: "2024-05-01T10:01:00Z" },
        {
          id: "bbbbbbbb-0000-4000-8000-000000000001",
          session_id: SESSION_ID,
          role: "assistant",
          content: "A limit is the value a function approaches.",
          citations: [],
          timestamp: "2024-05-01T10:01:30Z",
        },
      ],
    });

    // Teacher: classes
    this.on("GET", "/api/teacher/classes", {
      classes: [
        {
          id: CLASS_ID,
          teacher_id: TEACHER_ID,
          name: "Year 9 Maths",
          description: null,
          student_count: 1,
          created_at: generatedAt,
          updated_at: generatedAt,
        },
      ],
      total: 1,
      limit: 50,
      offset: 0,
    });
    this.on("GET", `/api/teacher/classes/${CLASS_ID}/students`, {
      class_id: CLASS_ID,
      students: [{ student_id: STUDENT_ID, full_name: "Ada Lovelace", email: "ada@example.com", enrolled_at: "2024-05-02T10:00:00Z" }],
      total: 1,
      limit: 50,
      offset: 0,
    });
    const classFilters = { topic_ids: null, since: null, until: null, completed_only: false };
    this.on("GET", `/api/teacher/classes/${CLASS_ID}/analytics`, {
      class_id: CLASS_ID,
      generated_at: generatedAt,
      filters: classFilters,
      has_data: true,
      students_enrolled: 20,
      students_with_data: 12,
      participation_pct: 60,
      overall_score_pct: 55.55,
      overall_level: "medium",
      total_answers: 300,
      topics: [
        {
          topic_key: "algebra",
          topic_name: "Algebra",
          students_with_data: 12,
          suppressed: false,
          answered: 30,
          mean_score_pct: 31.2,
          level: "weak",
          mastery: { weak: 3, medium: 5, strong: 4 },
        },
        {
          topic_key: "history",
          topic_name: "History",
          students_with_data: 2,
          suppressed: true,
          answered: null,
          mean_score_pct: null,
          level: "insufficient_data",
          mastery: null,
        },
      ],
      topic_level_counts: {},
      suppressed_topics: 1,
      privacy: { min_students_for_topic_stats: 5, contains_individual_data: false },
    });
    this.on("GET", `/api/teacher/classes/${CLASS_ID}/weak-topics`, {
      class_id: CLASS_ID,
      generated_at: generatedAt,
      filters: classFilters,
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
    });
    this.on("GET", `/api/teacher/classes/${CLASS_ID}/reports`, {
      class_id: CLASS_ID,
      class_name: "Year 9 Maths",
      generated_at: generatedAt,
      filters: classFilters,
      has_data: true,
      summary: { students_enrolled: 20, students_with_data: 12, topics_analyzed: 4, topics_suppressed: 1, common_weak_topic_count: 1 },
      topic_mastery: [],
      common_weak_topics: [],
      common_misconceptions: [],
      include_flagged: false,
      flagged_students: null,
      privacy: { min_students_for_topic_stats: 5, min_students_per_misconception: 3 },
    });
  }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

export type AppRouter = ReturnType<typeof createAppMemoryRouter>;

export interface RenderOptions {
  /** Sign in through the session manager before the first render. */
  signedInAs?: Role;
}

/**
 * The session manager as `createAppSessionManager` builds it in `App.tsx`: the in-memory API
 * cache is cleared on sign-out and on auth loss, and its current user follows the session.
 */
export function createTestSessionManager(api: FakeApi): SessionManager {
  const manager = new SessionManager({ baseUrl: BASE, fetch: api.fetch, clearCaches: () => clearAll() });
  const syncCacheUser = (): void => {
    const state = manager.getState();
    setCacheUser(state.status === "signedIn" ? state.user.id : null);
  };
  syncCacheUser();
  manager.subscribe(syncCacheUser);
  return manager;
}

export async function renderApp(api: FakeApi, initialEntry: string, options: RenderOptions = {}) {
  const manager = createTestSessionManager(api);
  if (options.signedInAs !== undefined) await manager.login(emailFor(options.signedInAs), GOOD_PASSWORD);
  const router = createAppMemoryRouter([initialEntry], createScreenElements());
  const view = render(
    <SessionProvider manager={manager}>
      <RouterProvider router={router} />
    </SessionProvider>,
  );
  return { ...view, manager, router };
}

export function currentAddress(router: AppRouter): string {
  return `${router.state.location.pathname}${router.state.location.search}`;
}

/** Lets pending promises and effects settle. */
export async function settle(ms = 60): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Registers the setup every test file of this folder needs: a longer async timeout for the full
 * router render, the `Request` workaround for jsdom, and clean storage and cache around each test.
 */
export function installE2eSetup(): void {
  configure({ asyncUtilTimeout: 5000 });

  const NativeRequest = globalThis.Request;
  class SignalFreeRequest extends NativeRequest {
    constructor(input: RequestInfo | URL, init?: RequestInit) {
      if (init?.signal) {
        const { signal: _signal, ...rest } = init;
        void _signal;
        super(input, rest);
      } else {
        super(input, init);
      }
    }
  }

  beforeAll(() => {
    globalThis.Request = SignalFreeRequest as typeof Request;
  });
  afterAll(() => {
    globalThis.Request = NativeRequest;
  });
  beforeEach(() => {
    window.sessionStorage.clear();
    window.localStorage.clear();
    clearAll();
    setCacheUser(null);
  });
  afterEach(() => {
    window.sessionStorage.clear();
    window.localStorage.clear();
    clearAll();
    setCacheUser(null);
  });
}
