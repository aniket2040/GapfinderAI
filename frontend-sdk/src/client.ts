import type {
  ActivityCompleteRequest,
  ActivityCompletionResponse,
  AnswerSubmitRequest,
  AnswerSubmitResponse,
  AssistantAnswer,
  AssistantSession,
  Attempt,
  AuthTokens,
  ClassAnalytics,
  ClassInfo,
  ClassListResponse,
  ClassReport,
  ClassReportParams,
  ClassWeakTopics,
  ClassWeakTopicsParams,
  CreateClassRequest,
  DashboardInsights,
  DashboardOverview,
  DashboardTopics,
  DashboardTrends,
  DocumentListResponse,
  DocumentUploadResponse,
  EnrollRequest,
  EnrollResponse,
  GapAnalysisParams,
  GapAnalysisResponse,
  GapFilters,
  GapTrendsResponse,
  HealthResponse,
  ListSessionsParams,
  LoginRequest,
  MessageListResponse,
  MessageRequest,
  PageParams,
  Plan,
  PlanGenerateRequest,
  PlanListResponse,
  PlanStatus,
  PlanUpdateRequest,
  QuizGenerateRequest,
  QuizGenerateResponse,
  RegisterRequest,
  SessionListResponse,
  SessionStartRequest,
  StartAttemptResult,
  StudentListResponse,
  TaskCancelResponse,
  TaskStatus,
  TokenResponse,
  TopicGapResponse,
  TopicListResponse,

  UploadMaterialRequest,
  User,
} from "./types";

/** `ApiError.code` of a failed network call (no HTTP response). */
export const NETWORK_ERROR_CODE = "NETWORK_ERROR";
/** `ApiError.code` of a call aborted because `timeoutMs` elapsed (no HTTP response). */
export const REQUEST_TIMEOUT_CODE = "REQUEST_TIMEOUT";

export interface ApiErrorInit {
  status: number;
  message: string;
  code?: string;
  detail?: unknown;
  retryAfterSeconds?: number;
  fieldErrors?: Record<string, string[]>;
}

/**
 * Error thrown for every failed call.
 *
 * - `status` is the HTTP status, or 0 when no response arrived (network failure or timeout).
 * - `code` is the domain code (`ATTEMPT_NOT_FOUND`, ...). A network failure uses
 *   `NETWORK_ERROR_CODE`, a `timeoutMs` abort uses `REQUEST_TIMEOUT_CODE`.
 * - `detail` is the raw `detail` value of the response body.
 * - `retryAfterSeconds` is the integer `Retry-After` header, when the browser can read it.
 * - `fieldErrors` is set for 422 schema validation errors. Keys are the dotted error
 *   location (`body.title`), values are the messages for that location.
 */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string | undefined;
  readonly detail: unknown;
  readonly retryAfterSeconds: number | undefined;
  readonly fieldErrors: Record<string, string[]> | undefined;

  constructor(init: ApiErrorInit) {
    super(init.message);
    this.name = "ApiError";
    this.status = init.status;
    this.code = init.code;
    this.detail = init.detail;
    this.retryAfterSeconds = init.retryAfterSeconds;
    this.fieldErrors = init.fieldErrors;
    Object.setPrototypeOf(this, new.target.prototype);
  }

  /** True when the call was aborted by the per-call `timeoutMs`. */
  get isTimeout(): boolean {
    return this.status === 0 && this.code === REQUEST_TIMEOUT_CODE;
  }
}

/** Per-call options accepted by every client method. */
export interface RequestOptions {
  /** Caller cancellation. An aborted call rejects with the platform `AbortError`, not an `ApiError`. */
  signal?: AbortSignal;
  /**
   * Abort the call after this many milliseconds and reject with an `ApiError`
   * (`status` 0, `code` `REQUEST_TIMEOUT_CODE`). Omitted, zero, negative or non-finite
   * values mean no timeout.
   */
  timeoutMs?: number;
}

export interface GapFinderClientOptions {
  /** Backend origin, e.g. `http://localhost:8000`. A trailing slash is ignored. */
  baseUrl: string;
  /**
   * Tokens to restore a session. To restore from a stored refresh token alone, pass an
   * empty `accessToken`; the client then sends no `Authorization` header until `refresh()`.
   */
  tokens?: AuthTokens | null;
  /** Called after every token change (login, refresh, logout, auth lost, `setTokens`). */
  onTokensChanged?: (tokens: AuthTokens | null) => void;
  /** Called once when the session is lost because a refresh was rejected with 401. */
  onAuthLost?: () => void;
  /** Custom `fetch`. Defaults to the global `fetch`. */
  fetch?: typeof fetch;
}

type QueryValue = string | number | boolean | null | undefined | ReadonlyArray<string>;
type Query = Record<string, QueryValue>;

interface SendInit {
  query?: Query;
  /** JSON body. Omit for no body. */
  json?: unknown;
  form?: FormData;
}

interface RawResponse {
  status: number;
  headers: Headers;
  /** Parsed JSON body, raw text for non-JSON bodies, `undefined` for an empty body. */
  body: unknown;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isSuccess(status: number): boolean {
  return status >= 200 && status < 300;
}

function parseRetryAfter(headers: Headers): number | undefined {
  const raw = headers.get("Retry-After");
  if (raw === null || !/^\d+$/.test(raw.trim())) return undefined;
  return Number.parseInt(raw.trim(), 10);
}

/** Builds an `ApiError` from a non-2xx response, normalising the three body shapes. */
function toApiError(res: RawResponse): ApiError {
  const retryAfterSeconds = parseRetryAfter(res.headers);
  const detail: unknown = isRecord(res.body) && "detail" in res.body ? res.body["detail"] : res.body;
  const fallback = `Request failed with status ${res.status}`;

  if (typeof detail === "string") {
    return new ApiError({
      status: res.status,
      message: detail.length > 0 ? detail : fallback,
      detail,
      ...(retryAfterSeconds !== undefined ? { retryAfterSeconds } : {}),
    });
  }

  if (Array.isArray(detail)) {
    const fieldErrors: Record<string, string[]> = {};
    for (const item of detail) {
      if (!isRecord(item)) continue;
      const loc = Array.isArray(item["loc"]) ? (item["loc"] as unknown[]).map(String).join(".") : "";
      const msg = typeof item["msg"] === "string" ? item["msg"] : "Invalid value";
      (fieldErrors[loc] ??= []).push(msg);
    }
    return new ApiError({
      status: res.status,
      message: "Request validation failed",
      detail,
      fieldErrors,
      ...(retryAfterSeconds !== undefined ? { retryAfterSeconds } : {}),
    });
  }

  if (isRecord(detail)) {
    const code = typeof detail["code"] === "string" ? detail["code"] : undefined;
    const message = typeof detail["message"] === "string" && detail["message"].length > 0 ? detail["message"] : fallback;
    return new ApiError({
      status: res.status,
      message,
      detail,
      ...(code !== undefined ? { code } : {}),
      ...(retryAfterSeconds !== undefined ? { retryAfterSeconds } : {}),
    });
  }

  return new ApiError({
    status: res.status,
    message: fallback,
    detail,
    ...(retryAfterSeconds !== undefined ? { retryAfterSeconds } : {}),
  });
}

function buildQueryString(query: Query | undefined): string {
  if (!query) return "";
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null) continue;
    if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
      params.append(key, String(value));
    } else {
      for (const item of value) params.append(key, item);
    }
  }
  const text = params.toString();
  return text === "" ? "" : `?${text}`;
}

function filterQuery(filters: GapFilters | undefined): Query {
  return {
    topic_ids: filters?.topic_ids,
    since: filters?.since,
    until: filters?.until,
    completed_only: filters?.completed_only,
  };
}

function seg(value: string): string {
  return encodeURIComponent(value);
}

export class GapFinderClient {
  private readonly baseUrl: string;
  private readonly fetchImpl: typeof fetch | undefined;
  private readonly onTokensChanged: ((tokens: AuthTokens | null) => void) | undefined;
  private readonly onAuthLost: (() => void) | undefined;
  private tokens: AuthTokens | null;
  private refreshInFlight: Promise<TokenResponse> | null = null;

  constructor(options: GapFinderClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, "");
    this.fetchImpl = options.fetch;
    this.onTokensChanged = options.onTokensChanged;
    this.onAuthLost = options.onAuthLost;
    this.tokens = options.tokens ?? null;
  }

  // -------------------------------------------------------------------------
  // Token handling
  // -------------------------------------------------------------------------

  /** The tokens currently held, or `null` when signed out. */
  getTokens(): AuthTokens | null {
    return this.tokens;
  }

  /** Replaces the held tokens and notifies `onTokensChanged`. */
  setTokens(tokens: AuthTokens | null): void {
    this.tokens = tokens;
    this.onTokensChanged?.(tokens);
  }

  /** Drops the held tokens and notifies `onTokensChanged`. */
  clearTokens(): void {
    this.setTokens(null);
  }

  private storePair(pair: TokenResponse): void {
    this.setTokens({ accessToken: pair.access_token, refreshToken: pair.refresh_token });
  }

  /**
   * Exchanges the held refresh token for a new token pair and stores it.
   *
   * Concurrent callers, including the automatic refresh after a 401, share one network
   * call. Throws `ApiError` on failure: 401 from the server means the session is lost
   * (tokens are cleared and `onAuthLost` runs once); network failures, timeouts, 429 and
   * 5xx keep the tokens so the call can be retried. `options` apply to the network call
   * started by the first caller.
   */
  refresh(options?: RequestOptions): Promise<TokenResponse> {
    if (this.refreshInFlight === null) {
      const attempt = this.performRefresh(options).finally(() => {
        if (this.refreshInFlight === attempt) this.refreshInFlight = null;
      });
      this.refreshInFlight = attempt;
    }
    return this.refreshInFlight;
  }

  private async performRefresh(options?: RequestOptions): Promise<TokenResponse> {
    const refreshToken = this.tokens?.refreshToken;
    if (!refreshToken) {
      this.handleAuthLost();
      throw new ApiError({ status: 401, message: "No refresh token available" });
    }
    const res = await this.rawSend("POST", "/api/auth/refresh", { json: { refresh_token: refreshToken } }, null, options);
    if (!isSuccess(res.status)) {
      const error = toApiError(res);
      if (error.status === 401) this.handleAuthLost();
      throw error;
    }
    const pair = res.body as TokenResponse;
    this.storePair(pair);
    return pair;
  }

  /** Ends the session. A no-op when no tokens are held, so a signed-out caller is not told it lost a session. */
  private handleAuthLost(): void {
    if (this.tokens === null) return;
    this.clearTokens();
    this.onAuthLost?.();
  }

  // -------------------------------------------------------------------------
  // Transport
  // -------------------------------------------------------------------------

  /**
   * Sends one HTTP request and reads the whole response body. Never throws for HTTP
   * status codes. Throws `ApiError` (status 0) for network failures and for a
   * `timeoutMs` abort, and rethrows the platform abort error when `options.signal` aborts.
   */
  private async rawSend(
    method: string,
    path: string,
    init: SendInit,
    accessToken: string | null,
    options?: RequestOptions,
  ): Promise<RawResponse> {
    const headers: Record<string, string> = { Accept: "application/json" };
    if (accessToken) headers["Authorization"] = `Bearer ${accessToken}`;

    let body: BodyInit | undefined;
    if (init.form !== undefined) {
      body = init.form; // the browser adds the multipart Content-Type with its boundary
    } else if (init.json !== undefined) {
      headers["Content-Type"] = "application/json";
      body = JSON.stringify(init.json);
    }

    const url = `${this.baseUrl}${path}${buildQueryString(init.query)}`;
    const callerSignal = options?.signal;
    const timeoutMs = options?.timeoutMs;
    const useTimeout = typeof timeoutMs === "number" && Number.isFinite(timeoutMs) && timeoutMs > 0;

    const controller = new AbortController();
    let timedOut = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const onCallerAbort = (): void => controller.abort();

    if (callerSignal) {
      if (callerSignal.aborted) controller.abort();
      else callerSignal.addEventListener("abort", onCallerAbort, { once: true });
    }
    if (useTimeout) {
      timer = setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, timeoutMs);
    }

    try {
      const doFetch = this.fetchImpl ?? globalThis.fetch;
      const response = await doFetch(url, {
        method,
        headers,
        ...(body !== undefined ? { body } : {}),
        signal: controller.signal,
      });
      const text = await response.text();
      let parsed: unknown;
      if (text.length > 0) {
        try {
          parsed = JSON.parse(text) as unknown;
        } catch {
          parsed = text;
        }
      }
      return { status: response.status, headers: response.headers, body: parsed };
    } catch (error) {
      if (timedOut) {
        throw new ApiError({
          status: 0,
          code: REQUEST_TIMEOUT_CODE,
          message: `Request timed out after ${String(timeoutMs)} ms`,
        });
      }
      if (callerSignal?.aborted) throw error;
      throw new ApiError({
        status: 0,
        code: NETWORK_ERROR_CODE,
        message: error instanceof Error && error.message ? error.message : "Network request failed",
      });
    } finally {
      if (timer !== undefined) clearTimeout(timer);
      callerSignal?.removeEventListener("abort", onCallerAbort);
    }
  }

  /**
   * Sends a request with the current access token. When `retryOn401` is set and the
   * server answers 401, performs one shared refresh and retries once.
   */
  private async send(
    method: string,
    path: string,
    init: SendInit,
    auth: "none" | "bearer" | "bearer-refresh",
    options?: RequestOptions,
  ): Promise<RawResponse> {
    const token = auth === "none" ? null : this.tokens?.accessToken || null;
    let res = await this.rawSend(method, path, init, token, options);
    if (res.status === 401 && auth === "bearer-refresh") {
      const original = toApiError(res);
      // Only the timeout is forwarded: the refresh is shared, so one caller's abort signal
      // must not reject it for the other callers waiting on it.
      const refreshOptions: RequestOptions = options?.timeoutMs !== undefined ? { timeoutMs: options.timeoutMs } : {};
      try {
        await this.refresh(refreshOptions);
      } catch (refreshError) {
        // A rejected refresh already ended the session; report the original 401.
        if (refreshError instanceof ApiError && refreshError.status === 401) throw original;
        throw refreshError;
      }
      res = await this.rawSend(method, path, init, this.tokens?.accessToken || null, options);
    }
    return res;
  }

  private async request<T>(
    method: string,
    path: string,
    init: SendInit,
    auth: "none" | "bearer" | "bearer-refresh",
    options?: RequestOptions,
  ): Promise<T> {
    const res = await this.send(method, path, init, auth, options);
    if (!isSuccess(res.status)) throw toApiError(res);
    return res.body as T;
  }

  private get<T>(path: string, query?: Query, options?: RequestOptions): Promise<T> {
    return this.request<T>("GET", path, query ? { query } : {}, "bearer-refresh", options);
  }

  private post<T>(path: string, json?: unknown, options?: RequestOptions): Promise<T> {
    return this.request<T>("POST", path, json !== undefined ? { json } : {}, "bearer-refresh", options);
  }

  // -------------------------------------------------------------------------
  // Health and authentication
  // -------------------------------------------------------------------------

  health(options?: RequestOptions): Promise<HealthResponse> {
    return this.request<HealthResponse>("GET", "/health", {}, "none", options);
  }

  register(body: RegisterRequest, options?: RequestOptions): Promise<User> {
    return this.request<User>("POST", "/api/auth/register", { json: body }, "none", options);
  }

  /** Signs in and stores the returned token pair. */
  async login(body: LoginRequest, options?: RequestOptions): Promise<TokenResponse> {
    const pair = await this.request<TokenResponse>("POST", "/api/auth/login", { json: body }, "none", options);
    this.storePair(pair);
    return pair;
  }

  /**
   * Revokes the access token and the held refresh token. The held tokens are cleared
   * whether or not the call succeeds.
   */
  async logout(options?: RequestOptions): Promise<void> {
    const refreshToken = this.tokens?.refreshToken;
    try {
      await this.request<void>(
        "POST",
        "/api/auth/logout",
        refreshToken ? { json: { refresh_token: refreshToken } } : {},
        "bearer",
        options,
      );
    } finally {
      if (this.tokens !== null) this.clearTokens();
    }
  }

  // -------------------------------------------------------------------------
  // Materials, quizzes, attempts
  // -------------------------------------------------------------------------

  /** Lists the current user's uploads, newest first, with their processing status. */
  listMaterials(params?: { limit?: number }, options?: RequestOptions): Promise<DocumentListResponse> {
    return this.get<DocumentListResponse>("/api/materials", { limit: params?.limit }, options);
  }
  uploadMaterial(body: UploadMaterialRequest, options?: RequestOptions): Promise<DocumentUploadResponse> {
    const form = new FormData();
    if (body.file_name !== undefined) form.append("file", body.file, body.file_name);
    else form.append("file", body.file);
    form.append("document_type", body.document_type);
    if (body.metadata !== undefined) form.append("metadata", JSON.stringify(body.metadata));
    return this.request<DocumentUploadResponse>("POST", "/api/materials/upload", { form }, "bearer-refresh", options);
  }

  generateQuiz(body: QuizGenerateRequest, options?: RequestOptions): Promise<QuizGenerateResponse> {
    return this.post<QuizGenerateResponse>("/api/quizzes/generate", body, options);
  }

  /** Starts an attempt, or resumes the open one (`created` is false, HTTP 200). */
  async startAttempt(quizId: string, options?: RequestOptions): Promise<StartAttemptResult> {
    const res = await this.send("POST", `/api/quizzes/${seg(quizId)}/attempts`, {}, "bearer-refresh", options);
    if (!isSuccess(res.status)) throw toApiError(res);
    return { attempt: res.body as Attempt, created: res.status === 201 };
  }

  getAttempt(attemptId: string, options?: RequestOptions): Promise<Attempt> {
    return this.get<Attempt>(`/api/attempts/${seg(attemptId)}`, undefined, options);
  }

  submitAnswer(attemptId: string, body: AnswerSubmitRequest, options?: RequestOptions): Promise<AnswerSubmitResponse> {
    return this.post<AnswerSubmitResponse>(`/api/attempts/${seg(attemptId)}/answers`, body, options);
  }

  // -------------------------------------------------------------------------
  // Gaps
  // -------------------------------------------------------------------------

  getGapAnalysis(params?: GapAnalysisParams, options?: RequestOptions): Promise<GapAnalysisResponse> {
    return this.get<GapAnalysisResponse>(
      "/api/gaps/analysis",
      { ...filterQuery(params), refresh: params?.refresh },
      options,
    );
  }

  getGapTrends(params?: GapFilters, options?: RequestOptions): Promise<GapTrendsResponse> {
    return this.get<GapTrendsResponse>("/api/gaps/trends", filterQuery(params), options);
  }

  listTopics(options?: RequestOptions): Promise<TopicListResponse> {
    return this.get<TopicListResponse>("/api/topics", undefined, options);
  }

  getTopicGaps(topicId: string, options?: RequestOptions): Promise<TopicGapResponse> {
    return this.get<TopicGapResponse>(`/api/gaps/topics/${seg(topicId)}`, undefined, options);
  }

  // -------------------------------------------------------------------------
  // Plans
  // -------------------------------------------------------------------------

  generatePlan(body: PlanGenerateRequest, options?: RequestOptions): Promise<Plan> {
    return this.post<Plan>("/api/plans/generate", body, options);
  }

  listPlans(params?: { status?: PlanStatus }, options?: RequestOptions): Promise<PlanListResponse> {
    return this.get<PlanListResponse>("/api/plans", { status: params?.status }, options);
  }

  getPlan(planId: string, options?: RequestOptions): Promise<Plan> {
    return this.get<Plan>(`/api/plans/${seg(planId)}`, undefined, options);
  }

  updatePlan(planId: string, body?: PlanUpdateRequest, options?: RequestOptions): Promise<Plan> {
    return this.request<Plan>(
      "PUT",
      `/api/plans/${seg(planId)}`,
      body !== undefined ? { json: body } : {},
      "bearer-refresh",
      options,
    );
  }

  completeActivity(
    planId: string,
    activityId: string,
    body?: ActivityCompleteRequest,
    options?: RequestOptions,
  ): Promise<ActivityCompletionResponse> {
    return this.post<ActivityCompletionResponse>(
      `/api/plans/${seg(planId)}/activities/${seg(activityId)}/complete`,
      body,
      options,
    );
  }

  // -------------------------------------------------------------------------
  // Assistant
  // -------------------------------------------------------------------------

  startSession(body?: SessionStartRequest, options?: RequestOptions): Promise<AssistantSession> {
    return this.post<AssistantSession>("/api/assistant/sessions", body, options);
  }

  listSessions(params?: ListSessionsParams, options?: RequestOptions): Promise<SessionListResponse> {
    return this.get<SessionListResponse>(
      "/api/assistant/sessions",
      { topic_id: params?.topic_id, limit: params?.limit, offset: params?.offset },
      options,
    );
  }

  askQuestion(sessionId: string, body: MessageRequest, options?: RequestOptions): Promise<AssistantAnswer> {
    return this.post<AssistantAnswer>(`/api/assistant/sessions/${seg(sessionId)}/messages`, body, options);
  }

  getHistory(sessionId: string, params?: { limit?: number }, options?: RequestOptions): Promise<MessageListResponse> {
    return this.get<MessageListResponse>(
      `/api/assistant/sessions/${seg(sessionId)}/messages`,
      { limit: params?.limit },
      options,
    );
  }

  // -------------------------------------------------------------------------
  // Dashboard
  // -------------------------------------------------------------------------

  getDashboardOverview(params?: GapFilters, options?: RequestOptions): Promise<DashboardOverview> {
    return this.get<DashboardOverview>("/api/dashboard/overview", filterQuery(params), options);
  }

  getDashboardTopics(params?: GapFilters, options?: RequestOptions): Promise<DashboardTopics> {
    return this.get<DashboardTopics>("/api/dashboard/topics", filterQuery(params), options);
  }

  getDashboardTrends(params?: GapFilters, options?: RequestOptions): Promise<DashboardTrends> {
    return this.get<DashboardTrends>("/api/dashboard/trends", filterQuery(params), options);
  }

  getDashboardInsights(params?: GapFilters, options?: RequestOptions): Promise<DashboardInsights> {
    return this.get<DashboardInsights>("/api/dashboard/insights", filterQuery(params), options);
  }

  // -------------------------------------------------------------------------
  // Teacher
  // -------------------------------------------------------------------------

  createClass(body: CreateClassRequest, options?: RequestOptions): Promise<ClassInfo> {
    return this.post<ClassInfo>("/api/teacher/classes", body, options);
  }

  listClasses(params?: PageParams, options?: RequestOptions): Promise<ClassListResponse> {
    return this.get<ClassListResponse>(
      "/api/teacher/classes",
      { limit: params?.limit, offset: params?.offset },
      options,
    );
  }

  enrollStudents(classId: string, body: EnrollRequest, options?: RequestOptions): Promise<EnrollResponse> {
    return this.post<EnrollResponse>(`/api/teacher/classes/${seg(classId)}/enroll`, body, options);
  }

  listClassStudents(classId: string, params?: PageParams, options?: RequestOptions): Promise<StudentListResponse> {
    return this.get<StudentListResponse>(
      `/api/teacher/classes/${seg(classId)}/students`,
      { limit: params?.limit, offset: params?.offset },
      options,
    );
  }

  getClassAnalytics(classId: string, params?: GapFilters, options?: RequestOptions): Promise<ClassAnalytics> {
    return this.get<ClassAnalytics>(`/api/teacher/classes/${seg(classId)}/analytics`, filterQuery(params), options);
  }

  getClassWeakTopics(
    classId: string,
    params?: ClassWeakTopicsParams,
    options?: RequestOptions,
  ): Promise<ClassWeakTopics> {
    return this.get<ClassWeakTopics>(
      `/api/teacher/classes/${seg(classId)}/weak-topics`,
      { ...filterQuery(params), include_misconceptions: params?.include_misconceptions },
      options,
    );
  }

  getClassReport(classId: string, params?: ClassReportParams, options?: RequestOptions): Promise<ClassReport> {
    return this.get<ClassReport>(
      `/api/teacher/classes/${seg(classId)}/reports`,
      { ...filterQuery(params), include_flagged: params?.include_flagged },
      options,
    );
  }

  // -------------------------------------------------------------------------
  // Tasks
  // -------------------------------------------------------------------------

  getTask(taskId: string, options?: RequestOptions): Promise<TaskStatus> {
    return this.get<TaskStatus>(`/api/tasks/${seg(taskId)}`, undefined, options);
  }

  cancelTask(taskId: string, options?: RequestOptions): Promise<TaskCancelResponse> {
    return this.post<TaskCancelResponse>(`/api/tasks/${seg(taskId)}/cancel`, undefined, options);
  }
}
