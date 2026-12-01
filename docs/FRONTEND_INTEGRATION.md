# GapFinder AI - Frontend Integration Guide

What a frontend team needs to build against the GapFinder AI backend: the endpoints, the authentication flow, how to follow long-running work, and the typed client in [`frontend-sdk/`](../frontend-sdk/).

It is written from the code in `backend/api/routes/` and `backend/main.py`. The field-by-field reference with `curl` and Python examples is [API_USAGE_GUIDE.md](API_USAGE_GUIDE.md). The running server publishes the machine-readable schema at `/openapi.json` (Swagger UI at `/docs`).

Requirement covered: 12.5 (frontend integration preparation).

## Contents

1. [Quick start](#1-quick-start)
2. [Authentication flow](#2-authentication-flow)
3. [Request and response conventions](#3-request-and-response-conventions)
4. [Endpoint catalogue with examples](#4-endpoint-catalogue-with-examples)
5. [Screen-to-endpoint map](#5-screen-to-endpoint-map)
6. [Real-time updates: what exists and what is required](#6-real-time-updates-what-exists-and-what-is-required)
7. [TypeScript types and API client](#7-typescript-types-and-api-client)
8. [Browser and CORS checklist](#8-browser-and-cors-checklist)
9. [Known gaps that affect the UI](#9-known-gaps-that-affect-the-ui)

---

## 1. Quick start

| Item | Value |
|------|-------|
| Base URL (local) | `http://localhost:8000` |
| API prefix | `/api` (every endpoint except `GET /health`) |
| Content type | JSON, except `POST /api/materials/upload` (multipart form) |
| Auth | `Authorization: Bearer <access_token>` |
| Schema | `GET /openapi.json`, UI at `/docs` and `/redoc` |
| Allowed browser origin (default) | `http://localhost:3000` (`CORS_ALLOWED_ORIGINS`) |

```ts
import { GapFinderClient } from "./frontend-sdk/src";

const api = new GapFinderClient({ baseUrl: "http://localhost:8000" });
await api.login({ email: "ada@example.com", password: "correct horse battery" });
const overview = await api.getDashboardOverview();
```

---

## 2. Authentication flow

The API uses JWT bearer tokens.

| Token | Default lifetime | Use |
|-------|------------------|-----|
| `access_token` | 30 minutes (`expires_in` is in seconds) | `Authorization` header on protected calls |
| `refresh_token` | 7 days | `POST /api/auth/refresh`. **Single use.** |

### Sequence

```
 Frontend                                           Backend
    │  POST /api/auth/register  {email,password,full_name,role}   │  201 User   (409 email taken)
    │ ───────────────────────────────────────────────────────────►│
    │  POST /api/auth/login     {email,password}                  │  200 TokenResponse
    │ ───────────────────────────────────────────────────────────►│
    │  GET  /api/...            Authorization: Bearer <access>    │  200
    │ ───────────────────────────────────────────────────────────►│
    │  GET  /api/...            (access token expired)            │  401 {"detail":"Could not validate credentials"}
    │ ◄───────────────────────────────────────────────────────────│
    │  POST /api/auth/refresh   {refresh_token}                   │  200 new TokenResponse (old refresh revoked)
    │ ───────────────────────────────────────────────────────────►│
    │  retry the original request with the new access token       │
    │  POST /api/auth/logout    {refresh_token?}  + Bearer access │  204 (access token revoked at once)
    │ ───────────────────────────────────────────────────────────►│
```

### Rules the frontend must follow

1. **Store the new refresh token after every refresh.** The refresh token you send is revoked. A second use returns `401`. Parallel requests that all get a `401` must share one refresh call (the SDK does this).
2. **Refresh once, then retry once.** If the refresh returns `401`, clear the tokens and show the login screen.
3. **There is no `GET /api/auth/me`.** Login returns tokens only, no user object. The access token is a JWT whose payload has `sub` (user id) and `role`, so the UI can read both by base64-decoding the middle segment. The backend checks the role in the database on every call, so treat the claim as a UI hint only. A `/me` endpoint is listed in [section 9](#9-known-gaps-that-affect-the-ui).
4. **Logout** sends the access token in the header and may send `{"refresh_token": "..."}` in the body. Both are revoked. Clear local storage even if the call fails.
5. **Token storage.** The API returns tokens in the response body, not in cookies. Keep the access token in memory. Keep the refresh token in `sessionStorage` or memory for the lowest XSS exposure. `localStorage` survives restarts but is readable by any script on the page. The backend sets `CORS_ALLOW_CREDENTIALS=true` but does not use cookies.
6. **Roles.** `student` and `teacher` can self-register (`admin` cannot). `/api/teacher/*` returns `403` for students. Hide teacher screens for students, but rely on the status code for the real check.
7. **Failure codes to handle:**

| Situation | Status | Body |
|-----------|--------|------|
| Missing, invalid, expired or revoked access token | 401 | `{"detail": "Could not validate credentials"}` |
| Wrong email or password | 401 | `{"detail": "Incorrect email or password"}` |
| Bad, used or expired refresh token | 401 | `{"detail": "Invalid or expired refresh token"}` |
| Role lacks the permission | 403 | `{"detail": "Insufficient permissions"}` |
| Email already registered | 409 | `{"detail": "Email already registered"}` |
| Revocation store (Redis) down | 503 | `{"detail": "Authentication service temporarily unavailable"}` |

Registration rules to mirror in the form: email must be valid, password 8 or more characters and at most 72 bytes in UTF-8, full name 1 to 255 characters.

---

## 3. Request and response conventions

### Errors

Three shapes. Branch on the status first.

| Status | Shape |
|--------|-------|
| 401, 403, 429, and all `/api/auth/*` errors | `{"detail": "text"}` |
| 422 from schema validation | `{"detail": [{"type","loc":["body","field"],"msg","input"}]}` |
| Other errors from non-auth endpoints (and 422 from domain rules) | `{"detail": {"code": "ATTEMPT_NOT_FOUND", "message": "..."}}` |

Upload errors add fields to the object: `supported_formats` (415) and `max_size_bytes` (413). `ApiError` in the SDK normalizes all three; use `error.code` for the domain code and `error.fieldErrors` to put validation messages on form fields.

Domain codes by area:

| Area | Codes |
|------|-------|
| Materials | `UNSUPPORTED_FORMAT`, `UNSUPPORTED_MIME_TYPE` (415), `FILE_TOO_LARGE` (413), `INVALID_METADATA` (422), `STORAGE_UNAVAILABLE`, `DOCUMENT_NOT_SAVED`, `PROCESSING_UNAVAILABLE` (503) |
| Quizzes | `INSUFFICIENT_CONTENT`, `INVALID_QUIZ_CONFIGURATION` (422), `TOPICS_NOT_FOUND` (404), `QUIZ_GENERATION_UNAVAILABLE` (503) |
| Attempts | `QUIZ_NOT_FOUND`, `ATTEMPT_NOT_FOUND`, `QUESTION_NOT_IN_QUIZ` (404), `QUIZ_EMPTY`, `ATTEMPT_EXPIRED`, `ATTEMPT_NOT_IN_PROGRESS`, `ANSWER_ALREADY_EVALUATED` (409), `INVALID_ANSWER_FORMAT` (422), `ATTEMPT_UNAVAILABLE` (503) |
| Gaps | `TOPICS_NOT_FOUND` (404), `INVALID_GAP_REQUEST` (422), `GAP_ANALYSIS_UNAVAILABLE` (503) |
| Plans | `PLAN_NOT_FOUND`, `GAP_REPORT_NOT_FOUND`, `ACTIVITY_NOT_FOUND` (404), `INVALID_PLAN_REQUEST` (422), `PLAN_SERVICE_UNAVAILABLE` (503) |
| Assistant | `ASSISTANT_NOT_FOUND` (404), `SESSION_ENDED` (409), `INVALID_ASSISTANT_REQUEST` (422), `ASSISTANT_UNAVAILABLE` (503) |
| Dashboard | `INVALID_DASHBOARD_REQUEST` (422), `DASHBOARD_UNAVAILABLE` (503) |
| Teacher | `CLASS_NOT_FOUND` (404), `CLASS_NAME_TAKEN` (409), `INVALID_CLASS_REQUEST` (422), `CLASS_UNAVAILABLE` (503) |
| Tasks | `TASK_NOT_FOUND` (404), `TASK_SERVICE_UNAVAILABLE` (503) |

A `503` that may succeed later carries `Retry-After` (seconds).

### Rate limits

Counted per user (valid token) or IP, per endpoint. Defaults: login 5/min, register 3/min, refresh 10/min, upload 5/min, quiz generate 10/min, plan generate 10/min, gap analysis 20/min, assistant message 20/min, answer submit 60/min, everything else 120/min. A rejected call is `429` with `{"detail": "Rate limit exceeded. Try again in N seconds."}` and `Retry-After`. Responses carry `X-RateLimit-Limit`, `X-RateLimit-Remaining` and `X-RateLimit-Reset`. Browsers can only read these headers if the server lists them in `CORS_EXPOSE_HEADERS` (see [section 8](#8-browser-and-cors-checklist)).

### Data conventions

- IDs are UUID strings. Task ids are strings up to 64 characters.
- Timestamps are ISO 8601 (`2025-05-01T09:30:00Z`). `since` and `until` filters accept values with or without an offset; no offset means UTC. Plan dates are `YYYY-MM-DD`.
- Repeated query parameters: `?topic_ids=a&topic_ids=b` (at most 50). Do not send `topic_ids[]` or a comma list.
- Request bodies reject unknown fields (422). Do not send extra properties.
- Scores ending in `_pct` are 0 to 100.
- Topic levels: `weak`, `medium`, `strong`, `insufficient_data`.
- Some response parts are plain JSON objects that the backend does not type (`JsonObject` in the SDK): gap report `topics`, `recommendations`, `cross_topic_patterns`, `conceptual_gaps`, plan `plan`, assistant `citations`. Their keys come from the workflow code; check `/openapi.json` or a sample response before binding UI to a specific key.
- Gap, dashboard and teacher responses use `Cache-Control: private, no-cache`; gap reports use `private, max-age=<seconds left>` while fresh.

### Slow calls

These run model calls inside the request and can take many seconds. Show a pending state and do not time out early in the client (use 60 seconds or more):

| Call | Why it is slow |
|------|----------------|
| `POST /api/quizzes/generate` | Retrieval plus question generation |
| `POST /api/attempts/{id}/answers` | With `EVALUATION_MODE=inline` (default) the answer is evaluated before the response |
| `GET /api/gaps/analysis` (`refresh=true`, or no fresh stored report) | Gap analysis |
| `POST /api/plans/generate`, `PUT /api/plans/{id}` with `reanalyze` | Planning (and analysis) |
| `POST /api/assistant/sessions/{id}/messages` | Retrieval plus generation |

---

## 4. Endpoint catalogue with examples

35 operations. "Auth" is `public` or `any` (any signed-in user), or the role needed. The SDK method names are in the last column.

| Method and path | Auth | Success | SDK method |
|-----------------|------|---------|------------|
| `GET /health` | public | 200 | `health()` |
| `POST /api/auth/register` | public | 201 `User` | `register()` |
| `POST /api/auth/login` | public | 200 `TokenResponse` | `login()` |
| `POST /api/auth/refresh` | public | 200 `TokenResponse` | automatic |
| `POST /api/auth/logout` | any | 204 | `logout()` |
| `POST /api/materials/upload` | any | 202 `DocumentUploadResponse` | `uploadMaterial()` |
| `GET /api/materials` | any | 200 `DocumentListResponse` | `listMaterials()` |
| `POST /api/quizzes/generate` | any | 201 `QuizGenerateResponse` | `generateQuiz()` |
| `POST /api/quizzes/{quiz_id}/attempts` | any | 201 new or 200 existing `Attempt` | `startAttempt()` |
| `GET /api/attempts/{attempt_id}` | any | 200 `Attempt` | `getAttempt()` |
| `POST /api/attempts/{attempt_id}/answers` | any | 201 new or 200 replaced `AnswerSubmitResponse` | `submitAnswer()` |
| `GET /api/gaps/analysis` | any | 200 `GapAnalysisResponse` | `getGapAnalysis()` |
| `GET /api/gaps/trends` | any | 200 `GapTrendsResponse` | `getGapTrends()` |
| `GET /api/gaps/topics/{topic_id}` | any | 200 `TopicGapResponse` | `getTopicGaps()` |
| `POST /api/plans/generate` | any | 201 `Plan` | `generatePlan()` |
| `GET /api/plans` | any | 200 `PlanListResponse` | `listPlans()` |
| `GET /api/plans/{plan_id}` | any | 200 `Plan` | `getPlan()` |
| `PUT /api/plans/{plan_id}` | any | 200 `Plan` | `updatePlan()` |
| `POST /api/plans/{plan_id}/activities/{activity_id}/complete` | any | 200 `ActivityCompletionResponse` | `completeActivity()` |
| `POST /api/assistant/sessions` | any | 201 `AssistantSession` | `startSession()` |
| `GET /api/assistant/sessions` | any | 200 `SessionListResponse` | `listSessions()` |
| `POST /api/assistant/sessions/{session_id}/messages` | any | 201 `AssistantAnswer` | `askQuestion()` |
| `GET /api/assistant/sessions/{session_id}/messages` | any | 200 `MessageListResponse` | `getHistory()` |
| `GET /api/dashboard/overview` | any | 200 `DashboardOverview` | `getDashboardOverview()` |
| `GET /api/dashboard/topics` | any | 200 `DashboardTopics` | `getDashboardTopics()` |
| `GET /api/dashboard/trends` | any | 200 `DashboardTrends` | `getDashboardTrends()` |
| `GET /api/dashboard/insights` | any | 200 `DashboardInsights` | `getDashboardInsights()` |
| `POST /api/teacher/classes` | teacher, admin | 201 `ClassInfo` | `createClass()` |
| `GET /api/teacher/classes` | teacher, admin | 200 `ClassListResponse` | `listClasses()` |
| `POST /api/teacher/classes/{class_id}/enroll` | teacher, admin | 200 `EnrollResponse` | `enrollStudents()` |
| `GET /api/teacher/classes/{class_id}/students` | teacher, admin | 200 `StudentListResponse` | `listClassStudents()` |
| `GET /api/teacher/classes/{class_id}/analytics` | teacher, admin | 200 `ClassAnalytics` | `getClassAnalytics()` |
| `GET /api/teacher/classes/{class_id}/weak-topics` | teacher, admin | 200 `ClassWeakTopics` | `getClassWeakTopics()` |
| `GET /api/teacher/classes/{class_id}/reports` | teacher, admin | 200 `ClassReport` | `getClassReport()` |
| `GET /api/tasks/{task_id}` | any | 200 `TaskStatus` | `getTask()` / `pollTask()` |
| `POST /api/tasks/{task_id}/cancel` | any | 200 `TaskCancelResponse` | `cancelTask()` |

Query parameters:

| Endpoint | Parameters |
|----------|------------|
| `GET /api/gaps/analysis` | `topic_ids` (repeatable), `since`, `until`, `completed_only`, `refresh` |
| `GET /api/gaps/trends` | `topic_ids`, `since`, `until`, `completed_only` |
| `GET /api/dashboard/*` | `topic_ids`, `since`, `until`, `completed_only` |
| `GET /api/plans` | `status` = `active`, `completed` or `abandoned` |
| `GET /api/assistant/sessions` | `topic_id`, `limit` (1 to 200, default 50), `offset` |
| `GET /api/assistant/sessions/{id}/messages` | `limit` (newest N) |
| `GET /api/teacher/classes`, `.../students` | `limit` (1 to 200, default 50), `offset` |
| `GET /api/teacher/classes/{id}/analytics` | `topic_ids`, `since`, `until`, `completed_only` |
| `GET /api/teacher/classes/{id}/weak-topics` | the same plus `include_misconceptions` (default true) |
| `GET /api/teacher/classes/{id}/reports` | the same plus `include_flagged` (default true) |

### Examples

The examples show the HTTP exchange and the SDK call. Replace the ids.

**Register and log in**

```http
POST /api/auth/register
{"email": "ada@example.com", "password": "correct horse battery", "full_name": "Ada Lovelace", "role": "student"}

201 {"id": "3f2b8c1e-...", "email": "ada@example.com", "full_name": "Ada Lovelace", "role": "student", "created_at": "2025-05-01T09:30:00Z"}
```

```http
POST /api/auth/login
{"email": "ada@example.com", "password": "correct horse battery"}

200 {"access_token": "<jwt>", "refresh_token": "<jwt>", "token_type": "bearer", "expires_in": 1800}
```

**Upload a material** (multipart; do not set `Content-Type` yourself, the browser adds the boundary)

```ts
const doc = await api.uploadMaterial({ file, document_type: "notes" });
// 202 {"document_id": "...", "processing_job_id": "...", "status": "processing", ...}
```

**Generate a quiz, start an attempt, answer**

```http
POST /api/quizzes/generate
{"topic_ids": ["7c9e6679-..."], "question_count": 10,
 "difficulty_distribution": {"easy": 0.3, "medium": 0.5, "hard": 0.2},
 "question_type_distribution": {"multiple_choice": 0.6, "short_answer": 0.3, "true_false": 0.1}}

201 {"quiz_id": "2b1a0f9e-...", "is_partial": false, "questions": [{"id": "0b8f3c52-...", "question_type": "multiple_choice",
     "options": {"A": "Nucleus", "B": "Ribosome"}, "citations": [...], ...}], "warnings": [], ...}
```

```ts
const { attempt, created } = await api.startAttempt(quiz.quiz_id);   // created=false: resumed an attempt
const res = await api.submitAnswer(attempt.attempt_id, { question_id: q.id, answer: "B" });
// res.progress = {answered: 3, total: 10}; res.evaluation_status = "completed" | "pending" | "failed"
```

Answer values: multiple choice sends the option key (`"B"`), true/false sends `"true"` or `"false"`, short answer sends free text. `results` and `total_score` on `Attempt` are only filled when `status` is `completed`.

**Gap analysis, then a plan**

```ts
const gaps = await api.getGapAnalysis();                 // stores a gap report; gaps.cache.source tells which path ran
const plan = await api.generatePlan({ time_available: 600, exam_date: "2025-06-01" });
await api.completeActivity(plan.id, plan.activities[0].id, { duration_minutes: 25 });
```

`POST /api/plans/generate` returns `404 GAP_REPORT_NOT_FOUND` until a gap report exists.

**Ask the assistant**

```ts
const s = await api.startSession({ topic_id });
const a = await api.askQuestion(s.id, { question: "What do ribosomes do?" });
if (!a.answer_available) { /* the materials hold no answer: show a.answer, it is not an error */ }
```

**Teacher**

```ts
const cls = await api.createClass({ name: "Biology 10A" });
await api.enrollStudents(cls.id, { emails: ["grace@example.com"] });   // outcomes per reference
const report = await api.getClassReport(cls.id, { include_flagged: false });
```

Privacy for UI: `/analytics` and `/weak-topics` never contain student identities. Only `reports.flagged_students` does. Topic statistics with too few students come back with `suppressed: true` and `null` values; render those as "not enough data". Class topics are keyed by `topic_key`, not by a topic id.

---

## 5. Screen-to-endpoint map

| Screen | Calls |
|--------|-------|
| Sign up, sign in | `register`, `login`; `logout` in the menu |
| Materials | `uploadMaterial`, then `listMaterials` to show each upload as `processing`, `completed` or `failed` |
| Create quiz | `generateQuiz` (loading state, partial-quiz notice from `warnings`) |
| Take quiz | `startAttempt`, `submitAnswer` per question, `getAttempt` for progress and final results |
| Gap report | `getGapAnalysis`, `getTopicGaps` for a topic page, `getGapTrends` for charts |
| Revision plan | `generatePlan`, `listPlans`, `getPlan`, `completeActivity`, `updatePlan` |
| Assistant chat | `startSession`, `askQuestion`, `getHistory`, `listSessions` |
| Progress dashboard | `getDashboardOverview` (cards), `getDashboardTopics` (level buckets), `getDashboardTrends` (charts), `getDashboardInsights` (ranked messages) |
| Teacher classes | `createClass`, `listClasses`, `enrollStudents`, `listClassStudents` |
| Teacher analytics | `getClassAnalytics`, `getClassWeakTopics`, `getClassReport` |
| Background job widget | `pollTask`, `cancelTask` |

---

## 6. Real-time updates: what exists and what is required

### 6.1 What the backend supports today

**There is no WebSocket or Server-Sent Events endpoint.** A search of `backend/` finds no `WebSocket`, `EventSource`, `StreamingResponse` or `text/event-stream` use. Do not build the frontend against a push channel that does not exist yet.

What exists is status polling:

| Mechanism | Endpoint | Notes |
|-----------|----------|-------|
| Task status | `GET /api/tasks/{task_id}` | `state` (`pending`, `started`, `progress`, `retry`, `success`, `failure`, `revoked`), `ready`, `progress {percent, step, message}`, `result`, `error`, `cancelled` |
| Task cancel | `POST /api/tasks/{task_id}/cancel` | Idempotent. `cancelled=false` when the task had finished |
| Attempt progress | `GET /api/attempts/{attempt_id}` | `progress {answered, total}` and `answered_question_ids` |
| Answer evaluation | response of `POST .../answers` | Evaluated inside the request in the default `inline` mode. In `pending` mode `evaluation_status` stays `pending`, and no endpoint returns a single answer's evaluation until the attempt is `completed` |

Task facts the UI depends on:

- A user only sees tasks they started. An unknown, expired or foreign id is `404 TASK_NOT_FOUND`. Task records expire after `CELERY_RESULT_EXPIRES_SECONDS` (default 24 hours).
- Only tasks submitted through the task service can be queried. **The `processing_job_id` returned by `POST /api/materials/upload` is not one of them today**, so polling it returns 404 (see [section 9](#9-known-gaps-that-affect-the-ui)).
- `GET /api/tasks/{id}` is rate limited with the default 120/minute per user. Poll no faster than once a second and back off.

### 6.2 Polling recommendation (use now)

Use `pollTask` from the SDK:

```ts
import { pollTask } from "./frontend-sdk/src";

const final = await pollTask(api, jobId, {
  onUpdate: (s) => setProgress(s.progress?.percent ?? 0),
  signal: abortController.signal,       // cancel when the component unmounts
});
if (final.state === "success") useResult(final.result);
else showError(final.error);
```

Behaviour: first poll after 1 s, interval grows by 1.5x up to 5 s, gives up after 10 minutes (the Celery soft time limit is 600 s), retries network errors, `429` and `503` (honouring `Retry-After`), and stops on any other error. Stop polling when the page is hidden (`document.visibilityState`) and resume on focus.

Per-feature polling guidance:

| Feature | Poll | Interval |
|---------|------|----------|
| Background task widget | `GET /api/tasks/{id}` until `ready` | 1 s growing to 5 s |
| Quiz in progress | Not needed; each `submitAnswer` returns `progress`. Use `getAttempt` on page load or resume | on demand |
| Plan activity completion | Not needed; `completeActivity` returns `pending_count` and `plan_status` | none |
| Dashboard | Refetch after a quiz is completed or on page focus | on demand, no timer |

### 6.3 Requirements for real-time updates (proposed, not implemented)

Polling costs requests and delays updates by up to the interval. The requirements below describe what a push channel must provide so a backend subtask can build it and the frontend can adopt it behind a feature flag. Everything in this subsection is a proposal.

**Events the UI needs**

| Event type | Trigger | Payload |
|------------|---------|---------|
| `task.update` | State or progress of a user's Celery task changes | the `TaskStatus` object |
| `document.status` | Upload processing moves to `completed` or `failed` | `document_id`, `status`, `error` |
| `answer.evaluated` | An answer evaluation finishes (needed once `EVALUATION_MODE=pending` is used) | `attempt_id`, `question_id`, `evaluation_status`. No score or feedback while the attempt is `in_progress`, to keep the existing rule that in-progress attempts expose no results |
| `attempt.completed` | An attempt becomes `completed` or `abandoned` (expired) | `attempt_id`, `status`, `end_reason`, `total_score` |
| `gap_report.ready` | A gap report is stored | `gap_report_id`, `generated_at` |

**Transport**

- Endpoint: `GET /ws/v1/events` upgraded to WebSocket (outside `/api`, so rate-limit and CORS rules for REST are not mixed in). Server-Sent Events at `GET /api/events` is an acceptable alternative if only server-to-client messages are needed. All events above are server-to-client, so SSE meets the need with less infrastructure; WebSocket is only required if the client must send messages (for example subscribe and unsubscribe).
- Fan-out: workers and routes publish to Redis pub/sub channels `user:{user_id}`. Each WebSocket connection subscribes only to its own user channel, so one user can never receive another user's event. Redis is already a hard dependency.

**Authentication** (browsers cannot set an `Authorization` header on `new WebSocket()`)

1. The client calls `POST /api/ws/ticket` with the normal bearer token. The server returns `{"ticket": "<random>", "expires_in": 30}`. The ticket is single use, bound to the user and stored in Redis for 30 seconds.
2. The client connects to `wss://host/ws/v1/events?ticket=<ticket>`. The server validates and deletes the ticket, then accepts the socket.
3. The server closes with code `4401` when the ticket is missing, used or expired. Access tokens are not put in URLs, because URLs end up in logs.
4. Tokens expire during a long connection. The server closes with `4401` when the user's access token would have expired and the user has not renewed. The simplest rule: connection lifetime is capped at the access token lifetime, and the client reconnects with a new ticket.

**Message format** (JSON text frames)

```json
{"v": 1, "id": "01HW...", "type": "task.update", "ts": "2025-05-01T09:30:00Z",
 "data": {"task_id": "9a8b...", "state": "progress", "ready": false,
          "progress": {"percent": 40, "step": "embedding", "message": null}}}
```

- `v`: protocol version. `id`: monotonically increasing per user so the client can resume. `data` carries the same field names as the REST responses.
- Client to server (WebSocket only): `{"type": "ping"}` answered by `{"type": "pong"}`; `{"type": "subscribe", "topics": ["task:9a8b..."]}` to narrow delivery. Without a subscribe message the server sends all events for the user.
- Server heartbeat: a `ping` frame every 25 seconds. The client closes and reconnects if nothing arrives for 60 seconds.

**Reliability requirements**

- Events are hints, not the source of truth. After connecting and after every reconnect the client fetches current state over REST (`GET /api/tasks/{id}`, `GET /api/attempts/{id}`), then applies events. This keeps the UI correct when events are missed.
- Reconnect with exponential backoff (1 s, 2 s, 4 s, up to 30 s, with jitter). Pass `?last_event_id=<id>` so the server can replay up to the last 100 events from a Redis stream; if the id is too old it sends `{"type": "resync"}` and the client refetches over REST.
- If the socket cannot be established or fails three times in a row, fall back to polling ([6.2](#62-polling-recommendation-use-now)) automatically.
- Limit: 5 simultaneous connections per user; the oldest is closed with `4408` when exceeded.
- CORS does not cover WebSockets. The server must check the `Origin` header against `CORS_ALLOWED_ORIGINS` during the handshake.
- Behind a reverse proxy: enable the WebSocket upgrade and set the idle read timeout above 60 seconds. Sticky sessions are not needed because fan-out goes through Redis.

**Frontend adoption plan**

1. Build the UI on `pollTask` now. Wrap it behind a `subscribeToTask(taskId, onUpdate)` function.
2. When the backend ships the channel, replace the internals of that function with the socket and keep polling as the fallback. Screens do not change.

---

## 7. TypeScript types and API client

Location: [`frontend-sdk/`](../frontend-sdk/).

| File | Contents |
|------|----------|
| `src/types.ts` | Request and response types and enum unions for every endpoint |
| `src/client.ts` | `GapFinderClient`, `ApiError` |
| `src/tasks.ts` | `pollTask`, `TaskTimeoutError` |
| `src/index.ts` | Re-exports |
| `package.json`, `tsconfig.json` | Strict TypeScript config; `npm run typecheck` runs `tsc --noEmit` |

The SDK has no runtime dependencies. It uses `fetch`, `FormData` and `URL`, so it runs in browsers and Node 18 or newer. Copy the folder into the frontend repository, or reference it as a workspace package (`@gapfinder/api-client`).

### Client behaviour

| Feature | Detail |
|---------|--------|
| Tokens | `login()` stores the pair. `onTokensChanged` is called on every change so you can persist it; pass `tokens` to the constructor to restore a session |
| Refresh | On `401` from a protected call: one shared refresh, then one retry. A failed refresh clears the tokens and calls `onAuthLost` |
| Errors | Every non-2xx response throws `ApiError` with `status`, `code`, `detail`, `retryAfterSeconds`, and `fieldErrors` for 422. Network failures throw `ApiError` with `status` 0 |
| Status codes | `startAttempt()` returns `{attempt, created}` because the API signals "resumed" with 200 instead of 201 |
| Query arrays | `topic_ids: [...]` is sent as repeated parameters |
| Cancellation | Pass an `AbortSignal` to `getTask()`/`pollTask()` |

Example setup with persistence and redirect on session loss:

```ts
const api = new GapFinderClient({
  baseUrl: import.meta.env.VITE_API_URL,
  tokens: JSON.parse(sessionStorage.getItem("tokens") ?? "null"),
  onTokensChanged: (t) =>
    t ? sessionStorage.setItem("tokens", JSON.stringify(t)) : sessionStorage.removeItem("tokens"),
  onAuthLost: () => router.push("/login"),
});

try {
  await api.generateQuiz({ topic_ids, question_count: 10 });
} catch (e) {
  if (e instanceof ApiError && e.code === "INSUFFICIENT_CONTENT") showUploadHint();
  else if (e instanceof ApiError && e.status === 429) toast(`Try again in ${e.retryAfterSeconds}s`);
  else throw e;
}
```

### Keeping the types in sync

The types are written by hand from the route models, so they can drift. To check against the live schema, or to generate a second set automatically:

```bash
npx openapi-typescript http://localhost:8000/openapi.json -o generated-api.d.ts
```

Compare the generated file with `src/types.ts` after backend changes. Fields the backend leaves as free-form objects stay `JsonObject` in both.

---

## 8. Browser and CORS checklist

Defaults come from `backend/core/config.py`.

| Check | Detail |
|-------|--------|
| Origin | The frontend origin must be in `CORS_ALLOWED_ORIGINS` (default `http://localhost:3000,http://localhost:8000`). Add the production origin there. A wildcard `*` is rejected while `CORS_ALLOW_CREDENTIALS` is true |
| Methods | `GET, POST, PUT, PATCH, DELETE, OPTIONS` are allowed |
| Request headers | Only `Authorization`, `Content-Type`, `Accept`, `X-Requested-With` are allowed (`CORS_ALLOWED_HEADERS`). Do not send custom headers (for example `X-Request-Id`), or the preflight fails |
| Readable response headers | `CORS_EXPOSE_HEADERS` is empty by default. JavaScript therefore cannot read `Retry-After`, `X-RateLimit-*` or `Cache-Control` values on cross-origin calls. To show "retry in N seconds" from the header, add `Retry-After,X-RateLimit-Limit,X-RateLimit-Remaining,X-RateLimit-Reset` to `CORS_EXPOSE_HEADERS`. Until then, parse the number from the 429 message text, or use a default delay |
| Preflight cache | `CORS_MAX_AGE_SECONDS` (default 600) |
| Cookies | Not used. Do not set `credentials: "include"` |
| Uploads | Max 50 MB (`MAX_UPLOAD_SIZE_MB`), formats PDF, TXT, DOCX. Check size and extension in the UI to avoid a failed upload; the server still checks content |
| HTTPS | Production should serve both frontend and API over HTTPS. `HTTPS_REDIRECT_ENABLED` is off by default |
| Dev proxy | Alternative to CORS in development: proxy `/api` from the dev server (Vite `server.proxy`, Next.js `rewrites`) to `http://localhost:8000` |

---

## 9. Known gaps that affect the UI

These come from the current backend code. They are listed so the frontend can plan around them; fixing them is outside this subtask.

| Gap | Effect on the UI | Workaround |
|-----|------------------|------------|
| No `GET /api/auth/me` | After a page reload with stored tokens there is no call that returns the user or role | Read `sub` and `role` from the access token payload, or store the user from `register`; request a `/me` endpoint |
| No topic listing endpoint (`/api/topics` does not exist) | The quiz form needs `topic_ids` | The backend must expose it, or the UI cannot offer a topic picker |
| `processing_job_id` from upload is not queryable at `/api/tasks/{id}` | No progress bar for document processing | Poll `GET /api/materials` for the document `status` and `processing_error`; a `document.status` event (section 6.3) would replace the polling |
| No WebSocket or SSE | No push updates | Poll, see [6.2](#62-polling-recommendation-use-now) |
| Inline answer evaluation | `POST .../answers` can take many seconds | Show a spinner per answer; allow the user to move on only after the response |
| Untyped nested JSON in gap, plan and assistant responses | The SDK types them as `JsonObject` | Check a sample response before binding to a key |
| Rate-limit headers hidden from browser code by CORS | Cannot read `Retry-After` unless exposed | See [section 8](#8-browser-and-cors-checklist) |

For the same list from the API point of view, see section 6 of [API_USAGE_GUIDE.md](API_USAGE_GUIDE.md).
