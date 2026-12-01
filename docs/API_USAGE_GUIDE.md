# GapFinder AI - API Usage Guide

This guide shows how to call the GapFinder AI HTTP API: how to start the server, how to sign in, which calls to make in which order, and a `curl` and Python example for every endpoint.

It describes the API as implemented in `backend/api/routes/` and `backend/main.py`. The generated reference (every field, every schema) is always available from the running server, see [Where the reference lives](#where-the-reference-lives).

## Contents

1. [Getting started](#1-getting-started)
2. [Authentication](#2-authentication)
3. [Conventions: errors, rate limits, headers](#3-conventions-errors-rate-limits-headers)
4. [Common workflows](#4-common-workflows)
5. [Endpoint reference with examples](#5-endpoint-reference-with-examples)
6. [Known gaps in the current API](#6-known-gaps-in-the-current-api)

---

## 1. Getting started

### Prerequisites

- Python 3.11 or newer and the project dependencies (`pip install -r requirements.txt`).
- PostgreSQL and Redis. `docker-compose up -d` starts both (see [QUICKSTART.md](../QUICKSTART.md)).
- An LLM key for the AI endpoints. `LLM_PROVIDER` is `gemini` or `openai`; set `GEMINI_API_KEY` or `OPENAI_API_KEY` to match.
- For the `/api/tasks` endpoints, Redis must be reachable. Celery workers are needed only for tasks that run on the Celery queues (see [section 6](#6-known-gaps-in-the-current-api)).

### Configure the environment

Settings are read from environment variables or a `.env` file in the directory you start the server from (`backend/core/config.py`, names are case sensitive).

```bash
cp .env.example .env
```

> **Check your `.env` against `backend/core/config.py`.** The settings class rejects unknown variables (`extra="forbid"`). `.env.example` currently contains several names that the settings class does not define, for example `JWT_ACCESS_TOKEN_EXPIRE_MINUTES`, `JWT_REFRESH_TOKEN_EXPIRE_DAYS`, `UPLOAD_MAX_SIZE_MB`, `REDIS_HOST`, `LOG_LEVEL` and `API_PREFIX`. With those lines present the application fails to start with an "Extra inputs are not permitted" error. Remove them, or use the names in the table below.

Settings that matter when calling the API:

| Variable | Default | Effect |
|----------|---------|--------|
| `DATABASE_URL` | local PostgreSQL | Async SQLAlchemy URL, `postgresql+asyncpg://user:password@host:5432/gapfinder`. |
| `REDIS_URL` | `redis://localhost:6379/0` | Token revocation (logout), task tracking, Celery broker. |
| `SECRET_KEY` | placeholder | Signs JWTs. Set a long random value: `python -c "import secrets; print(secrets.token_urlsafe(32))"`. |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Access token lifetime. |
| `REFRESH_TOKEN_EXPIRE_DAYS` | `7` | Refresh token lifetime. |
| `MAX_UPLOAD_SIZE_MB` | `50` | Upload size limit. Larger files get `413`. |
| `LLM_PROVIDER`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `LLM_MODEL` | `gemini` | Model used for quizzes, evaluation, gap analysis, plans and the assistant. |
| `EVALUATION_MODE` | `inline` | `inline` evaluates an answer during `POST .../answers`; `pending` only stores it. |
| `ATTEMPT_TIMEOUT_MINUTES` | `120` | Time limit of a quiz attempt; `0` means no limit. |
| `GAP_REPORT_TTL_SECONDS` | `3600` | How long a stored gap report is reused. |
| `RATE_LIMIT_*` | see [section 3](#rate-limiting) | Per-endpoint request limits. |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:3000,http://localhost:8000` | Browser origins that may call the API. |

### Run the server

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

(`README.md` and `Makefile` still mention `src.main:app`. The application module is `backend.main`.)

On startup the app connects to the database and creates missing tables.

### Base URL

| Item | Value |
|------|-------|
| Server | `http://localhost:8000` |
| API prefix | `/api` (all endpoints except `/health`) |
| Format | JSON in and out, except `POST /api/materials/upload` (multipart form) |
| Auth | `Authorization: Bearer <access_token>` on every endpoint except `/health` and the first three auth endpoints |

### Where the reference lives

| What | URL |
|------|-----|
| Swagger UI (try requests in the browser, **Authorize** button) | <http://localhost:8000/docs> |
| ReDoc | <http://localhost:8000/redoc> |
| OpenAPI 3.1 schema (JSON) | <http://localhost:8000/openapi.json> |
| Health check | <http://localhost:8000/health> |

```bash
curl http://localhost:8000/health
```

```json
{"status": "healthy", "version": "1.0.0"}
```

`/health` needs no token and is exempt from rate limiting. `GET /health/ready` is the readiness check, see [section 5.1](#51-system).

### Conventions used in the examples

All `curl` examples assume a shell variable holding the access token. All Python examples assume this setup (the `requests` package):

```bash
export BASE=http://localhost:8000
export TOKEN="<access_token from login>"
```

```python
import requests

BASE = "http://localhost:8000"
TOKEN = "<access_token from login>"
H = {"Authorization": f"Bearer {TOKEN}"}   # pass headers=H on every protected call
```

IDs in examples (`7c9e6679-...`) are placeholders. Replace them with ids from your own responses.

---

## 2. Authentication

The API uses JWT bearer tokens. Each login returns two tokens:

| Token | Lifetime (default) | Used for |
|-------|--------------------|----------|
| `access_token` | 30 minutes (`expires_in` in the response, in seconds) | The `Authorization` header on protected endpoints. |
| `refresh_token` | 7 days | Getting a new token pair from `POST /api/auth/refresh`. Single use. |

### The flow

```
register ──► login ──► call endpoints with the access token
                             │
                  access token expires (401)
                             │
                      refresh ──► new access + refresh token (old refresh token is now revoked)
                             │
                          logout ──► access token (and optionally refresh token) revoked
```

1. **Register** once with `POST /api/auth/register`. The role is `student` (default) or `teacher`. Admin accounts cannot be self-registered.
2. **Log in** with `POST /api/auth/login` to get the token pair.
3. **Send the access token** as `Authorization: Bearer <access_token>`.
4. When a call returns `401`, **refresh** with `POST /api/auth/refresh`. Store the *new* refresh token; the one you sent is revoked and a second use returns `401`.
5. **Log out** with `POST /api/auth/logout`. The access token you present is revoked immediately. Pass `refresh_token` in the body to revoke it too.

### Roles and permissions

| Role | Can do |
|------|--------|
| `student` | Own materials, quizzes, attempts, gap reports, plans, assistant, dashboard, own tasks. |
| `teacher` | Everything a student can, plus `/api/teacher/*` (classes and class analytics). |
| `admin` | All permissions. Created outside the API. |

Permissions are checked against the user's current role in the database, so a role change applies at once. A role without the permission gets `403` with `{"detail": "Insufficient permissions"}`. A student calling `/api/teacher/*` gets `403`.

Users only see their own data. Another user's id returns `404`, the same as an id that does not exist.

### Token failures

| Situation | Status | Body |
|-----------|--------|------|
| Missing `Authorization` header, bad, expired or revoked token | `401` | `{"detail": "Could not validate credentials"}` with `WWW-Authenticate: Bearer` |
| Wrong email or password at login | `401` | `{"detail": "Incorrect email or password"}` (same message for an unknown email) |
| Refresh token invalid, expired or already used | `401` | `{"detail": "Invalid or expired refresh token"}` |
| Revocation store (Redis) unavailable | `503` | `{"detail": "Authentication service temporarily unavailable"}` |

A robust client refreshes once on `401`, retries the original request, and sends the user to the login screen if the refresh also fails.

### Example: sign-in session in Python

```python
import requests

BASE = "http://localhost:8000"

class Session:
    """Keeps the token pair and refreshes the access token once on a 401."""

    def __init__(self, email, password):
        self.email, self.password = email, password
        self.login()

    def login(self):
        r = requests.post(f"{BASE}/api/auth/login",
                          json={"email": self.email, "password": self.password})
        r.raise_for_status()
        self._store(r.json())

    def _store(self, tokens):
        self.access, self.refresh = tokens["access_token"], tokens["refresh_token"]

    def request(self, method, path, **kwargs):
        for attempt in (1, 2):
            headers = {"Authorization": f"Bearer {self.access}"}
            r = requests.request(method, f"{BASE}{path}", headers=headers, **kwargs)
            if r.status_code != 401 or attempt == 2:
                return r
            rr = requests.post(f"{BASE}/api/auth/refresh",
                               json={"refresh_token": self.refresh})
            if rr.status_code != 200:
                self.login()           # refresh token expired or used: sign in again
            else:
                self._store(rr.json())  # the old refresh token is revoked now
        return r

api = Session("ada@example.com", "correct horse battery")
print(api.request("GET", "/api/dashboard/overview").status_code)
```

---

## 3. Conventions: errors, rate limits, headers

### Error format

There are three body shapes. Check the status code first.

| Status | Body |
|--------|------|
| `401`, `403`, `429`, and every error on `/api/auth/*` | `{"detail": "<message>"}` |
| `422` from request validation (bad JSON, missing field, wrong type) | `{"detail": [{"type": "...", "loc": ["body", "field"], "msg": "...", "input": ...}]}` |
| Other `4xx`/`5xx` from the other endpoints | `{"detail": {"code": "<CODE>", "message": "<text>"}}` |

Examples:

```json
{"detail": "Could not validate credentials"}
```

```json
{"detail": [{"type": "missing", "loc": ["body", "password"], "msg": "Field required", "input": {"email": "a"}}]}
```

```json
{"detail": {"code": "ATTEMPT_NOT_FOUND", "message": "Attempt not found."}}
```

Upload errors add fields. For example `415 UNSUPPORTED_FORMAT` also carries `supported_formats`, and `413 FILE_TOO_LARGE` carries `max_size_bytes`.

A `422` can use either the list shape (validation) or the object shape (a domain rule, for example `INVALID_PLAN_REQUEST`). Handle both:

```python
def error_text(response):
    detail = response.json().get("detail")
    if isinstance(detail, dict):            # {"code", "message"}
        return f"{detail['code']}: {detail['message']}"
    if isinstance(detail, list):            # validation errors
        return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in detail)
    return str(detail)                      # plain string
```

A `503` that may succeed on retry carries a `Retry-After` header (seconds).

### Rate limiting

Requests are counted per client, which is the user when a valid access token is sent and the IP address otherwise, and per endpoint. Defaults (change with the `RATE_LIMIT_*` variables):

| Endpoint | Limit |
|----------|-------|
| `POST /api/auth/login` | 5/minute |
| `POST /api/auth/register` | 3/minute |
| `POST /api/auth/refresh` | 10/minute |
| `POST /api/materials/upload` | 5/minute |
| `POST /api/quizzes/generate` | 10/minute |
| `POST /api/attempts/{attempt_id}/answers` | 60/minute |
| `GET /api/gaps/analysis` | 20/minute |
| `POST /api/plans/generate` | 10/minute |
| `POST /api/assistant/sessions/{session_id}/messages` | 20/minute |
| Every other endpoint | 120/minute |
| `GET /health` | not limited |

Every response carries:

| Header | Meaning |
|--------|---------|
| `X-RateLimit-Limit` | Requests allowed in the window. |
| `X-RateLimit-Remaining` | Requests left in the window. |
| `X-RateLimit-Reset` | Seconds until the window resets. |

When you exceed the limit the API answers `429` with `Retry-After` (seconds):

```json
{"detail": "Rate limit exceeded. Try again in 42 seconds."}
```

```python
import time, requests

def call_with_backoff(method, url, **kwargs):
    for _ in range(3):
        r = requests.request(method, url, **kwargs)
        if r.status_code != 429:
            return r
        time.sleep(int(r.headers.get("Retry-After", "1")))
    return r
```

### Other behaviour worth knowing

- Gap, dashboard and teacher responses are sent with `Cache-Control: private, no-cache` (gap reports use `private, max-age=<seconds left>` while the stored report is fresh).
- Timestamps are ISO 8601. Query parameters `since` and `until` accept values with or without an offset; values without an offset are UTC.
- All ids are UUIDs, except task ids, which are strings of up to 64 characters.
- Request bodies reject unknown fields with `422`.
- CORS allows the origins in `CORS_ALLOWED_ORIGINS` only.

---

## 4. Common workflows

The calls below are in the order a client makes them. Each step names the endpoint; the full request and response for every endpoint is in [section 5](#5-endpoint-reference-with-examples). Read [section 6](#6-known-gaps-in-the-current-api) before building a client: a few steps of the end-to-end flow depend on data the API cannot create yet.

All Python snippets use this helper:

```python
import requests

BASE = "http://localhost:8000"
H = {"Authorization": "Bearer <access_token>"}

def call(method, path, **kwargs):
    r = requests.request(method, BASE + path, headers=H, **kwargs)
    return r
```

### 4.1 Student: from materials to a revision plan

```
upload material ─► (processing runs) ─► generate quiz ─► start attempt ─► submit answers
                                                                              │
              revision plan ◄─ gap analysis (stores a gap report) ◄───────────┘
                    │
        complete activities, re-plan (PUT), watch the dashboard
```

**Step 1. Upload materials.** `POST /api/materials/upload` (multipart). Allowed types: PDF, TXT, DOCX. `document_type` is `syllabus`, `notes` or `past_paper`. The response is `202` with the `document_id` and a `processing_job_id`; the file is processed in the background (text extraction, chunking, embeddings) and `status` is `processing` at that point.

**Step 2. Wait for processing.** Poll `GET /api/materials` until the document's `status` is `completed`, or `failed` with the reason in `processing_error`. `GET /api/tasks/{processing_job_id}` does not currently know upload jobs (see [section 6](#6-known-gaps-in-the-current-api)). A quiz request made before processing ends can fail with `422 INSUFFICIENT_CONTENT`.

**Step 3. Generate a quiz.** `POST /api/quizzes/generate` with the topic ids, a question count (1 to 100) and optional difficulty and question-type mixes. Each mix must add up to 1.0. The response is `201` with `quiz_id` and question previews (no answers). If fewer questions than requested could be made, the call still succeeds with `is_partial: true` and explains the shortfall in `warnings`, `failed_slots` and `skipped_topics`.

**Step 4. Start an attempt.** `POST /api/quizzes/{quiz_id}/attempts` returns `201` with `attempt_id` and the questions. If an attempt for that quiz is already in progress you get `200` and that attempt instead.

**Step 5. Submit answers.** `POST /api/attempts/{attempt_id}/answers` once per question, with `question_id` and `answer`:

| Question type | `answer` value |
|---------------|----------------|
| `multiple_choice` | Option key (`B`), also accepted: `b`, `B)`, `B.`, `Option B`, or the exact option text. Stored as the key. |
| `true_false` | `true`, `false`, `t`, `f`, `yes` or `no`, any case. Stored as `true` or `false`. |
| `short_answer` | Free text, up to the service limit. |

The response is `201` for a new answer and `200` when it replaced an earlier answer that had not been evaluated yet. With the default `EVALUATION_MODE=inline`, the answer is evaluated during the request, so this call is slow and `evaluation_status` is normally `completed` (`failed` if the models were unavailable; a failed answer can be resubmitted). With `EVALUATION_MODE=pending` the status stays `pending`. An evaluated answer cannot be changed (`409 ANSWER_ALREADY_EVALUATED`). Check `progress` (`answered` of `total`) to see how many questions are left. The attempt expires after `ATTEMPT_TIMEOUT_MINUTES` (default 120); further answers then return `409 ATTEMPT_EXPIRED`.

**Step 6. Read the attempt.** `GET /api/attempts/{attempt_id}` shows status, questions, `answered_question_ids` and `progress`. Per-answer `results` and `total_score` appear only when the attempt status is `completed`; see [section 6](#6-known-gaps-in-the-current-api).

**Step 7. Analyze gaps.** `GET /api/gaps/analysis` classifies each topic as `weak`, `medium` or `strong` from the evaluated answers, with explanations, misconceptions and recommendations. The unfiltered report is stored and reused for `GAP_REPORT_TTL_SECONDS` (default one hour) unless newer answers were evaluated; add `refresh=true` to recompute. Filtered requests (`topic_ids`, `since`, `until`, `completed_only`) are computed each time and not stored. The `cache` object in the response tells you which happened. `GET /api/gaps/trends` and `GET /api/gaps/topics/{topic_id}` give the trend view and one-topic detail.

**Step 8. Generate a revision plan.** `POST /api/plans/generate` needs a stored gap report (otherwise `404 GAP_REPORT_NOT_FOUND`), so call the unfiltered gap analysis first. Send `time_available` in minutes, and optionally `exam_date`, `start_date` and `daily_minutes`. The response is `201` with the plan and its dated `activities`.

**Step 9. Work through the plan.** `POST /api/plans/{plan_id}/activities/{activity_id}/complete` marks an activity done (optionally with actual `duration_minutes` and `notes`). When the last pending activity is completed the plan status becomes `completed`. After more quizzes, `PUT /api/plans/{plan_id}` re-plans the remaining work; send `{"reanalyze": true}` to run a new gap analysis first. Only `active` plans can be updated (`422 INVALID_PLAN_REQUEST` otherwise).

**Step 10. Track progress.** `GET /api/dashboard/overview`, `/topics`, `/trends` and `/insights` read the same data as charts and ranked messages. They take the same optional filters.

### 4.2 Student: ask the assistant

1. `POST /api/assistant/sessions` starts a session. Send `{"topic_id": "..."}` to focus it on one of your topics, or no body for a general session.
2. `POST /api/assistant/sessions/{session_id}/messages` with `{"question": "..."}` (1 to 2000 characters). The answer comes from your own materials and includes `citations`. When the materials do not contain the answer, `answer_available` is `false` and `answer` says so; this is a `201`, not an error. A failed call stores nothing.
3. `GET /api/assistant/sessions/{session_id}/messages` returns the history, oldest first. Use `?limit=N` for the newest N messages.
4. `GET /api/assistant/sessions` lists your sessions, newest first, with `topic_id`, `limit` (1 to 200) and `offset`.

### 4.3 Teacher: set up a class and read analytics

1. Register with `"role": "teacher"` and log in.
2. `POST /api/teacher/classes` creates a class. Names are unique per teacher, ignoring case (`409 CLASS_NAME_TAKEN`).
3. `POST /api/teacher/classes/{class_id}/enroll` with `student_ids` and/or `emails` (up to 100 references in total). Students must already have registered with the `student` role. The call is idempotent; each reference gets an outcome of `enrolled`, `already_enrolled`, `not_found` or `not_a_student`.
4. `GET /api/teacher/classes/{class_id}/students` lists enrolled students (identity only, no scores).
5. Read analytics once students have quiz data:
   - `/analytics`: class overview and per-topic mastery.
   - `/weak-topics`: topics where at least half the students with data are weak.
   - `/reports`: the full report. `include_flagged=true` (default) adds the individual students who are struggling; `include_flagged=false` returns a report with no individual data.

Privacy rules: `/analytics` and `/weak-topics` never contain student ids, names, emails or per-student scores. Statistics for a topic with too few students are suppressed (`suppressed: true`, values `null`; the minimum is returned as `privacy.min_students_for_topic_stats`). Topics are matched across students by normalized name, and `topic_key` is the identifier in these responses.

### 4.4 Background tasks: status and cancellation

`GET /api/tasks/{task_id}` returns the state of a background task you own and `POST /api/tasks/{task_id}/cancel` cancels it. A task id that is unknown, expired or belongs to someone else returns `404 TASK_NOT_FOUND` (the same response for all three, so ids cannot be probed).

| `state` | Meaning |
|---------|---------|
| `pending` | Queued (also shown for ids the worker has not picked up yet). |
| `started` | A worker picked it up. |
| `progress` | Running; `progress` holds `percent`, `step`, `message`. |
| `retry` | A temporary failure; it will be retried with backoff. |
| `success` | Done; `result` holds the task's JSON result, `progress.percent` is 100. |
| `failure` | Failed; `error` holds a user-safe message. |
| `revoked` | Cancelled. |

`ready` is `true` for `success`, `failure` and `revoked`. Poll until `ready`:

```python
import time

def wait_for_task(task_id, every=2.0, timeout=600):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = call("GET", f"/api/tasks/{task_id}")
        r.raise_for_status()
        status = r.json()
        if status["ready"]:
            return status
        time.sleep(every)
    raise TimeoutError(task_id)
```

Cancelling a queued task drops it and cancelling a running task terminates it. `cancelled` is `false` in the response when the task had already finished. Cancelling twice is harmless.

---

## 5. Endpoint reference with examples

37 operations on 33 paths. The tables list the status codes each endpoint declares. Every protected endpoint can also return `401` and `429` (see [section 3](#3-conventions-errors-rate-limits-headers)), and `422` for a malformed request, so those are not repeated unless they have a special meaning.

| Group | Endpoints |
|-------|-----------|
| [System](#51-system) | `GET /health`, `GET /health/ready` |
| [Auth](#52-auth) | `POST /api/auth/register`, `/login`, `/refresh`, `/logout` |
| [Materials](#53-materials) | `POST /api/materials/upload`, `GET /api/materials` |
| [Quizzes](#54-quizzes) | `POST /api/quizzes/generate`, `POST /api/quizzes/{quiz_id}/attempts` |
| [Attempts](#55-attempts) | `GET /api/attempts/{attempt_id}`, `POST /api/attempts/{attempt_id}/answers` |
| [Gaps](#56-gap-analysis) | `GET /api/gaps/analysis`, `/trends`, `/topics/{topic_id}` |
| [Plans](#57-revision-plans) | `POST /api/plans/generate`, `GET /api/plans`, `GET`/`PUT /api/plans/{plan_id}`, `POST /api/plans/{plan_id}/activities/{activity_id}/complete` |
| [Assistant](#58-assistant) | `POST`/`GET /api/assistant/sessions`, `POST`/`GET /api/assistant/sessions/{session_id}/messages` |
| [Dashboard](#59-dashboard) | `GET /api/dashboard/overview`, `/topics`, `/trends`, `/insights` |
| [Teacher](#510-teacher) | `POST`/`GET /api/teacher/classes`, `POST .../enroll`, `GET .../students`, `.../analytics`, `.../weak-topics`, `.../reports` |
| [Tasks](#511-tasks) | `GET /api/tasks/{task_id}`, `POST /api/tasks/{task_id}/cancel` |

Setup used by all Python examples:

```python
import requests

BASE = "http://localhost:8000"
H = {"Authorization": "Bearer <access_token>"}
```

### 5.1 System

#### `GET /health`

No token, not rate limited. Returns `200`.

```bash
curl http://localhost:8000/health
```

```python
print(requests.get(f"{BASE}/health").json())
```

```json
{"status": "healthy", "version": "1.0.0"}
```

This is a liveness check only. It does not test any dependency.

#### `GET /health/ready`

Readiness check for load balancers and deployment scripts. No token, not rate limited. It checks the database, Redis and the vector database concurrently, each with a short timeout (`HEALTH_CHECK_TIMEOUT_SECONDS`, default 2).

Status: `200` when every required dependency works (`status` is `ready`, or `degraded` when Redis is down or a circuit breaker is open), `503` when the database or vector database fails (`status` is `not_ready`).

```bash
curl http://localhost:8000/health/ready
```

```python
r = requests.get(f"{BASE}/health/ready")
print(r.status_code, r.json()["status"])
```

```json
{
  "status": "ready",
  "version": "1.0.0",
  "checks": {
    "database": {"status": "ok", "required": true, "latency_ms": 2.1},
    "redis": {"status": "ok", "required": false, "latency_ms": 0.8},
    "vector_db": {"status": "ok", "required": true, "latency_ms": 3.4}
  },
  "circuit_breakers": {}
}
```

The body never contains connection details or error messages. A failed check has `"status": "down"` and a short `reason` such as `timeout`.

---

### 5.2 Auth

None of the auth errors use the `{code, message}` shape; they use `{"detail": "<message>"}`.

#### `POST /api/auth/register`

Creates a `student` or `teacher` account. No token needed. Rate limit 3/minute.

| Field | Type | Rules |
|-------|------|-------|
| `email` | string | Valid email, up to 255 characters. Stored in lower case. Must be unique. |
| `password` | string | At least 8 characters and at most 72 bytes when UTF-8 encoded. |
| `full_name` | string | 1 to 255 characters. Control characters are removed and HTML is escaped. |
| `role` | string | `student` (default) or `teacher`. `admin` is rejected with `422`. |

Status: `201` created, `409` email already registered (`{"detail": "Email already registered"}`), `422` invalid body, `429`.

```bash
curl -X POST $BASE/api/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email":"ada@example.com","password":"correct horse battery","full_name":"Ada Lovelace","role":"student"}'
```

```python
r = requests.post(f"{BASE}/api/auth/register", json={
    "email": "ada@example.com",
    "password": "correct horse battery",
    "full_name": "Ada Lovelace",
    "role": "student",
})
print(r.status_code, r.json())
```

```json
{
  "id": "3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34",
  "email": "ada@example.com",
  "full_name": "Ada Lovelace",
  "role": "student",
  "created_at": "2025-05-01T09:30:00Z"
}
```

#### `POST /api/auth/login`

Exchanges email and password for a token pair. No token needed. Rate limit 5/minute.

Status: `200`, `401` wrong email or password (the message is the same for an unknown email), `422`, `429`.

```bash
curl -X POST $BASE/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"ada@example.com","password":"correct horse battery"}'
```

```python
r = requests.post(f"{BASE}/api/auth/login",
                  json={"email": "ada@example.com", "password": "correct horse battery"})
tokens = r.json()
H = {"Authorization": f"Bearer {tokens['access_token']}"}
```

```json
{
  "access_token": "<jwt access token>",
  "refresh_token": "<jwt refresh token>",
  "token_type": "bearer",
  "expires_in": 1800
}
```

`expires_in` is the access token lifetime in seconds.

#### `POST /api/auth/refresh`

Exchanges a refresh token for a new pair. The refresh token you send is revoked. No `Authorization` header needed. Rate limit 10/minute.

Status: `200`, `401` the refresh token is invalid, expired or already used, `503` the revocation store is unavailable, `422`, `429`.

```bash
curl -X POST $BASE/api/auth/refresh \
  -H "Content-Type: application/json" \
  -d '{"refresh_token":"<refresh_token>"}'
```

```python
r = requests.post(f"{BASE}/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
tokens = r.json()   # keep the new refresh_token; the old one no longer works
```

Response: same shape as login.

#### `POST /api/auth/logout`

Revokes the access token in the `Authorization` header and, if given and valid for the same user, the refresh token. Requires a token. The body is optional. An unusable refresh token in the body is ignored.

Status: `204` (empty body), `401`, `503` the revocation store is unavailable, `422`.

```bash
curl -X POST $BASE/api/auth/logout \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"refresh_token":"<refresh_token>"}'
```

```python
r = requests.post(f"{BASE}/api/auth/logout", headers=H,
                  json={"refresh_token": tokens["refresh_token"]})
assert r.status_code == 204
```

---

### 5.3 Materials

#### `POST /api/materials/upload`

Uploads a study material and queues it for processing. Multipart form. Rate limit 5/minute.

| Form field | Required | Description |
|------------|----------|-------------|
| `file` | yes | PDF, TXT or DOCX, up to `MAX_UPLOAD_SIZE_MB` (default 50). |
| `document_type` | yes | `syllabus`, `notes` or `past_paper`. |
| `metadata` | no | A JSON object as a string, up to 10 KB. Strings in it are sanitized. |

Status: `202` accepted, `413` file too large, `415` unsupported format or MIME type, `422` empty, malformed or mislabelled file or invalid `metadata`, `503` storage or processing queue unavailable.

Error `detail` codes: `UNSUPPORTED_FORMAT`, `UNSUPPORTED_MIME_TYPE` (both add `supported_formats`), `FILE_TOO_LARGE` (adds `max_size_bytes`), `INVALID_FILENAME`, `EMPTY_FILE`, `CONTENT_MISMATCH`, `INVALID_ENCODING`, `MALFORMED_FILE`, `INVALID_METADATA`, `STORAGE_UNAVAILABLE`, `DOCUMENT_NOT_SAVED`, `PROCESSING_UNAVAILABLE` (adds `document_id`: the file is saved but could not be queued).

```bash
curl -X POST $BASE/api/materials/upload \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@cell-biology-notes.pdf" \
  -F "document_type=notes" \
  -F 'metadata={"course":"Biology 10"}'
```

```python
with open("cell-biology-notes.pdf", "rb") as f:
    r = requests.post(
        f"{BASE}/api/materials/upload", headers=H,
        files={"file": ("cell-biology-notes.pdf", f, "application/pdf")},
        data={"document_type": "notes", "metadata": '{"course": "Biology 10"}'},
    )
print(r.status_code, r.json())
```

```json
{
  "document_id": "5e1d9a2c-8f3b-4c7a-b6d0-1a2b3c4d5e6f",
  "processing_job_id": "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d",
  "status": "processing",
  "file_name": "cell-biology-notes.pdf",
  "file_size": 482113,
  "mime_type": "application/pdf",
  "document_type": "notes",
  "uploaded_at": "2025-05-01T09:30:00Z"
}
```

Error example:

```json
{"detail": {"code": "UNSUPPORTED_FORMAT", "message": "Unsupported file format.", "supported_formats": ["pdf", "txt", "docx"]}}
```

(The `message` text and the exact list come from the server.)

---

#### `GET /api/materials`

Lists the current user's uploads, newest first, with the processing status of each. Query parameter `limit` (1 to 200, default 100).

Status: `200`, `401` not signed in, `422` invalid `limit`.

```bash
curl "$BASE/api/materials?limit=50" -H "Authorization: Bearer $TOKEN"
```

```json
{
  "documents": [
    {
      "document_id": "5e1d9a2c-8f3b-4c7a-b6d0-1a2b3c4d5e6f",
      "status": "failed",
      "file_name": "scanned-notes.pdf",
      "file_size": 2196026,
      "mime_type": "application/pdf",
      "document_type": "notes",
      "processing_error": "No text could be found in this document.",
      "uploaded_at": "2025-05-01T09:30:00Z",
      "processed_at": null
    }
  ]
}
```

`status` is `processing`, `completed` or `failed`. `processing_error` is set only when `status` is `failed`.

---

### 5.4 Quizzes

#### `POST /api/quizzes/generate`

Generates a quiz from your own materials for the given topics. Rate limit 10/minute. The call runs the AI generation inside the request, so expect several seconds.

| Field | Type | Rules |
|-------|------|-------|
| `topic_ids` | array of UUID | Required, 1 to 50 topics, duplicates removed. Must be your topics. |
| `question_count` | integer | Required, 1 to 100. |
| `difficulty_distribution` | object | Keys `easy`, `medium`, `hard`; values 0 to 1 that add up to 1.0. Default `{"medium": 1.0}`. |
| `question_type_distribution` | object | Keys `multiple_choice`, `short_answer`, `true_false`; values add up to 1.0. Default 0.6 / 0.3 / 0.1. |
| `proportional_coverage` | boolean | Spread questions over topics in proportion to their content. Default `true`. |
| `exclude_seen_questions` | boolean | Avoid questions you already answered. Default `true`. |
| `title` | string | Optional, up to 255 characters. |

Status: `201` created (also when only some questions could be made), `404 TOPICS_NOT_FOUND`, `422` (`INSUFFICIENT_CONTENT`, `INVALID_QUIZ_CONFIGURATION`, or validation errors such as distributions that do not add up to 1.0), `503 QUIZ_GENERATION_UNAVAILABLE` (with `Retry-After` when a retry may help).

```bash
curl -X POST $BASE/api/quizzes/generate \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{
    "topic_ids": ["7c9e6679-7425-40de-944b-e07fc1f90ae7"],
    "question_count": 10,
    "difficulty_distribution": {"easy": 0.3, "medium": 0.5, "hard": 0.2},
    "question_type_distribution": {"multiple_choice": 0.6, "short_answer": 0.3, "true_false": 0.1},
    "title": "Cell biology check"
  }'
```

```python
r = requests.post(f"{BASE}/api/quizzes/generate", headers=H, json={
    "topic_ids": ["7c9e6679-7425-40de-944b-e07fc1f90ae7"],
    "question_count": 10,
    "difficulty_distribution": {"easy": 0.3, "medium": 0.5, "hard": 0.2},
    "question_type_distribution": {"multiple_choice": 0.6, "short_answer": 0.3, "true_false": 0.1},
    "title": "Cell biology check",
})
quiz = r.json()
print(quiz["quiz_id"], quiz["generated_question_count"], quiz["is_partial"])
```

```json
{
  "quiz_id": "2b1a0f9e-8d7c-4b6a-9594-837261504f3e",
  "title": "Cell biology check",
  "requested_question_count": 10,
  "generated_question_count": 9,
  "is_partial": true,
  "warnings": ["Only 9 of 10 questions could be generated."],
  "questions": [
    {
      "id": "0b8f3c52-1a7d-4e6b-8c43-9d2e5f7a1b60",
      "question_type": "multiple_choice",
      "difficulty": "medium",
      "topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
      "question_text": "Which organelle makes proteins?",
      "options": {"A": "Nucleus", "B": "Ribosome", "C": "Vacuole"},
      "citations": [
        {"document_id": "c0ffee00-1111-4222-8333-444455556666",
         "file_name": "cell-biology.pdf", "chunk_index": 12,
         "snippet": "Ribosomes assemble proteins..."}
      ]
    }
  ],
  "failed_slots": [],
  "skipped_topics": [],
  "source_document_ids": ["c0ffee00-1111-4222-8333-444455556666"]
}
```

The questions never include `correct_answer`, `model_answer`, `explanation` or key points. `options` is only present for `multiple_choice`.

#### `POST /api/quizzes/{quiz_id}/attempts`

Starts an attempt at one of your quizzes. No body.

Status: `201` a new attempt, `200` your attempt that is already in progress for this quiz, `404 QUIZ_NOT_FOUND`, `409 QUIZ_EMPTY`, `503 ATTEMPT_UNAVAILABLE`.

```bash
curl -X POST $BASE/api/quizzes/2b1a0f9e-8d7c-4b6a-9594-837261504f3e/attempts \
  -H "Authorization: Bearer $TOKEN"
```

```python
quiz_id = "2b1a0f9e-8d7c-4b6a-9594-837261504f3e"
r = requests.post(f"{BASE}/api/quizzes/{quiz_id}/attempts", headers=H)
attempt = r.json()
print(r.status_code, attempt["attempt_id"], attempt["progress"])
```

```json
{
  "attempt_id": "9f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a",
  "quiz_id": "2b1a0f9e-8d7c-4b6a-9594-837261504f3e",
  "quiz_title": "Cell biology check",
  "status": "in_progress",
  "attempt_number": 1,
  "started_at": "2025-05-01T09:00:00Z",
  "completed_at": null,
  "expires_at": null,
  "end_reason": null,
  "questions": [
    {
      "id": "0b8f3c52-1a7d-4e6b-8c43-9d2e5f7a1b60",
      "question_type": "multiple_choice",
      "difficulty": "medium",
      "topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
      "question_text": "Which organelle makes proteins?",
      "options": {"A": "Nucleus", "B": "Ribosome", "C": "Vacuole"},
      "citations": []
    }
  ],
  "answered_question_ids": [],
  "progress": {"answered": 0, "total": 1},
  "total_score": null,
  "results": null
}
```

`expires_at` is set while the attempt is in progress and a time limit applies (see `ATTEMPT_TIMEOUT_MINUTES`).

---

### 5.5 Attempts

#### `GET /api/attempts/{attempt_id}`

Returns one of your attempts. In-progress attempts never expose correct answers or feedback. `results` (score, feedback, citations per answer) and `total_score` are filled only when `status` is `completed`. Reading an in-progress attempt past its time limit marks it `abandoned` with `end_reason: "expired"`.

Status: `200`, `404 ATTEMPT_NOT_FOUND`, `503 ATTEMPT_UNAVAILABLE`.

```bash
curl $BASE/api/attempts/9f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a \
  -H "Authorization: Bearer $TOKEN"
```

```python
attempt_id = "9f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a"
r = requests.get(f"{BASE}/api/attempts/{attempt_id}", headers=H)
print(r.json()["progress"])
```

Response: same shape as the start-attempt response above. Status values: `in_progress`, `completed`, `abandoned`. For a completed attempt each `results` item looks like:

```json
{
  "question_id": "0b8f3c52-1a7d-4e6b-8c43-9d2e5f7a1b60",
  "student_answer": "B",
  "submitted_at": "2025-05-01T09:05:00Z",
  "score": 1.0,
  "is_correct": true,
  "feedback": "Correct. Ribosomes assemble proteins.",
  "confidence": 0.92,
  "citations": [],
  "evaluated_at": "2025-05-01T09:05:04Z"
}
```

`is_correct` is `true` only for full credit (`score` 1.0). Partial credit gives a `score` below 1.0 and `is_correct: false`.

#### `POST /api/attempts/{attempt_id}/answers`

Stores your answer to one question of an in-progress attempt. Rate limit 60/minute.

| Field | Type | Rules |
|-------|------|-------|
| `question_id` | UUID | Must be a question of the attempt's quiz. |
| `answer` | string | Multiple choice: option key (`B`). True/false: `true`/`false`. Short answer: free text, up to 5000 characters after trimming. See [step 5](#41-student-from-materials-to-a-revision-plan) for accepted spellings. |

Status: `201` new answer, `200` an unevaluated answer was replaced, `404` (`ATTEMPT_NOT_FOUND`, `QUESTION_NOT_IN_QUIZ`), `409` (`ATTEMPT_EXPIRED`, `ATTEMPT_NOT_IN_PROGRESS`, `ANSWER_ALREADY_EVALUATED`, `QUIZ_EMPTY`), `422 INVALID_ANSWER_FORMAT`, `503 ATTEMPT_UNAVAILABLE`.

```bash
curl -X POST $BASE/api/attempts/9f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a/answers \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question_id":"0b8f3c52-1a7d-4e6b-8c43-9d2e5f7a1b60","answer":"B"}'
```

```python
r = requests.post(f"{BASE}/api/attempts/{attempt_id}/answers", headers=H, json={
    "question_id": "0b8f3c52-1a7d-4e6b-8c43-9d2e5f7a1b60",
    "answer": "B",
})
print(r.status_code, r.json()["evaluation_status"], r.json()["progress"])
```

```json
{
  "answer_id": "e4d3c2b1-0000-4000-8000-0000000000aa",
  "attempt_id": "9f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a",
  "question_id": "0b8f3c52-1a7d-4e6b-8c43-9d2e5f7a1b60",
  "answer": "B",
  "submitted_at": "2025-05-01T09:05:00Z",
  "evaluation_status": "completed",
  "progress": {"answered": 3, "total": 10},
  "updated": false
}
```

`answer` is the normalized value as stored. `updated` is `true` when this call replaced an earlier answer. `evaluation_status` is `pending`, `completed` or `failed`. The response never contains the correct answer or the score; the score appears in `GET /api/attempts/{attempt_id}` once the attempt is completed.

---

### 5.6 Gap analysis

All three endpoints need a token and return only your own data. Shared query filters (all optional):

| Parameter | Description |
|-----------|-------------|
| `topic_ids` | Repeat the parameter for several topics (at most 50): `?topic_ids=<id1>&topic_ids=<id2>`. |
| `since`, `until` | ISO 8601, inclusive, on the attempt time. `since` after `until` gives `422 INVALID_GAP_REQUEST`. |
| `completed_only` | Only completed attempts. Default `false`. |

Errors on all three: `404 TOPICS_NOT_FOUND` (none of the requested topics is yours), `422 INVALID_GAP_REQUEST` (invalid filters; malformed UUIDs or dates give the standard validation `422`), `503 GAP_ANALYSIS_UNAVAILABLE` (with `Retry-After` when a retry may help).

#### `GET /api/gaps/analysis`

Your gap report: topic scores with a `weak` / `medium` / `strong` / `insufficient_data` level, evidence, explanations, trends, misconceptions of weak topics, cross-topic patterns, conceptual gaps and recommendations. Extra parameter `refresh=true` recomputes the report instead of reusing the stored one. Rate limit 20/minute.

The report without filters is stored (it is what `POST /api/plans/generate` plans from). Reports with filters are computed on every request and not stored.

```bash
curl "$BASE/api/gaps/analysis" -H "Authorization: Bearer $TOKEN"
curl "$BASE/api/gaps/analysis?refresh=true&completed_only=true" -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/gaps/analysis", headers=H, params={"refresh": "true"})
data = r.json()
print(data["report"]["summary"]["weak"], data["cache"]["source"])
for t in data["report"]["topics"]:
    print(t["topic_name"], t["level"], t["score_pct"])
```

Response (shortened; nested items in `topics`, `recommendations` and the other lists are plain JSON objects whose full keys are in `/openapi.json` and the response of a real call):

```json
{
  "report": {
    "version": 1,
    "user_id": "3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34",
    "generated_at": "2025-05-01T10:00:00+00:00",
    "filters": {"topic_ids": null, "since": null, "until": null, "completed_only": false},
    "has_data": true,
    "summary": {
      "topics": 3, "answers": 24, "attempts": 3,
      "weak": 1, "medium": 1, "strong": 1, "insufficient_data": 0,
      "overall_score_pct": 62.5,
      "misconceptions": 2, "cross_topic_patterns": 1, "conceptual_gaps": 1,
      "recommendations": 3, "high_priority_recommendations": 1
    },
    "weak_topic_ids": ["7c9e6679-7425-40de-944b-e07fc1f90ae7"],
    "medium_topic_ids": [],
    "strong_topic_ids": [],
    "insufficient_topic_ids": [],
    "overall_trend": {"direction": "improving", "n_points": 3, "slope": 6.1},
    "topics": [
      {
        "topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
        "topic_name": "Cell biology",
        "level": "weak",
        "score_pct": 41.7,
        "answered": 8,
        "low_confidence": false,
        "explanation": "...",
        "evidence": [{"answer_id": "...", "question_id": "...", "attempt_id": "...", "score": 0.0}],
        "trend": {"direction": "stable", "n_points": 2},
        "misconceptions": []
      }
    ],
    "cross_topic_patterns": [],
    "conceptual_gaps": [],
    "recommendations": [],
    "warnings": []
  },
  "cache": {
    "cached": false,
    "source": "computed",
    "gap_report_id": "c1d2e3f4-0000-4000-8000-0000000000bb",
    "generated_at": "2025-05-01T10:00:00Z",
    "expires_at": "2025-05-01T11:00:00Z"
  }
}
```

`cache.source` is `cache` (a stored report was reused), `computed` (analysed and stored) or `uncached` (filtered, not stored). `has_data` is `false` when you have no evaluated answers yet.

#### `GET /api/gaps/trends`

Per-topic and overall performance trends. No AI call, nothing stored. Without `topic_ids`, every topic with evaluated answers is included. `refresh` is not accepted here.

```bash
curl "$BASE/api/gaps/trends?since=2025-04-01T00:00:00Z" -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/gaps/trends", headers=H, params={"since": "2025-04-01T00:00:00Z"})
for t in r.json()["topics"]:
    print(t["topic_name"], t["level"], (t["trend"] or {}).get("direction"))
```

```json
{
  "generated_at": "2025-05-01T10:05:00Z",
  "filters": {"topic_ids": null, "since": "2025-04-01T00:00:00Z", "until": null, "completed_only": false},
  "topics": [
    {"topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "topic_name": "Cell biology",
     "level": "weak", "score_pct": 41.7, "answered": 8,
     "trend": {"direction": "improving", "n_points": 3, "slope": 6.1, "r_squared": 0.9,
               "first_score": 30.0, "last_score": 41.7, "change": 11.7, "recent_scores": [30.0, 35.0, 41.7]}}
  ],
  "overall_trend": {"direction": "improving", "n_points": 3},
  "warnings": []
}
```

Trend `direction` is `improving`, `declining`, `stable` or `insufficient_data`.

#### `GET /api/gaps/topics/{topic_id}`

Gap details of one topic: its report entry and the recommendations, patterns and conceptual gaps that involve it. It is taken from the fresh stored report when that contains the topic; otherwise it is computed for this topic alone and not stored. Takes no query parameters.

```bash
curl $BASE/api/gaps/topics/7c9e6679-7425-40de-944b-e07fc1f90ae7 -H "Authorization: Bearer $TOKEN"
```

```python
topic_id = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
r = requests.get(f"{BASE}/api/gaps/topics/{topic_id}", headers=H)
print(r.json()["topic"]["level"])
```

```json
{
  "topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
  "topic": {"topic_name": "Cell biology", "level": "weak", "score_pct": 41.7, "misconceptions": []},
  "recommendations": [],
  "cross_topic_patterns": [],
  "conceptual_gaps": [],
  "warnings": [],
  "cache": {"cached": true, "source": "cache", "gap_report_id": "c1d2e3f4-0000-4000-8000-0000000000bb",
            "generated_at": "2025-05-01T10:00:00Z", "expires_at": "2025-05-01T11:00:00Z"}
}
```

---

### 5.7 Revision plans

A plan belongs to its user; another user's plan or activity id returns `404`. Request bodies reject unknown fields.

Error codes shared by the plan endpoints: `404` (`PLAN_NOT_FOUND`, `GAP_REPORT_NOT_FOUND`, `ACTIVITY_NOT_FOUND`), `422 INVALID_PLAN_REQUEST`, `503 PLAN_SERVICE_UNAVAILABLE`.

#### `POST /api/plans/generate`

Generates and stores a plan from a gap report. Rate limit 10/minute.

| Field | Type | Rules |
|-------|------|-------|
| `time_available` | integer | Required. Total study minutes, 1 to 100000. |
| `gap_report_id` | UUID | Optional. Default: your latest gap report. |
| `exam_date` | date `YYYY-MM-DD` | Optional. Nothing is scheduled after it. |
| `start_date` | date | Optional. Default: today. |
| `daily_minutes` | integer | Optional daily limit, 1 to 1440. |

Status: `201`, `404 GAP_REPORT_NOT_FOUND` (no stored gap report: call `GET /api/gaps/analysis` first), `422`, `503`.

```bash
curl -X POST $BASE/api/plans/generate \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"time_available":600,"exam_date":"2025-06-01","start_date":"2025-05-01","daily_minutes":90}'
```

```python
r = requests.post(f"{BASE}/api/plans/generate", headers=H, json={
    "time_available": 600, "exam_date": "2025-06-01",
    "start_date": "2025-05-01", "daily_minutes": 90,
})
plan = r.json()
print(plan["id"], plan["progress"], len(plan["activities"]))
```

```json
{
  "id": "a0b1c2d3-0000-4000-8000-0000000000cc",
  "user_id": "3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34",
  "gap_report_id": "c1d2e3f4-0000-4000-8000-0000000000bb",
  "status": "active",
  "revision": 1,
  "total_minutes": 600,
  "estimated_completion_date": "2025-05-20",
  "created_at": "2025-05-01T10:10:00Z",
  "updated_at": "2025-05-01T10:10:00Z",
  "plan": {"version": 1, "revision": 1, "topics": [], "schedule": [], "checkpoints": [], "progress": {}, "history": []},
  "activities": [
    {
      "id": "f1e2d3c4-0000-4000-8000-0000000000dd",
      "plan_id": "a0b1c2d3-0000-4000-8000-0000000000cc",
      "topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
      "topic_name": "Cell biology",
      "activity_type": "study",
      "kind": "activity",
      "title": "Study: Cell biology",
      "description": "Read the sections on ribosomes and protein synthesis.",
      "scheduled_date": "2025-05-02",
      "estimated_minutes": 45,
      "duration_minutes": 45,
      "status": "pending",
      "completed": false,
      "completed_at": null,
      "notes": null,
      "revision": 1,
      "session_id": null,
      "activity_ref": null,
      "repetition": 0,
      "citations": []
    }
  ],
  "progress": {"total": 12, "completed": 0, "pending": 12},
  "warnings": [],
  "changes": null
}
```

`activity_type` is `study`, `review` or `practice`. `kind` is `activity` or `spaced_review`. Activity `status` is `pending`, `unscheduled` (no date, did not fit before the exam) or `completed`. The `plan` object holds the stored plan data (topics with minutes and priority, schedule, checkpoints, progress, history).

#### `GET /api/plans`

Your plans, newest first, without activities. Optional `status=active|completed|abandoned`.

```bash
curl "$BASE/api/plans?status=active" -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/plans", headers=H, params={"status": "active"})
for p in r.json()["plans"]:
    print(p["id"], p["status"], p["topic_count"])
```

```json
{
  "plans": [
    {
      "id": "a0b1c2d3-0000-4000-8000-0000000000cc",
      "gap_report_id": "c1d2e3f4-0000-4000-8000-0000000000bb",
      "status": "active",
      "revision": 1,
      "total_minutes": 600,
      "estimated_completion_date": "2025-05-20",
      "created_at": "2025-05-01T10:10:00Z",
      "updated_at": "2025-05-01T10:10:00Z",
      "exam_date": "2025-06-01",
      "topic_count": 3,
      "progress": {"completed_activities": 0, "completed_minutes": 0, "remaining_minutes": 600}
    }
  ]
}
```

#### `GET /api/plans/{plan_id}`

One plan with its activities (sorted by date, unscheduled last). Response: same shape as `POST /api/plans/generate`.

```bash
curl $BASE/api/plans/a0b1c2d3-0000-4000-8000-0000000000cc -H "Authorization: Bearer $TOKEN"
```

```python
plan_id = "a0b1c2d3-0000-4000-8000-0000000000cc"
plan = requests.get(f"{BASE}/api/plans/{plan_id}", headers=H).json()
```

#### `PUT /api/plans/{plan_id}`

Re-plans the remaining (not completed) work of an active plan. Completed activities are kept. The body and every field are optional; no body or `{}` re-plans from your latest gap report with the remaining budget.

| Field | Type | Rules |
|-------|------|-------|
| `gap_report_id` | UUID | Plan from this report instead of the latest. |
| `reanalyze` | boolean | Run a new gap analysis first. Default `false`. |
| `time_available` | integer | Remaining minutes, 0 to 100000. Default: budget minus completed minutes. |
| `exam_date`, `start_date` | date | Default: the plan's values. |
| `daily_minutes` | integer | 1 to 1440. Default: the plan's value. |

Status: `200`, `404`, `422 INVALID_PLAN_REQUEST` (also when the plan is not `active`), `503`. The response is a plan like above, with `changes` set to the change record.

```bash
curl -X PUT $BASE/api/plans/a0b1c2d3-0000-4000-8000-0000000000cc \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"reanalyze":true,"time_available":300,"daily_minutes":60}'
```

```python
r = requests.put(f"{BASE}/api/plans/{plan_id}", headers=H,
                 json={"reanalyze": True, "time_available": 300, "daily_minutes": 60})
print(r.json()["changes"])
```

```json
{
  "id": "a0b1c2d3-0000-4000-8000-0000000000cc",
  "status": "active",
  "revision": 2,
  "changes": {
    "revision": 2,
    "updated_at": "2025-05-10T08:00:00+00:00",
    "gap_report_id": {"from": "c1d2e3f4-0000-4000-8000-0000000000bb", "to": "c1d2e3f4-0000-4000-8000-0000000000ee"},
    "completed_activities": 4,
    "completed_minutes": 180,
    "remaining_minutes": 300,
    "replaced_pending": 8,
    "new_sessions": 6,
    "topics_added": [],
    "topics_removed": [],
    "topic_changes": []
  }
}
```

(The response also contains all the other plan fields; only the changed ones are shown.)

#### `POST /api/plans/{plan_id}/activities/{activity_id}/complete`

Marks an activity done. The body is optional.

| Field | Type | Rules |
|-------|------|-------|
| `duration_minutes` | integer | Actual minutes spent, 0 to 1440. Replaces the estimate. |
| `notes` | string | Up to 2000 characters. |

Completing an already completed activity changes nothing and returns `already_completed: true`. When the last pending activity is done the plan status becomes `completed`.

Status: `200`, `404 PLAN_NOT_FOUND` / `ACTIVITY_NOT_FOUND`, `422`, `503`.

```bash
curl -X POST $BASE/api/plans/a0b1c2d3-0000-4000-8000-0000000000cc/activities/f1e2d3c4-0000-4000-8000-0000000000dd/complete \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"duration_minutes":25,"notes":"Reviewed chapter 3."}'
```

```python
activity_id = "f1e2d3c4-0000-4000-8000-0000000000dd"
r = requests.post(f"{BASE}/api/plans/{plan_id}/activities/{activity_id}/complete",
                  headers=H, json={"duration_minutes": 25, "notes": "Reviewed chapter 3."})
print(r.json()["plan_status"], r.json()["pending_count"])
```

```json
{
  "activity": {
    "id": "f1e2d3c4-0000-4000-8000-0000000000dd",
    "plan_id": "a0b1c2d3-0000-4000-8000-0000000000cc",
    "topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
    "topic_name": "Cell biology",
    "activity_type": "study",
    "kind": "activity",
    "title": "Study: Cell biology",
    "description": "Read the sections on ribosomes and protein synthesis.",
    "scheduled_date": "2025-05-02",
    "estimated_minutes": 45,
    "duration_minutes": 25,
    "status": "completed",
    "completed": true,
    "completed_at": "2025-05-02T17:20:00Z",
    "notes": "Reviewed chapter 3.",
    "revision": 1,
    "session_id": null,
    "activity_ref": null,
    "repetition": 0,
    "citations": []
  },
  "plan_status": "active",
  "pending_count": 11,
  "already_completed": false
}
```

---

### 5.8 Assistant

The assistant answers from your own materials and cites them. Sessions are private to their owner; another user's session id returns `404`. Request bodies reject unknown fields.

Error codes: `404 ASSISTANT_NOT_FOUND` (session or topic missing or not yours), `409 SESSION_ENDED`, `422 INVALID_ASSISTANT_REQUEST` (for example a blank question), `503 ASSISTANT_UNAVAILABLE` (with `Retry-After` when a retry may help; nothing is stored for a failed question).

#### `POST /api/assistant/sessions`

Starts a session. The body is optional.

| Field | Type | Rules |
|-------|------|-------|
| `topic_id` | UUID or null | Focus the session on one of your topics. |

Status: `201`, `404` unknown topic, `422`, `503`.

```bash
curl -X POST $BASE/api/assistant/sessions \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"topic_id":"7c9e6679-7425-40de-944b-e07fc1f90ae7"}'
```

```python
r = requests.post(f"{BASE}/api/assistant/sessions", headers=H,
                  json={"topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7"})
session_id = r.json()["id"]
```

```json
{
  "id": "5d1c0b7e-3a2f-4c8d-9e6b-1f4a7b2c8d90",
  "user_id": "3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34",
  "topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
  "started_at": "2025-05-01T09:00:00Z",
  "ended_at": null,
  "is_active": true
}
```

#### `GET /api/assistant/sessions`

Your sessions, newest first.

| Parameter | Rules |
|-----------|-------|
| `topic_id` | Only sessions focused on this topic. |
| `limit` | 1 to 200, default 50. |
| `offset` | 0 or more, default 0. |

```bash
curl "$BASE/api/assistant/sessions?limit=20&offset=0" -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/assistant/sessions", headers=H, params={"limit": 20})
print([s["id"] for s in r.json()["sessions"]])
```

```json
{"sessions": [{"id": "5d1c0b7e-3a2f-4c8d-9e6b-1f4a7b2c8d90", "user_id": "3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34",
               "topic_id": null, "started_at": "2025-05-01T09:00:00Z", "ended_at": null, "is_active": true}]}
```

#### `POST /api/assistant/sessions/{session_id}/messages`

Asks a question. The question and its answer are stored as a pair. Rate limit 20/minute.

| Field | Type | Rules |
|-------|------|-------|
| `question` | string | 1 to 2000 characters. |

Status: `201`, `404`, `409 SESSION_ENDED`, `422`, `503`.

```bash
curl -X POST $BASE/api/assistant/sessions/5d1c0b7e-3a2f-4c8d-9e6b-1f4a7b2c8d90/messages \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question":"What do ribosomes do?"}'
```

```python
r = requests.post(f"{BASE}/api/assistant/sessions/{session_id}/messages", headers=H,
                  json={"question": "What do ribosomes do?"})
a = r.json()
print(a["answer"], a["answer_available"], a["citations"])
```

```json
{
  "session_id": "5d1c0b7e-3a2f-4c8d-9e6b-1f4a7b2c8d90",
  "question_message_id": "a1b2c3d4-0000-4000-8000-000000000001",
  "answer_message_id": "a1b2c3d4-0000-4000-8000-000000000002",
  "question": "What do ribosomes do?",
  "answer": "Ribosomes build proteins from amino acids [1].",
  "citations": [
    {"document_id": "c0ffee00-1111-4222-8333-444455556666", "file_name": "cell-biology.pdf", "chunk_index": 12}
  ],
  "confidence": 0.87,
  "answer_available": true,
  "invalid_citations": [],
  "asked_at": "2025-05-01T09:01:00Z",
  "answered_at": "2025-05-01T09:01:03Z"
}
```

`answer_available` is `false` when your materials hold no answer; `answer` then says so and the call is still `201`. `invalid_citations` lists citation numbers in the text that did not match a source.

#### `GET /api/assistant/sessions/{session_id}/messages`

The conversation history, oldest first. Optional `limit` (1 or more) returns only the newest `limit` messages.

```bash
curl "$BASE/api/assistant/sessions/5d1c0b7e-3a2f-4c8d-9e6b-1f4a7b2c8d90/messages?limit=10" \
  -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/assistant/sessions/{session_id}/messages", headers=H, params={"limit": 10})
for m in r.json()["messages"]:
    print(m["role"], m["content"])
```

```json
{
  "session_id": "5d1c0b7e-3a2f-4c8d-9e6b-1f4a7b2c8d90",
  "messages": [
    {"id": "a1b2c3d4-0000-4000-8000-000000000001", "session_id": "5d1c0b7e-3a2f-4c8d-9e6b-1f4a7b2c8d90",
     "role": "user", "content": "What do ribosomes do?", "citations": [],
     "timestamp": "2025-05-01T09:01:00Z", "metadata": {}},
    {"id": "a1b2c3d4-0000-4000-8000-000000000002", "session_id": "5d1c0b7e-3a2f-4c8d-9e6b-1f4a7b2c8d90",
     "role": "assistant", "content": "Ribosomes build proteins from amino acids [1].",
     "citations": [{"document_id": "c0ffee00-1111-4222-8333-444455556666", "file_name": "cell-biology.pdf", "chunk_index": 12}],
     "timestamp": "2025-05-01T09:01:03Z", "metadata": {}}
  ]
}
```

---

### 5.9 Dashboard

Four read-only endpoints on your own data. Nothing is stored; responses carry `Cache-Control: private, no-cache`. They share the same optional query filters as the gap endpoints (without `refresh`):

| Parameter | Description |
|-----------|-------------|
| `topic_ids` | Repeat the parameter for several topics (at most 50). Ids that are not yours are ignored. |
| `since`, `until` | ISO 8601, inclusive, on the attempt time. `since` after `until` gives `422`. |
| `completed_only` | Only completed attempts. Default `false`. |

Every response echoes the applied filters in `filters` and has `generated_at` and `has_data` (`false` when there are no evaluated answers yet).

Errors on all four: `422 INVALID_DASHBOARD_REQUEST` (`since` after `until`, more than 50 topics; malformed UUIDs, dates or booleans give the standard validation `422`), `503 DASHBOARD_UNAVAILABLE` (with `Retry-After` when a retry may help).

#### `GET /api/dashboard/overview`

Summary numbers: overall performance, how topics are spread over levels, improvement, topics that need attention and study-time tracking.

```bash
curl "$BASE/api/dashboard/overview?completed_only=true" -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/dashboard/overview", headers=H, params={"completed_only": "true"})
o = r.json()
print(o["performance"]["overall_score_pct"], o["topic_distribution"]["counts"])
```

```json
{
  "generated_at": "2025-05-01T10:20:00Z",
  "filters": {"topic_ids": null, "since": null, "until": null, "completed_only": true},
  "has_data": true,
  "performance": {
    "overall_score_pct": 62.5, "total_answered": 24, "attempts": 3,
    "overall_baseline_pct": 50.0, "overall_current_pct": 66.0, "overall_change_pct": 16.0,
    "overall_trend": {"direction": "improving", "n_points": 3, "slope": 8.0, "r_squared": 0.98,
                      "first_score": 50.0, "last_score": 66.0, "change": 16.0,
                      "span_days": 14.0, "recent_scores": [50.0, 58.0, 66.0]}
  },
  "topic_distribution": {
    "total_topics": 3,
    "counts": {"weak": 1, "medium": 1, "strong": 1, "insufficient_data": 0},
    "percentages": {"weak": 33.3, "medium": 33.3, "strong": 33.3, "insufficient_data": 0.0}
  },
  "improvement": {
    "tracked_topics": 3, "significant_improvements": 1, "significant_declines": 0,
    "average_change_pct": 9.5, "average_remaining_gap_pct": 12.0,
    "most_improved_topic": {"topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "topic_name": "Cell biology"},
    "most_declined_topic": null
  },
  "attention": {"needs_attention": 1, "stagnant": 0},
  "study": {"tracking_enabled": true, "total_study_minutes": 180, "activities_completed": 6,
            "untimed_activities": 1, "correlation": 0.4, "direction": "positive", "strength": "moderate"}
}
```

(Values are illustrative. `study.correlation`, `direction` and `strength` need enough completed study activities and attempts, otherwise `correlation` and `strength` are `null`.)

#### `GET /api/dashboard/topics`

Topics grouped by level (lowest score first within a level) and the list of topics still below the strong threshold, largest gap first.

```bash
curl $BASE/api/dashboard/topics -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/dashboard/topics", headers=H)
for t in r.json()["remaining_gaps"]:
    print(t["topic_name"], t["level"], t["remaining_gap_pct"])
```

```json
{
  "generated_at": "2025-05-01T10:21:00Z",
  "filters": {"topic_ids": null, "since": null, "until": null, "completed_only": false},
  "has_data": true,
  "total_topics": 3, "total_answered": 24, "overall_score_pct": 62.5,
  "counts": {"weak": 1, "medium": 1, "strong": 1, "insufficient_data": 0},
  "percentages": {"weak": 33.3, "medium": 33.3, "strong": 33.3, "insufficient_data": 0.0},
  "levels": {
    "weak": [{"topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "topic_name": "Cell biology",
              "score_pct": 41.7, "answered": 8, "level": "weak",
              "low_confidence": false, "remaining_gap_pct": 29.3}],
    "medium": [], "strong": [], "insufficient_data": []
  },
  "remaining_gaps": [
    {"topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "topic_name": "Cell biology",
     "score_pct": 41.7, "answered": 8, "level": "weak",
     "low_confidence": false, "remaining_gap_pct": 29.3}
  ]
}
```

`remaining_gap_pct` is the number of percentage points to the strong threshold.

#### `GET /api/dashboard/trends`

Score per attempt over time, overall and per topic, with a trend and an improvement summary.

```bash
curl "$BASE/api/dashboard/trends?since=2025-04-01T00:00:00Z" -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/dashboard/trends", headers=H, params={"since": "2025-04-01T00:00:00Z"})
for p in r.json()["overall"]["points"]:
    print(p["at"], p["score_pct"])
```

```json
{
  "generated_at": "2025-05-01T10:22:00Z",
  "filters": {"topic_ids": null, "since": "2025-04-01T00:00:00Z", "until": null, "completed_only": false},
  "has_data": true,
  "attempts": 3,
  "target_score_pct": 71.0,
  "overall": {
    "points": [{"attempt_id": "9f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a", "at": "2025-04-10T09:00:00Z",
                "score_pct": 50.0, "answered": 8}],
    "trend": {"direction": "improving", "n_points": 3, "slope": 8.0, "r_squared": 0.98,
              "first_score": 50.0, "last_score": 66.0, "change": 16.0, "span_days": 14.0,
              "recent_scores": [50.0, 58.0, 66.0]},
    "baseline_pct": 50.0, "current_pct": 66.0, "change_pct": 16.0
  },
  "topics": [
    {"topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "topic_name": "Cell biology",
     "level": "weak", "score_pct": 41.7, "points": [], "trend": {"direction": "stable", "n_points": 1,
     "slope": 0.0, "r_squared": 0.0, "recent_scores": []},
     "improvement": {"attempts": 3, "direction": "improving", "significance": "moderate",
                     "needs_attention": true, "stagnant": false, "level_change": "same",
                     "change_pct": 11.7, "rate_per_attempt": 5.8, "rate_per_week": 5.0,
                     "baseline_score_pct": 30.0, "current_score_pct": 41.7,
                     "baseline_level": "weak", "current_level": "weak",
                     "remaining_gap_pct": 29.3, "last_attempt_at": "2025-04-24T09:00:00Z",
                     "days_since_last_attempt": 7.0}}
  ],
  "improvement_summary": {"tracked_topics": 3, "significant_improvements": 1, "significant_declines": 0,
                          "average_change_pct": 9.5, "average_remaining_gap_pct": 12.0,
                          "most_improved_topic": null, "most_declined_topic": null}
}
```

(`points` and some values are shortened. `topics[].improvement` is `null` for a topic with nothing to compare.)

#### `GET /api/dashboard/insights`

Ranked, plain-text messages built from the same numbers (no AI call). `priority` 1 is the most important.

```bash
curl $BASE/api/dashboard/insights -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/dashboard/insights", headers=H)
for i in r.json()["insights"]:
    print(i["priority"], i["severity"], i["message"])
```

```json
{
  "generated_at": "2025-05-01T10:23:00Z",
  "filters": {"topic_ids": null, "since": null, "until": null, "completed_only": false},
  "has_data": true,
  "total": 1,
  "counts_by_severity": {"high": 1, "medium": 0, "low": 0, "info": 0},
  "insights": [
    {"type": "needs_attention", "severity": "high", "priority": 1,
     "topic_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "topic_name": "Cell biology",
     "message": "Cell biology is weak (41.7%) and its trend is improving. It is 29.3 points below the strong level (71%). Focus on it next.",
     "evidence": {"current_score_pct": 41.7, "attempts": 3, "remaining_gap_pct": 29.3}}
  ]
}
```

`severity` is `high`, `medium`, `low` or `info`. The `type` values and message texts come from the server and can change, so show `message` and do not branch on its wording.

---

### 5.10 Teacher

All endpoints need the `teacher` (or `admin`) role. A student gets `403 {"detail": "Insufficient permissions"}`, a missing token gets `401`. A teacher only sees their own classes. Another teacher's class id gets the same `404 CLASS_NOT_FOUND` as an id that does not exist. Request bodies reject unknown fields.

Error codes on the class endpoints: `404 CLASS_NOT_FOUND`, `409 CLASS_NAME_TAKEN`, `422 INVALID_CLASS_REQUEST` (also standard validation `422`), `503 CLASS_UNAVAILABLE` (with `Retry-After` when a retry may help).

#### `POST /api/teacher/classes`

Creates a class.

| Field | Type | Rules |
|-------|------|-------|
| `name` | string | Required, 1 to 200 characters after trimming. Unique per teacher, ignoring case. Control characters are removed and HTML is escaped. |
| `description` | string or null | Optional, up to 2000 characters. |

Status: `201`, `409 CLASS_NAME_TAKEN`, `422`.

```bash
curl -X POST $BASE/api/teacher/classes \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"name":"Biology 10A","description":"Spring term, section A"}'
```

```python
r = requests.post(f"{BASE}/api/teacher/classes", headers=H,
                  json={"name": "Biology 10A", "description": "Spring term, section A"})
class_id = r.json()["id"]
```

```json
{
  "id": "d1e2f3a4-0000-4000-8000-00000000c1a5",
  "teacher_id": "8a7b6c5d-4e3f-4a2b-9c1d-0e9f8a7b6c5d",
  "name": "Biology 10A",
  "description": "Spring term, section A",
  "student_count": 0,
  "created_at": "2025-03-01T08:00:00Z",
  "updated_at": "2025-03-01T08:00:00Z"
}
```

#### `GET /api/teacher/classes`

Your classes ordered by name. Query: `limit` (1 to 200, default 50) and `offset` (0 or more, default 0).

```bash
curl "$BASE/api/teacher/classes?limit=20&offset=0" -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/teacher/classes", headers=H, params={"limit": 20})
print(r.json()["total"], [c["name"] for c in r.json()["classes"]])
```

```json
{
  "classes": [
    {"id": "d1e2f3a4-0000-4000-8000-00000000c1a5", "teacher_id": "8a7b6c5d-4e3f-4a2b-9c1d-0e9f8a7b6c5d",
     "name": "Biology 10A", "description": "Spring term, section A", "student_count": 24,
     "created_at": "2025-03-01T08:00:00Z", "updated_at": "2025-03-01T08:00:00Z"}
  ],
  "total": 1, "limit": 20, "offset": 0
}
```

#### `POST /api/teacher/classes/{class_id}/enroll`

Enrols students by id and/or email. Both lists are optional, but at least one reference is required and the two lists together hold at most 100. The call is idempotent. Only users with the `student` role can be enrolled.

| Field | Type | Rules |
|-------|------|-------|
| `student_ids` | array of UUID | Optional. |
| `emails` | array of string | Optional. Up to 255 characters each, no control characters. |

Status: `200`, `404 CLASS_NOT_FOUND`, `422`, `503`.

```bash
curl -X POST $BASE/api/teacher/classes/d1e2f3a4-0000-4000-8000-00000000c1a5/enroll \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"emails":["grace@example.com","nobody@example.com"]}'
```

```python
r = requests.post(f"{BASE}/api/teacher/classes/{class_id}/enroll", headers=H,
                  json={"emails": ["grace@example.com", "nobody@example.com"]})
for o in r.json()["outcomes"]:
    print(o["reference"], o["status"])
```

```json
{
  "class_id": "d1e2f3a4-0000-4000-8000-00000000c1a5",
  "outcomes": [
    {"reference": "grace@example.com", "status": "enrolled", "student_id": "3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34"},
    {"reference": "nobody@example.com", "status": "not_found", "student_id": null}
  ],
  "enrolled": 1, "already_enrolled": 0, "not_found": 1, "not_a_student": 0
}
```

`outcomes` lists the ids first, then the emails. `status` is `enrolled`, `already_enrolled`, `not_found` or `not_a_student`; `student_id` is set only for the first two.

#### `GET /api/teacher/classes/{class_id}/students`

Enrolled students ordered by name. Identity only, no scores. Query: `limit` (1 to 200, default 50), `offset`.

```bash
curl "$BASE/api/teacher/classes/d1e2f3a4-0000-4000-8000-00000000c1a5/students" \
  -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/teacher/classes/{class_id}/students", headers=H)
print([s["full_name"] for s in r.json()["students"]])
```

```json
{
  "class_id": "d1e2f3a4-0000-4000-8000-00000000c1a5",
  "students": [
    {"student_id": "3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34", "full_name": "Grace Hopper",
     "email": "grace@example.com", "enrolled_at": "2025-03-02T08:00:00Z"}
  ],
  "total": 1, "limit": 50, "offset": 0
}
```

#### Class analytics: shared filters

The three analytics endpoints take the dashboard filters: `topic_ids` (repeatable, at most 50), `since`, `until` and `completed_only`. Topics are matched across students by normalized name. `topic_key` (trimmed, lower-cased, whitespace collapsed) identifies a topic in the responses and `topic_name` is the most common spelling. Extra errors: `422 INVALID_CLASS_REQUEST` for `since` after `until` or more than 50 topics. Levels are `weak`, `medium`, `strong` or `insufficient_data`.

#### `GET /api/teacher/classes/{class_id}/analytics`

Class overview and per-topic mastery. Aggregated only. A topic with too few students with data is suppressed.

```bash
curl "$BASE/api/teacher/classes/d1e2f3a4-0000-4000-8000-00000000c1a5/analytics?completed_only=true" \
  -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/teacher/classes/{class_id}/analytics", headers=H,
                 params={"completed_only": "true"})
for t in r.json()["topics"]:
    print(t["topic_name"], "suppressed" if t["suppressed"] else t["mean_score_pct"])
```

```json
{
  "class_id": "d1e2f3a4-0000-4000-8000-00000000c1a5",
  "generated_at": "2025-05-01T11:00:00Z",
  "filters": {"topic_ids": null, "since": null, "until": null, "completed_only": true},
  "has_data": true,
  "students_enrolled": 24, "students_with_data": 18, "participation_pct": 75.0,
  "overall_score_pct": 64.2, "overall_level": "medium", "total_answers": 430,
  "topics": [
    {"topic_key": "cell biology", "topic_name": "Cell biology", "students_with_data": 18,
     "suppressed": false, "answered": 160, "mean_score_pct": 58.0, "level": "medium",
     "mastery": {"weak": 5, "medium": 9, "strong": 4, "weak_pct": 27.8, "medium_pct": 50.0, "strong_pct": 22.2}},
    {"topic_key": "genetics", "topic_name": "Genetics", "students_with_data": 2,
     "suppressed": true, "answered": null, "mean_score_pct": null, "level": "insufficient_data",
     "mastery": null}
  ],
  "topic_level_counts": {"weak": 0, "medium": 1, "strong": 0, "insufficient_data": 0},
  "suppressed_topics": 1,
  "privacy": {"min_students_for_topic_stats": 3, "contains_individual_data": false}
}
```

(The suppression minimum, here 3, comes from the server in `privacy.min_students_for_topic_stats`. When too few students have data at all, `overall_score_pct` and `total_answers` are `null`.)

#### `GET /api/teacher/classes/{class_id}/weak-topics`

Topics where at least half of the students with data are weak, most severe first. Extra query parameter `include_misconceptions` (default `true`); `false` skips the misconception analysis and returns empty `misconceptions` lists.

```bash
curl "$BASE/api/teacher/classes/d1e2f3a4-0000-4000-8000-00000000c1a5/weak-topics" \
  -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/teacher/classes/{class_id}/weak-topics", headers=H)
for t in r.json()["topics"]:
    print(t["topic_name"], t["weak_share_pct"], t["severity"])
```

```json
{
  "class_id": "d1e2f3a4-0000-4000-8000-00000000c1a5",
  "generated_at": "2025-05-01T11:01:00Z",
  "filters": {"topic_ids": null, "since": null, "until": null, "completed_only": false},
  "has_data": true,
  "students_enrolled": 24, "students_with_data": 18,
  "weak_share_threshold_pct": 50.0,
  "include_misconceptions": true,
  "suppressed_topics": 0,
  "topics": [
    {"topic_key": "photosynthesis", "topic_name": "Photosynthesis", "students_with_data": 18,
     "weak_students": 12, "weak_share_pct": 66.7, "class_mean_score_pct": 41.0,
     "class_level": "weak", "severity": "high",
     "misconceptions": [
       {"description": "Believes plants take in oxygen for photosynthesis.",
        "students_affected": 7, "occurrences": 11, "sources": ["grader"]}
     ]}
  ],
  "privacy": {"min_students_for_topic_stats": 3, "contains_individual_data": false}
}
```

`severity` is `high` or `moderate`. A misconception is listed only when enough students show it.

#### `GET /api/teacher/classes/{class_id}/reports`

The full class report: summary, topic mastery, common weak topics, common misconceptions and, optionally, the individual students who are struggling. Extra query parameter `include_flagged` (default `true`).

- `include_flagged=true`: `flagged_students` holds names and scores of the struggling students and `privacy.contains_individual_data` is `true`.
- `include_flagged=false`: `flagged_students` is `null`, the report holds no individual data, and `summary.flagged_student_count` is still given.

```bash
curl "$BASE/api/teacher/classes/d1e2f3a4-0000-4000-8000-00000000c1a5/reports?include_flagged=false" \
  -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.get(f"{BASE}/api/teacher/classes/{class_id}/reports", headers=H,
                 params={"include_flagged": "true"})
report = r.json()
print(report["summary"]["flagged_student_count"])
for s in (report["flagged_students"] or {}).get("students", []):
    print(s["full_name"], s["overall_score_pct"], s["gap_pct"])
```

```json
{
  "class_id": "d1e2f3a4-0000-4000-8000-00000000c1a5",
  "class_name": "Biology 10A",
  "generated_at": "2025-05-01T11:02:00Z",
  "filters": {"topic_ids": null, "since": null, "until": null, "completed_only": false},
  "has_data": true,
  "summary": {
    "students_enrolled": 24, "students_with_data": 18, "participation_pct": 75.0,
    "overall_score_pct": 64.2, "overall_level": "medium", "total_answers": 430,
    "topics_analyzed": 5, "topics_suppressed": 1,
    "topic_level_counts": {"weak": 1, "medium": 3, "strong": 1, "insufficient_data": 0},
    "common_weak_topic_count": 1, "flagged_student_count": 2
  },
  "topic_mastery": [],
  "common_weak_topics": [],
  "common_misconceptions": [
    {"topic_key": "photosynthesis", "topic_name": "Photosynthesis",
     "description": "Believes plants take in oxygen for photosynthesis.",
     "students_affected": 7, "occurrences": 11, "sources": ["grader"]}
  ],
  "include_flagged": true,
  "flagged_students": {
    "contains_individual_data": true, "evaluated": true, "reason": null,
    "students_enrolled": 24, "eligible_students": 18,
    "class_average_pct": 64.2, "std_dev_pct": 12.0,
    "min_gap_pct": 20.0, "min_std_devs": 1.0, "min_answers": 5,
    "students": [
      {"student_id": "3f2b8c1e-5d4a-4b7e-9c1a-2e6f8d0a1b34", "full_name": "Grace Hopper",
       "overall_score_pct": 38.0, "class_average_pct": 64.2, "gap_pct": 26.2, "gap_std_devs": 2.2,
       "answered": 20,
       "weakest_topics": [{"topic_name": "Photosynthesis", "score_pct": 20.0, "level": "weak", "answered": 6}]}
    ]
  },
  "privacy": {"min_students_for_topic_stats": 3, "min_students_per_misconception": 3,
              "contains_individual_data": true}
}
```

(`topic_mastery` and `common_weak_topics` are shortened; they contain the same items as `/analytics` and `/weak-topics`. The thresholds in `flagged_students` and `privacy` come from the server. For a class too small to flag anyone, `evaluated` is `false` and `reason` says why.) Treat the response with `include_flagged=true` as personal data: it is for the class's teacher only.

---

### 5.11 Tasks

Status and cancellation of background tasks you own. A task id that does not exist, has expired (results are kept for `CELERY_RESULT_EXPIRES_SECONDS`, default 24 hours) or belongs to someone else returns the same `404 TASK_NOT_FOUND`. The id is a string of up to 64 characters. Errors: `404 TASK_NOT_FOUND`, `503 TASK_SERVICE_UNAVAILABLE` (Redis or the broker is down, `Retry-After: 10`). For the states, see [section 4.4](#44-background-tasks-status-and-cancellation).

#### `GET /api/tasks/{task_id}`

```bash
curl $BASE/api/tasks/9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d -H "Authorization: Bearer $TOKEN"
```

```python
task_id = "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"
r = requests.get(f"{BASE}/api/tasks/{task_id}", headers=H)
s = r.json()
print(s["state"], s["ready"], s["progress"])
```

```json
{
  "task_id": "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d",
  "task_name": "gapfinder.documents.process_document",
  "state": "progress",
  "ready": false,
  "progress": {"percent": 40, "step": "embedding", "message": null},
  "result": null,
  "error": null,
  "cancelled": false
}
```

`error` is a short, user-safe message and never holds stack traces. `result` is set on `success`.

#### `POST /api/tasks/{task_id}/cancel`

No body. Queued tasks are dropped and running tasks are terminated. `cancelled` is `false` when the task had already finished. Cancelling twice is harmless.

```bash
curl -X POST $BASE/api/tasks/9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d/cancel \
  -H "Authorization: Bearer $TOKEN"
```

```python
r = requests.post(f"{BASE}/api/tasks/{task_id}/cancel", headers=H)
print(r.json()["cancelled"], r.json()["status"]["state"])
```

```json
{
  "cancelled": true,
  "status": {
    "task_id": "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d",
    "task_name": "gapfinder.documents.process_document",
    "state": "revoked",
    "ready": true,
    "progress": null,
    "result": null,
    "error": null,
    "cancelled": true
  }
}
```

---

## 6. Known gaps in the current API

These are limits of the code as it stands today. They matter when you build a client or follow the workflows in [section 4](#4-common-workflows).

| Gap | What you see | Workaround |
|-----|--------------|------------|
| **No endpoint creates or lists topics.** Topic extraction from a syllabus (`backend/ai/topic_mapper.py`) exists as a library, but no route or worker calls it. | `POST /api/quizzes/generate`, the gap, dashboard and assistant endpoints need topic ids that you cannot obtain from the API. | Create the `topics` rows outside the API (for example with a script that runs the topic mapper) and pass those ids. |
| **Upload jobs are not visible in `/api/tasks`.** The upload runs the processing job inside the API process and returns its own `processing_job_id`. That id is not registered with the task service. | `GET /api/tasks/{processing_job_id}` returns `404 TASK_NOT_FOUND`, although the upload response says to follow the job there. | Do not poll it. The tasks endpoints answer only for tasks queued through the task service, and no endpoint does that yet. |
| **No endpoint completes an attempt.** The API starts attempts and stores answers, but nothing sets an attempt to `completed`. | `results` and `total_score` stay `null` in `GET /api/attempts/{attempt_id}`. An unfinished attempt ends as `abandoned` after `ATTEMPT_TIMEOUT_MINUTES`. `completed_only=true` filters on gap, dashboard and teacher endpoints return no data. | Leave `completed_only` at `false`. Gap analysis, dashboard and class analytics read evaluated answers, so they work without a completed attempt. |
| **Evaluated scores are only readable through the attempt.** `POST .../answers` never returns a score. | See the row above. | Read scores through the gap, dashboard or teacher endpoints. |
| **Quiz generation, gap analysis and plan generation run inside the request.** | These calls take seconds and can answer `503` with `Retry-After`. | Use a client timeout of at least 60 seconds and retry on `503`. |
| **`.env.example` and `README.md` are out of date.** `.env.example` has names that `backend/core/config.py` rejects, and `README.md` and `Makefile` use `src.main:app`. | The server will not start with those names, or `uvicorn` cannot import the module. | See [Getting started](#1-getting-started): fix `.env`, start with `backend.main:app`. |

Check `/openapi.json` of your running server if one of these rows no longer matches, since the code may have moved on.
