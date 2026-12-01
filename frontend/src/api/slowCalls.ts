/**
 * Slow_Call settings (Req 5.2, 5.3).
 *
 * Slow_Calls are `POST /api/quizzes/generate`, `POST /api/attempts/{id}/answers`,
 * `GET /api/gaps/analysis`, `POST /api/plans/generate`, `PUT /api/plans/{id}` and
 * `POST /api/assistant/sessions/{id}/messages`.
 */

/** Time to wait before a Slow_Call counts as timed out. Req 5.3 allows 60 to 120 seconds. */
export const SLOW_CALL_TIMEOUT_MS = 90_000;
