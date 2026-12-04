/**
 * Slow_Call settings (Req 5.2, 5.3).
 *
 * Slow_Calls are `POST /api/quizzes/generate`, `POST /api/attempts/{id}/answers`,
 * `GET /api/gaps/analysis`, `POST /api/plans/generate`, `PUT /api/plans/{id}` and
 * `POST /api/assistant/sessions/{id}/messages`.
 */

/** Time to wait before a Slow_Call counts as timed out. Req 5.3 allows 60 to 120 seconds; raised to 5 minutes because quiz generation on the small EC2 host can exceed that. Keep Nginx proxy_read_timeout (deploy/nginx/proxy-headers.conf) at or above this value. */
export const SLOW_CALL_TIMEOUT_MS = 300_000;
