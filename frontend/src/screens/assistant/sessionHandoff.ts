/**
 * State shared between the Assistant_Chat screens.
 *
 * - `ChatLocationState`: the session the list screen (or a new-session control) passes in the
 *   navigation state, so the chat knows `is_active` and `topic_id` without another request.
 *   The backend has no endpoint that returns one session.
 * - Ended sessions: after a `SESSION_ENDED` answer the chat records the session id here, so the
 *   session list shows "Ended" for it even when it is rendered from data loaded before (Req 13.10).
 *   Session ids are unique, so the set needs no per-user key.
 */
import type { AssistantSession } from "@gapfinder/api-client";

export interface ChatLocationState {
  session?: AssistantSession;
}

/** The session in a navigation state when it is the one with `sessionId`, else `null`. */
export function sessionFromState(state: unknown, sessionId: string): AssistantSession | null {
  if (typeof state !== "object" || state === null) return null;
  const session = (state as ChatLocationState).session;
  if (typeof session !== "object" || session === null) return null;
  return session.id === sessionId && typeof session.is_active === "boolean" ? session : null;
}

const endedSessionIds = new Set<string>();

export function markSessionEnded(sessionId: string): void {
  endedSessionIds.add(sessionId);
}

export function isMarkedEnded(sessionId: string): boolean {
  return endedSessionIds.has(sessionId);
}

/** True when the session is active on the server and was not seen ending in this browser tab. */
export function isSessionActive(session: AssistantSession): boolean {
  return session.is_active && !endedSessionIds.has(session.id);
}
