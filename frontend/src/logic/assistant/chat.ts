/**
 * Pure helpers of the Assistant_Chat screens (Req 13.1, 13.4, 13.7). No React or SDK imports
 * beyond types.
 */
import type { AssistantSession, CitationPreview, Message } from "@gapfinder/api-client";

/** Sessions per page of the session list (Req 13.1). */
export const SESSIONS_PAGE_SIZE = 50;

/** Text shown for a session without a topic, or with a topic that is not in the Topic_Registry. */
export const NO_TOPIC_LABEL = "No topic";

/** Confidence (0 to 1) as a whole-number percentage clamped to 0 to 100 (Req 13.7). */
export function confidencePercent(confidence: number | null | undefined): number {
  if (typeof confidence !== "number" || !Number.isFinite(confidence)) return 0;
  return Math.min(100, Math.max(0, Math.round(confidence * 100)));
}

/** "You" for the student's messages, "Assistant" for the assistant's (Req 13.4). */
export function roleLabel(role: string): "You" | "Assistant" {
  return role.toLowerCase() === "assistant" ? "Assistant" : "You";
}

/** Reads the citation objects of a message or answer. Entries that are not objects are dropped. */
export function toCitations(raw: unknown): CitationPreview[] {
  if (!Array.isArray(raw)) return [];
  const out: CitationPreview[] = [];
  for (const item of raw as unknown[]) {
    if (typeof item !== "object" || item === null || Array.isArray(item)) continue;
    const record = item as Record<string, unknown>;
    out.push({
      document_id: typeof record.document_id === "string" ? record.document_id : null,
      file_name: typeof record.file_name === "string" ? record.file_name : null,
      chunk_index: typeof record.chunk_index === "number" ? record.chunk_index : null,
      snippet: typeof record.snippet === "string" ? record.snippet : null,
    });
  }
  return out;
}

/** Appends `incoming` sessions that are not in `existing` yet, keeping the order of both. */
export function appendSessions(
  existing: readonly AssistantSession[],
  incoming: readonly AssistantSession[],
): AssistantSession[] {
  const known = new Set(existing.map((session) => session.id));
  const added = incoming.filter((session) => !known.has(session.id));
  return [...existing, ...added];
}

/** Puts `session` first, removing an older entry with the same id (Req 13.2). */
export function prependSession(
  existing: readonly AssistantSession[],
  session: AssistantSession,
): AssistantSession[] {
  return [session, ...existing.filter((other) => other.id !== session.id)];
}

function time(message: Message): number | null {
  if (typeof message.timestamp !== "string") return null;
  const value = Date.parse(message.timestamp);
  return Number.isNaN(value) ? null : value;
}

/**
 * History messages oldest first (Req 13.4). The server already sends them in that order; this
 * orders them by timestamp (stable) when every message has one, and otherwise keeps the
 * server order.
 */
export function oldestFirst(messages: readonly Message[]): Message[] {
  const keyed = messages.map((message, index) => ({ message, index, at: time(message) }));
  if (keyed.some((entry) => entry.at === null)) return [...messages];
  return keyed
    .sort((a, b) => (a.at as number) - (b.at as number) || a.index - b.index)
    .map((entry) => entry.message);
}
