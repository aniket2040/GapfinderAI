/**
 * Attempt_History: the quiz attempts the Current_User started in this browser, newest
 * first, at most {@link ATTEMPT_HISTORY_CAP} entries, persisted per user id in
 * `localStorage` under `gf.attempts.{userId}`.
 *
 * Reducers are pure. Persistence goes through the StorageAdapter, which never throws.
 *
 * Requirements: 9.15, 9.18
 */
import type { IsoDateTime, Uuid } from "@gapfinder/api-client";
import { attemptsKey, localStorageAdapter, type StorageAdapter } from "./storage";

export const ATTEMPT_HISTORY_CAP = 50;

export interface StartedAttemptEntry {
  readonly attemptId: Uuid;
  readonly quizId: Uuid;
  readonly quizTitle: string;
  readonly startedAt: IsoDateTime;
}

export type AttemptHistoryState = readonly StartedAttemptEntry[];

/** Prepends `entry` and keeps the {@link ATTEMPT_HISTORY_CAP} newest entries. Does not mutate `list`. */
export function add(list: AttemptHistoryState, entry: StartedAttemptEntry): StartedAttemptEntry[] {
  return [entry, ...list].slice(0, ATTEMPT_HISTORY_CAP);
}

/** Removes every entry with `attemptId` (Req 9.18, `ATTEMPT_NOT_FOUND`). Does not mutate `list`. */
export function remove(list: AttemptHistoryState, attemptId: Uuid): StartedAttemptEntry[] {
  return list.filter((e) => e.attemptId !== attemptId);
}

function isAttemptEntry(value: unknown): value is StartedAttemptEntry {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return (
    typeof v.attemptId === "string" &&
    typeof v.quizId === "string" &&
    typeof v.quizTitle === "string" &&
    typeof v.startedAt === "string"
  );
}

/** Keeps the valid entries of a parsed value, in stored order, up to the cap. */
export function normalize(value: unknown): StartedAttemptEntry[] {
  if (!Array.isArray(value)) return [];
  const out: StartedAttemptEntry[] = [];
  for (const item of value as unknown[]) {
    if (!isAttemptEntry(item)) continue;
    out.push({
      attemptId: item.attemptId,
      quizId: item.quizId,
      quizTitle: item.quizTitle,
      startedAt: item.startedAt,
    });
    if (out.length >= ATTEMPT_HISTORY_CAP) break;
  }
  return out;
}

/** Reads the stored attempts of `userId`. Returns an empty list for absent or corrupt data. */
export function loadAttemptHistory(
  userId: string,
  adapter: StorageAdapter = localStorageAdapter,
): StartedAttemptEntry[] {
  const parsed = adapter.getJson(attemptsKey(userId));
  return parsed.ok ? normalize(parsed.value) : [];
}

/** Stores the attempts of `userId`. Returns `false` when the write failed. */
export function saveAttemptHistory(
  userId: string,
  list: AttemptHistoryState,
  adapter: StorageAdapter = localStorageAdapter,
): boolean {
  return adapter.setJson(attemptsKey(userId), list.slice(0, ATTEMPT_HISTORY_CAP));
}

/** Loads, adds and saves in one step. Returns the new list. */
export function addAttempt(
  userId: string,
  entry: StartedAttemptEntry,
  adapter: StorageAdapter = localStorageAdapter,
): StartedAttemptEntry[] {
  const next = add(loadAttemptHistory(userId, adapter), entry);
  saveAttemptHistory(userId, next, adapter);
  return next;
}

/** Loads, removes and saves in one step. Returns the new list. */
export function removeAttempt(
  userId: string,
  attemptId: Uuid,
  adapter: StorageAdapter = localStorageAdapter,
): StartedAttemptEntry[] {
  const next = remove(loadAttemptHistory(userId, adapter), attemptId);
  saveAttemptHistory(userId, next, adapter);
  return next;
}
