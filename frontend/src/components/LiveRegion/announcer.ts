/**
 * Announcer store behind the two singleton live regions (Req 17.4, 17.5).
 *
 * `LiveRegion` is mounted once in `App` and renders the latest assertive and polite
 * messages. Any module can call `announceAssertive` / `announcePolite` without a
 * React provider. Every call creates a new message id, so repeating the same text
 * is announced again.
 */
import { useSyncExternalStore } from "react";

export interface LiveMessage {
  id: number;
  text: string;
}

export interface AnnouncerState {
  assertive: LiveMessage | null;
  polite: LiveMessage | null;
  /** True while a `LiveRegion` is mounted and can deliver announcements. */
  regionMounted: boolean;
}

let state: AnnouncerState = { assertive: null, polite: null, regionMounted: false };
let nextId = 1;
let mountCount = 0;
const listeners = new Set<() => void>();

function update(patch: Partial<AnnouncerState>): void {
  state = { ...state, ...patch };
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getState(): AnnouncerState {
  return state;
}

export function useAnnouncerState(): AnnouncerState {
  return useSyncExternalStore(subscribe, getState, getState);
}

/** Called by `LiveRegion` on mount; returns the matching unregister function. */
export function registerRegion(): () => void {
  mountCount += 1;
  if (mountCount === 1) update({ regionMounted: true });
  return () => {
    mountCount = Math.max(0, mountCount - 1);
    if (mountCount === 0) update({ regionMounted: false });
  };
}

/** Req 17.4: error text, announced assertively. Empty text is ignored. */
export function announceAssertive(text: string): void {
  if (text.trim() === "") return;
  update({ assertive: { id: nextId++, text } });
}

/** Req 17.5: Slow_Call completion text, announced politely. Empty text is ignored. */
export function announcePolite(text: string): void {
  if (text.trim() === "") return;
  update({ polite: { id: nextId++, text } });
}

/**
 * Req 17.5: names the operation and states whether it succeeded or failed,
 * e.g. "Quiz generation succeeded." or "Gap analysis failed."
 */
export function slowCallCompletionMessage(operation: string, succeeded: boolean): string {
  return `${operation} ${succeeded ? "succeeded" : "failed"}.`;
}

export function announceSlowCallCompletion(operation: string, succeeded: boolean): void {
  announcePolite(slowCallCompletionMessage(operation, succeeded));
}

/** Test helper: clears messages and the mount count. */
export function resetAnnouncer(): void {
  mountCount = 0;
  nextId = 1;
  update({ assertive: null, polite: null, regionMounted: false });
}
