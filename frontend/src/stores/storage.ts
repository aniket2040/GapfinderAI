/**
 * StorageAdapter over `localStorage` / `sessionStorage`.
 *
 * No method on this module throws. Browsers can throw when storage is disabled,
 * full, or blocked (SecurityError, QuotaExceededError), and stored values can be
 * corrupt, so every read and write is guarded.
 *
 * Requirements: 2.4, 18.9
 */

/** The subset of the Web Storage API used by the adapter. */
export interface StorageArea {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

/** Key for the refresh token, kept in `sessionStorage` only (Req 2.4, 18.9). */
export const REFRESH_TOKEN_KEY = "gf.refresh_token";

/** `localStorage` key for the Topic_Registry of a user. */
export function topicsKey(userId: string): string {
  return `gf.topics.${userId}`;
}

/** `localStorage` key for the Upload_History of a user. */
export function uploadsKey(userId: string): string {
  return `gf.uploads.${userId}`;
}

/** `localStorage` key for the Attempt_History of a user. */
export function attemptsKey(userId: string): string {
  return `gf.attempts.${userId}`;
}

/** Result of {@link parseJsonSafe}. */
export type SafeParseResult =
  | { readonly ok: true; readonly value: unknown }
  | { readonly ok: false };

/** Parses JSON text. Returns `{ ok: false }` for null, non-string or malformed input. */
export function parseJsonSafe(raw: string | null | undefined): SafeParseResult {
  if (typeof raw !== "string") return { ok: false };
  try {
    return { ok: true, value: JSON.parse(raw) as unknown };
  } catch {
    return { ok: false };
  }
}

/** Serializes a value to JSON text, or returns `null` when it cannot be serialized. */
export function stringifyJsonSafe(value: unknown): string | null {
  try {
    const text = JSON.stringify(value);
    return typeof text === "string" ? text : null;
  } catch {
    return null;
  }
}

type AreaSource = StorageArea | null | (() => StorageArea | null);

export class StorageAdapter {
  private readonly source: AreaSource;

  /**
   * @param source A storage area, or a function resolving one lazily. A resolver
   *   that throws, or a `null` area, makes the adapter behave as empty storage
   *   that ignores writes.
   */
  constructor(source: AreaSource) {
    this.source = source;
  }

  private area(): StorageArea | null {
    try {
      return typeof this.source === "function" ? this.source() : this.source;
    } catch {
      return null;
    }
  }

  /** Returns the raw string for `key`, or `null` when absent or storage is unavailable. */
  getString(key: string): string | null {
    const area = this.area();
    if (area === null) return null;
    try {
      return area.getItem(key);
    } catch {
      return null;
    }
  }

  /** Stores a raw string. Returns `false` when the write failed. */
  setString(key: string, value: string): boolean {
    const area = this.area();
    if (area === null) return false;
    try {
      area.setItem(key, value);
      return true;
    } catch {
      return false;
    }
  }

  /** Removes `key`. Returns `false` when storage is unavailable or the call failed. */
  remove(key: string): boolean {
    const area = this.area();
    if (area === null) return false;
    try {
      area.removeItem(key);
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Reads and parses JSON. Returns `{ ok: false }` when the key is absent, the
   * value is malformed, or storage is unavailable. Callers must still validate
   * the shape of `value`.
   */
  getJson(key: string): SafeParseResult {
    return parseJsonSafe(this.getString(key));
  }

  /** Serializes and stores a value. Returns `false` when serialization or the write failed. */
  setJson(key: string, value: unknown): boolean {
    const text = stringifyJsonSafe(value);
    if (text === null) return false;
    return this.setString(key, text);
  }
}

/** Adapter over `window.localStorage` (Topic_Registry, Upload_History, Attempt_History). */
export const localStorageAdapter = new StorageAdapter(() =>
  typeof window === "undefined" ? null : window.localStorage,
);

/** Adapter over `window.sessionStorage` (refresh token only). */
export const sessionStorageAdapter = new StorageAdapter(() =>
  typeof window === "undefined" ? null : window.sessionStorage,
);
