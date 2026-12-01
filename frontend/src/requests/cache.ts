/**
 * Per-user in-memory cache of API data (design, "Server state"; Req 14.14, 18.7).
 *
 * Nothing here touches browser storage. Entries are grouped by user id, and reads and
 * writes act on the current user only, so one user never sees another user's data. The
 * Session_Manager calls `setCacheUser` after sign-in and `clearAll` on sign-out and on
 * auth loss (Req 18.7, 18.8). Plain module state, no React.
 */

const stores = new Map<string, Map<string, unknown>>();
const clearListeners = new Set<() => void>();
let currentUserId: string | null = null;

/** Sets the user whose cache `cacheGet`, `cacheSet` and `cacheDelete` act on. `null` means signed out. */
export function setCacheUser(userId: string | null): void {
  currentUserId = userId;
}

export function getCacheUser(): string | null {
  return currentUserId;
}

/** Returns the cached value for the current user, or `undefined` when none is stored. */
export function cacheGet<T>(key: string): T | undefined {
  if (currentUserId === null) return undefined;
  return stores.get(currentUserId)?.get(key) as T | undefined;
}

/** Stores a value for the current user. Does nothing while signed out. */
export function cacheSet<T>(key: string, value: T): void {
  if (currentUserId === null) return;
  let store = stores.get(currentUserId);
  if (store === undefined) {
    store = new Map();
    stores.set(currentUserId, store);
  }
  store.set(key, value);
}

export function cacheDelete(key: string): void {
  if (currentUserId === null) return;
  stores.get(currentUserId)?.delete(key);
}

/** Removes the cached data of one user. */
export function clearUserCache(userId: string): void {
  stores.delete(userId);
}

/**
 * Removes every user's cached data and tells the listeners registered with
 * `onCacheCleared` (the request runner drops its in-memory request state). Called on
 * sign-out and when the session is lost (Req 18.7, 18.8).
 */
export function clearAll(): void {
  stores.clear();
  for (const listener of Array.from(clearListeners)) listener();
}

/** Registers a listener for `clearAll`. Returns the function that removes it. */
export function onCacheCleared(listener: () => void): () => void {
  clearListeners.add(listener);
  return () => {
    clearListeners.delete(listener);
  };
}
