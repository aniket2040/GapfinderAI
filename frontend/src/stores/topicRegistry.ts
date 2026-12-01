/**
 * Topic_Registry: the topics known to the Current_User, kept in `localStorage`
 * because the backend has no topic listing endpoint.
 *
 * The reducers (`upsertFromResponse`, `addManual`, `remove`, `listSorted`,
 * `serialize`, `deserialize`) are pure: they never mutate their input state and
 * perform no I/O. Persistence lives in `loadTopicRegistry`, `saveTopicRegistry`
 * and `clearTopicRegistry`, which go through the `StorageAdapter` and never throw.
 *
 * Topic ids are compared without regard to letter case (Req 7.6): the map is
 * keyed by the lowercased id, and the entry keeps the original-case id for
 * display and for requests.
 *
 * Requirements: 7.1, 7.2, 7.4, 7.5, 7.6, 7.8, 7.9, 7.10
 */
import type { Uuid } from "@gapfinder/api-client";
import { sortTopicsByLabel } from "../logic/format/sort";
import { isUuidShape } from "../logic/validators/topicId";
import { localStorageAdapter, topicsKey, type StorageAdapter } from "./storage";

export interface TopicEntry {
  /** Topic id in its original letter case. */
  id: Uuid;
  /** Display name, or `null` when the topic is labelled by its id. */
  name: string | null;
  source: "response" | "manual";
}

export interface TopicRegistryState {
  /** Keyed by the lowercased topic id. */
  entries: ReadonlyMap<string, TopicEntry>;
}

export type Result<T, E> = { ok: true; value: T } | { ok: false; error: E };

/** Version tag of the persisted JSON shape. */
const STORAGE_VERSION = 1;

/** Map key for a topic id (Req 7.6). */
export function registryKey(id: string): string {
  return id.toLowerCase();
}

/** A registry with no entries. */
export function emptyRegistry(): TopicRegistryState {
  return { entries: new Map() };
}

/** Looks an entry up by id, ignoring letter case. */
export function getEntry(state: TopicRegistryState, id: string): TopicEntry | undefined {
  return state.entries.get(registryKey(id));
}

function withEntry(state: TopicRegistryState, entry: TopicEntry): TopicRegistryState {
  const entries = new Map(state.entries);
  entries.set(registryKey(entry.id), entry);
  return { entries };
}

/**
 * Adds the topic, or replaces the stored name of an existing entry and marks it
 * response-sourced (Req 7.1). Callers pass only non-empty names (see
 * `extractTopicsFromResponse`).
 */
export function upsertFromResponse(
  state: TopicRegistryState,
  id: Uuid,
  name: string,
): TopicRegistryState {
  return withEntry(state, { id, name, source: "response" });
}

/**
 * Adds a manually entered topic (Req 7.2). Both values are trimmed, and an empty
 * name is stored as `null` so the id is used as the label. An id already present
 * (ignoring letter case) is rejected and the existing entry stays unchanged (Req 7.8).
 */
export function addManual(
  state: TopicRegistryState,
  id: Uuid,
  name: string,
): Result<TopicRegistryState, "duplicate"> {
  const trimmedId = id.trim();
  if (state.entries.has(registryKey(trimmedId))) {
    return { ok: false, error: "duplicate" };
  }
  const trimmedName = name.trim();
  return {
    ok: true,
    value: withEntry(state, {
      id: trimmedId,
      name: trimmedName === "" ? null : trimmedName,
      source: "manual",
    }),
  };
}

/** Removes the entry for `id`, ignoring letter case (Req 7.4). Unknown ids leave the state as is. */
export function remove(state: TopicRegistryState, id: Uuid): TopicRegistryState {
  const key = registryKey(id);
  if (!state.entries.has(key)) return state;
  const entries = new Map(state.entries);
  entries.delete(key);
  return { entries };
}

/** Entries ordered by name, or by id when there is no name, ignoring letter case (Req 7.10). */
export function listSorted(state: TopicRegistryState): TopicEntry[] {
  return sortTopicsByLabel(Array.from(state.entries.values()));
}

/** JSON text for storage. */
export function serialize(state: TopicRegistryState): string {
  return JSON.stringify({
    version: STORAGE_VERSION,
    entries: Array.from(state.entries.values()).map((e) => ({
      id: e.id,
      name: e.name,
      source: e.source,
    })),
  });
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseEntry(value: unknown): TopicEntry | null {
  if (!isRecord(value)) return null;
  const { id, name, source } = value;
  if (typeof id !== "string" || id.trim() === "") return null;
  if (name !== null && typeof name !== "string") return null;
  if (source !== "response" && source !== "manual") return null;
  return { id, name, source };
}

/**
 * Rebuilds a registry from stored JSON. Never throws: input that is absent,
 * malformed or not a registry yields an empty registry, and individual
 * malformed entries are skipped (Req 7.9).
 */
export function deserialize(json: string | null): TopicRegistryState {
  try {
    if (typeof json !== "string") return emptyRegistry();
    const parsed: unknown = JSON.parse(json);
    if (!isRecord(parsed) || !Array.isArray(parsed.entries)) return emptyRegistry();
    const entries = new Map<string, TopicEntry>();
    for (const raw of parsed.entries as unknown[]) {
      const entry = parseEntry(raw);
      if (entry === null) continue;
      const key = registryKey(entry.id);
      if (!entries.has(key)) entries.set(key, entry);
    }
    return { entries };
  } catch {
    return emptyRegistry();
  }
}

// ---------------------------------------------------------------------------
// Extraction from API responses (Req 7.1)
// ---------------------------------------------------------------------------

/** A topic id paired with a non-empty topic name found in a response. */
export interface ExtractedTopic {
  id: Uuid;
  name: string;
}

const MAX_EXTRACT_DEPTH = 12;

function pushPair(out: ExtractedTopic[], id: unknown, name: unknown): void {
  if (typeof id !== "string" || typeof name !== "string") return;
  const trimmedId = id.trim();
  if (!isUuidShape(trimmedId) || name.trim() === "") return;
  out.push({ id: trimmedId, name });
}

function walk(node: unknown, inheritedId: string | undefined, depth: number, out: ExtractedTopic[]): void {
  if (depth > MAX_EXTRACT_DEPTH) return;
  if (Array.isArray(node)) {
    for (const item of node as unknown[]) walk(item, undefined, depth + 1, out);
    return;
  }
  if (!isRecord(node)) return;

  const ownId = typeof node.topic_id === "string" ? node.topic_id : undefined;
  const id = ownId ?? inheritedId;
  if (id !== undefined) {
    // `name` is accepted only on an object already identified as a topic.
    pushPair(out, id, typeof node.topic_name === "string" ? node.topic_name : node.name);
  }

  // Parallel arrays, e.g. recommendations carry `topic_ids` with `topic_names`.
  if (Array.isArray(node.topic_ids) && Array.isArray(node.topic_names)) {
    const ids = node.topic_ids as unknown[];
    const names = node.topic_names as unknown[];
    const n = Math.min(ids.length, names.length);
    for (let i = 0; i < n; i++) pushPair(out, ids[i], names[i]);
  }

  for (const [key, value] of Object.entries(node)) {
    // A topic detail response keeps its name in a nested `topic` object.
    const passId = key === "topic" && isRecord(value) && value.topic_id === undefined ? id : undefined;
    walk(value, passId, depth + 1, out);
  }
}

/**
 * Collects every topic id paired with a non-empty topic name from a dashboard,
 * gap analysis, gap trend, topic detail or plan response. Entries whose id is not
 * a UUID or whose name is blank are ignored. Never throws.
 */
export function extractTopicsFromResponse(response: unknown): ExtractedTopic[] {
  const out: ExtractedTopic[] = [];
  try {
    walk(response, undefined, 0, out);
  } catch {
    // Extraction is best effort; whatever was collected so far is still valid.
  }
  return out;
}

/** Applies `upsertFromResponse` for every topic found in `response`. */
export function upsertAllFromResponse(
  state: TopicRegistryState,
  response: unknown,
): TopicRegistryState {
  let next = state;
  for (const topic of extractTopicsFromResponse(response)) {
    next = upsertFromResponse(next, topic.id, topic.name);
  }
  return next;
}

// ---------------------------------------------------------------------------
// Persistence per Current_User (Req 7.5, 7.9)
// ---------------------------------------------------------------------------

/** Loads the registry stored for `userId`; empty when absent, unreadable or unparsable. */
export function loadTopicRegistry(
  userId: string,
  adapter: StorageAdapter = localStorageAdapter,
): TopicRegistryState {
  if (userId === "") return emptyRegistry();
  return deserialize(adapter.getString(topicsKey(userId)));
}

/** Writes the full registry for `userId`, replacing any stored (possibly corrupt) data. Returns `false` on failure. */
export function saveTopicRegistry(
  userId: string,
  state: TopicRegistryState,
  adapter: StorageAdapter = localStorageAdapter,
): boolean {
  if (userId === "") return false;
  return adapter.setString(topicsKey(userId), serialize(state));
}

/** Deletes the stored registry for `userId` (sign-out and auth loss, Req 2.6). */
export function clearTopicRegistry(
  userId: string,
  adapter: StorageAdapter = localStorageAdapter,
): boolean {
  if (userId === "") return false;
  return adapter.remove(topicsKey(userId));
}
