/**
 * Filter_Panel <-> screen address codec (Requirements 11.1-11.9).
 *
 * Pure logic: no React, no SDK runtime imports, no I/O.
 *
 * Address format (query string):
 *   topic_ids=<uuid>,<uuid>,...   comma-separated; repeated `topic_ids` params are also accepted on decode
 *   since=YYYY-MM-DD              calendar date in the browser's local time zone
 *   until=YYYY-MM-DD
 *   completed_only=true|false     written only when true
 * Empty filters are left out of the address.
 */
import type { GapFilters, IsoDate, Uuid } from "@gapfinder/api-client";

export interface FilterSelection {
  /** 0-50 distinct topic ids. */
  topicIds: Uuid[];
  /** Calendar date, inclusive start. `null` leaves the start open. */
  since: IsoDate | null;
  /** Calendar date, inclusive end. `null` leaves the end open. */
  until: IsoDate | null;
  completedOnly: boolean;
}

export interface DecodeResult {
  selection: FilterSelection;
  /** Address keys from which at least one invalid value was dropped (Req 11.9). */
  droppedKeys: string[];
}

export const MAX_FILTER_TOPICS = 50;

export const FILTER_KEYS = {
  topicIds: "topic_ids",
  since: "since",
  until: "until",
  completedOnly: "completed_only",
} as const;

export const MAX_TOPICS_MESSAGE = "At most 50 topics can be selected.";
export const DATE_ORDER_MESSAGE = "The end date must not be earlier than the start date.";

export const EMPTY_SELECTION: FilterSelection = {
  topicIds: [],
  since: null,
  until: null,
  completedOnly: false,
};

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const DATE_RE = /^(\d{4})-(\d{2})-(\d{2})$/;

export function isValidTopicId(value: string): boolean {
  return UUID_RE.test(value);
}

/** True for strings of the form YYYY-MM-DD that name a real calendar date (year 0001-9999). */
export function isValidCalendarDate(value: string): boolean {
  const m = DATE_RE.exec(value);
  if (!m) return false;
  const year = Number(m[1]);
  const month = Number(m[2]);
  const day = Number(m[3]);
  if (year < 1 || month < 1 || month > 12 || day < 1) return false;
  const probe = new Date(0);
  probe.setUTCFullYear(year, month - 1, day);
  return (
    probe.getUTCFullYear() === year && probe.getUTCMonth() === month - 1 && probe.getUTCDate() === day
  );
}

/** Removes duplicates (ignoring letter case), keeping the first occurrence and its original casing. */
function dedupeTopicIds(ids: readonly string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const id of ids) {
    const key = id.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(id);
    }
  }
  return out;
}

/** Calendar dates compare correctly as strings because the format is fixed-width. */
function isDateOrderValid(since: IsoDate | null, until: IsoDate | null): boolean {
  return since === null || until === null || since <= until;
}

// ---------------------------------------------------------------------------
// Selection guards (Req 11.2, 11.3)
// ---------------------------------------------------------------------------

export type AddTopicResult =
  | { ok: true; selection: FilterSelection }
  | { ok: false; reason: "max_topics" | "invalid_id"; message: string; selection: FilterSelection };

/**
 * Adds a topic to the selection. When 50 topics are already selected, the add is
 * rejected and the existing selection is returned unchanged (Req 11.2). Adding an
 * id that is already selected (ignoring case) is a no-op that succeeds.
 */
export function addTopic(selection: FilterSelection, topicId: Uuid): AddTopicResult {
  if (!isValidTopicId(topicId)) {
    return { ok: false, reason: "invalid_id", message: "Topic id must be a valid UUID.", selection };
  }
  const lower = topicId.toLowerCase();
  if (selection.topicIds.some((id) => id.toLowerCase() === lower)) {
    return { ok: true, selection };
  }
  if (selection.topicIds.length >= MAX_FILTER_TOPICS) {
    return { ok: false, reason: "max_topics", message: MAX_TOPICS_MESSAGE, selection };
  }
  return { ok: true, selection: { ...selection, topicIds: [...selection.topicIds, topicId] } };
}

export function removeTopic(selection: FilterSelection, topicId: Uuid): FilterSelection {
  const lower = topicId.toLowerCase();
  return { ...selection, topicIds: selection.topicIds.filter((id) => id.toLowerCase() !== lower) };
}

/**
 * Returns the end-date field error when the start date is later than the end date
 * (Req 11.3), or `null` when the pair is acceptable.
 */
export function validateDateRange(since: IsoDate | null, until: IsoDate | null): string | null {
  return isDateOrderValid(since, until) ? null : DATE_ORDER_MESSAGE;
}

export type SetDatesResult =
  | { ok: true; selection: FilterSelection }
  | { ok: false; endDateError: string; selection: FilterSelection };

/** Sets both dates; on a start-after-end pair, rejects and returns the previous selection unchanged. */
export function setDates(
  selection: FilterSelection,
  since: IsoDate | null,
  until: IsoDate | null,
): SetDatesResult {
  const error = validateDateRange(since, until);
  if (error !== null) return { ok: false, endDateError: error, selection };
  return { ok: true, selection: { ...selection, since, until } };
}

/** True when the selection satisfies every rule of Req 11.1-11.3 (and so can be applied). */
export function isSelectionValid(selection: FilterSelection): boolean {
  const ids = selection.topicIds;
  return (
    ids.length <= MAX_FILTER_TOPICS &&
    new Set(ids.map((id) => id.toLowerCase())).size === ids.length &&
    ids.every(isValidTopicId) &&
    (selection.since === null || isValidCalendarDate(selection.since)) &&
    (selection.until === null || isValidCalendarDate(selection.until)) &&
    isDateOrderValid(selection.since, selection.until)
  );
}

/** Equality where the order of topic ids (and their letter case) does not matter. */
export function selectionsEqual(a: FilterSelection, b: FilterSelection): boolean {
  if (a.since !== b.since || a.until !== b.until || a.completedOnly !== b.completedOnly) return false;
  const left = a.topicIds.map((id) => id.toLowerCase()).sort();
  const right = b.topicIds.map((id) => id.toLowerCase()).sort();
  return left.length === right.length && left.every((id, i) => id === right[i]);
}

// ---------------------------------------------------------------------------
// encode / decode (Req 11.6-11.9)
// ---------------------------------------------------------------------------

/** Query-string entries for a selection; empty or off filters are omitted (Req 11.6, 11.7). */
export function encode(selection: FilterSelection): Record<string, string> {
  const out: Record<string, string> = {};
  const ids = dedupeTopicIds(selection.topicIds);
  if (ids.length > 0) out[FILTER_KEYS.topicIds] = ids.join(",");
  if (selection.since !== null) out[FILTER_KEYS.since] = selection.since;
  if (selection.until !== null) out[FILTER_KEYS.until] = selection.until;
  if (selection.completedOnly) out[FILTER_KEYS.completedOnly] = "true";
  return out;
}

/** Reads the single value of a key. Returns `absent`, `invalid` (repeated key) or the value. */
function readSingle(params: URLSearchParams, key: string): { kind: "absent" } | { kind: "invalid" } | { kind: "value"; value: string } {
  const all = params.getAll(key);
  if (all.length === 0) return { kind: "absent" };
  if (all.length > 1) return { kind: "invalid" };
  const value = all[0].trim();
  return value === "" ? { kind: "absent" } : { kind: "value", value };
}

/**
 * Parses filter values from an address. Each key is validated on its own and only
 * the invalid values are dropped (Req 11.9):
 *  - a topic id that is not a UUID is dropped, valid ids are kept;
 *  - more than 50 distinct valid topic ids drops the whole `topic_ids` key;
 *  - a date that is not a real calendar date is dropped;
 *  - when both dates are valid but start is later than end, `until` is dropped;
 *  - `completed_only` other than `true` or `false` is dropped.
 * Keys that lost at least one value are listed in `droppedKeys`. Unknown keys are ignored.
 */
export function decode(params: URLSearchParams): DecodeResult {
  const dropped: string[] = [];
  const drop = (key: string): void => {
    if (!dropped.includes(key)) dropped.push(key);
  };

  // topic_ids: repeated params and comma-separated values are both accepted.
  const rawIds = params
    .getAll(FILTER_KEYS.topicIds)
    .flatMap((v) => v.split(","))
    .map((v) => v.trim())
    .filter((v) => v !== "");
  // Duplicates are merged silently; only malformed ids count as dropped values.
  if (rawIds.some((v) => !isValidTopicId(v))) drop(FILTER_KEYS.topicIds);
  let topicIds = dedupeTopicIds(rawIds.filter(isValidTopicId));
  if (topicIds.length > MAX_FILTER_TOPICS) {
    topicIds = [];
    drop(FILTER_KEYS.topicIds);
  }

  const readDate = (key: string): IsoDate | null => {
    const r = readSingle(params, key);
    if (r.kind === "absent") return null;
    if (r.kind === "invalid" || !isValidCalendarDate(r.value)) {
      drop(key);
      return null;
    }
    return r.value;
  };

  const since = readDate(FILTER_KEYS.since);
  let until = readDate(FILTER_KEYS.until);
  if (!isDateOrderValid(since, until)) {
    until = null;
    drop(FILTER_KEYS.until);
  }

  let completedOnly = false;
  const completed = readSingle(params, FILTER_KEYS.completedOnly);
  if (completed.kind === "invalid") {
    drop(FILTER_KEYS.completedOnly);
  } else if (completed.kind === "value") {
    if (completed.value === "true") completedOnly = true;
    else if (completed.value !== "false") drop(FILTER_KEYS.completedOnly);
  }

  return { selection: { topicIds, since, until, completedOnly }, droppedKeys: dropped };
}

// ---------------------------------------------------------------------------
// toRequestParams (Req 11.5)
// ---------------------------------------------------------------------------

function parseDateParts(date: IsoDate): [number, number, number] {
  const m = DATE_RE.exec(date);
  if (!m) throw new RangeError(`Invalid calendar date: ${date}`);
  return [Number(m[1]), Number(m[2]), Number(m[3])];
}

/** Start of the calendar date (00:00:00.000) in the browser's local time zone, as an ISO instant. */
export function startOfDayIso(date: IsoDate): string {
  const [y, m, d] = parseDateParts(date);
  const dt = new Date(0);
  dt.setFullYear(y, m - 1, d);
  dt.setHours(0, 0, 0, 0);
  return dt.toISOString();
}

/** End of the calendar date (23:59:59.999, inclusive) in the browser's local time zone, as an ISO instant. */
export function endOfDayIso(date: IsoDate): string {
  const [y, m, d] = parseDateParts(date);
  const dt = new Date(0);
  dt.setFullYear(y, m - 1, d);
  dt.setHours(23, 59, 59, 999);
  return dt.toISOString();
}

/**
 * Builds the API filter parameters. `since` is the start of the start date, `until`
 * the end of the end date; empty topic lists and dates are omitted and
 * `completed_only` is always present.
 */
export function toRequestParams(selection: FilterSelection): GapFilters {
  const params: GapFilters = { completed_only: selection.completedOnly };
  const ids = dedupeTopicIds(selection.topicIds);
  if (ids.length > 0) params.topic_ids = ids;
  if (selection.since !== null) params.since = startOfDayIso(selection.since);
  if (selection.until !== null) params.until = endOfDayIso(selection.until);
  return params;
}
