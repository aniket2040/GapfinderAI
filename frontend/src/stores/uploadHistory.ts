/**
 * Upload_History: the uploads the Current_User made in this browser, newest first,
 * at most {@link UPLOAD_HISTORY_CAP} entries, persisted per user id in `localStorage`
 * under `gf.uploads.{userId}`.
 *
 * Reducers are pure. Persistence goes through the StorageAdapter, which never throws.
 *
 * Requirements: 6.4, 6.9
 */
import type { DocumentType, IsoDateTime } from "@gapfinder/api-client";
import { localStorageAdapter, uploadsKey, type StorageAdapter } from "./storage";

export const UPLOAD_HISTORY_CAP = 100;

export interface UploadEntry {
  readonly fileName: string;
  readonly documentType: DocumentType;
  readonly fileSizeBytes: number;
  readonly uploadedAt: IsoDateTime;
  readonly status: "processing";
}

export type UploadHistoryState = readonly UploadEntry[];

const DOCUMENT_TYPES: readonly string[] = ["syllabus", "notes", "past_paper"];

/** Prepends `entry` and keeps the {@link UPLOAD_HISTORY_CAP} newest entries. Does not mutate `list`. */
export function add(list: UploadHistoryState, entry: UploadEntry): UploadEntry[] {
  return [entry, ...list].slice(0, UPLOAD_HISTORY_CAP);
}

function isUploadEntry(value: unknown): value is UploadEntry {
  if (typeof value !== "object" || value === null) return false;
  const v = value as Record<string, unknown>;
  return (
    typeof v.fileName === "string" &&
    typeof v.documentType === "string" &&
    DOCUMENT_TYPES.includes(v.documentType) &&
    typeof v.fileSizeBytes === "number" &&
    Number.isFinite(v.fileSizeBytes) &&
    typeof v.uploadedAt === "string" &&
    v.status === "processing"
  );
}

/** Keeps the valid entries of a parsed value, in stored order, up to the cap. */
export function normalize(value: unknown): UploadEntry[] {
  if (!Array.isArray(value)) return [];
  const out: UploadEntry[] = [];
  for (const item of value as unknown[]) {
    if (!isUploadEntry(item)) continue;
    out.push({
      fileName: item.fileName,
      documentType: item.documentType,
      fileSizeBytes: item.fileSizeBytes,
      uploadedAt: item.uploadedAt,
      status: item.status,
    });
    if (out.length >= UPLOAD_HISTORY_CAP) break;
  }
  return out;
}

/** Reads the stored history of `userId`. Returns an empty list for absent or corrupt data. */
export function loadUploadHistory(
  userId: string,
  adapter: StorageAdapter = localStorageAdapter,
): UploadEntry[] {
  const parsed = adapter.getJson(uploadsKey(userId));
  return parsed.ok ? normalize(parsed.value) : [];
}

/** Stores the history of `userId`. Returns `false` when the write failed. */
export function saveUploadHistory(
  userId: string,
  list: UploadHistoryState,
  adapter: StorageAdapter = localStorageAdapter,
): boolean {
  return adapter.setJson(uploadsKey(userId), list.slice(0, UPLOAD_HISTORY_CAP));
}

/** Loads, adds and saves in one step. Returns the new list. */
export function addUpload(
  userId: string,
  entry: UploadEntry,
  adapter: StorageAdapter = localStorageAdapter,
): UploadEntry[] {
  const next = add(loadUploadHistory(userId, adapter), entry);
  saveUploadHistory(userId, next, adapter);
  return next;
}
