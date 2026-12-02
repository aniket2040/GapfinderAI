/**
 * Upload status for the Upload_History.
 *
 * The history is kept in the browser and records every upload as `processing`. The server
 * knows how processing ended, so each entry is matched to the user's documents from
 * `GET /api/materials` by file name and upload time and shows the server's status
 * (`processing`, `completed` or `failed`) and, for failed documents, the reason. Pure.
 *
 * Requirements: 6.13, 6.14
 */
import type { DocumentSummary, UploadStatus } from "@gapfinder/api-client";
import type { UploadEntry } from "../../stores/uploadHistory";

/** `unknown`: the server list was loaded but holds no matching document. */
export type UploadDisplayStatus = UploadStatus | "unknown";

export interface ResolvedUpload {
  readonly entry: UploadEntry;
  readonly status: UploadDisplayStatus;
  /** Why processing failed; set only for failed documents the server explained. */
  readonly error: string | null;
}

/** Timestamps of the same upload may differ by rounding or by a missing zone suffix. */
const MATCH_TOLERANCE_MS = 1000;
const HAS_ZONE = /T.*(?:Z|[+-]\d{2}(?::?\d{2})?)$/i;

/** Milliseconds since the epoch of an ISO timestamp; one without a zone counts as UTC. */
export function instantMs(iso: string): number {
  return Date.parse(HAS_ZONE.test(iso) ? iso : `${iso}Z`);
}

/**
 * Pairs every history entry with the server's view of its document. While the server list
 * has not been loaded (`documents` is `null`) entries keep their stored status.
 */
export function resolveUploads(
  history: readonly UploadEntry[],
  documents: readonly DocumentSummary[] | null,
): ResolvedUpload[] {
  return history.map((entry) => {
    if (documents === null) return { entry, status: entry.status, error: null };
    const uploadedAt = instantMs(entry.uploadedAt);
    const document = documents.find(
      (candidate) =>
        candidate.file_name === entry.fileName &&
        Math.abs(instantMs(candidate.uploaded_at) - uploadedAt) <= MATCH_TOLERANCE_MS,
    );
    if (document === undefined) return { entry, status: "unknown", error: null };
    const reason = document.status === "failed" ? document.processing_error?.trim() : "";
    return { entry, status: document.status, error: reason ? reason : null };
  });
}

/** True while the server still reports a document of the list as processing. */
export function needsStatusPolling(
  history: readonly UploadEntry[],
  documents: readonly DocumentSummary[] | null,
): boolean {
  if (documents === null) return false;
  return resolveUploads(history, documents).some((item) => item.status === "processing");
}

/** Text shown in the status column. */
export function uploadStatusLabel(status: UploadDisplayStatus): string {
  return status === "unknown" ? "unavailable" : status;
}
