/**
 * Material_Uploader_UI (Req 6.1-6.12).
 *
 * The user picks one file and a document type (none preselected) and uploads it with
 * `POST /api/materials/upload`. The upload control is disabled while no file or no document
 * type is chosen (6.10) and while a request is pending or a 429 countdown runs (4.4, 5.4).
 *
 * Screen-specific outcomes never reach the generic error table. The request function turns
 * them into an outcome, so the form values follow the requirement of each branch:
 * - 202 with an upload response: entry added to the Upload_History, picker and type cleared (6.4).
 * - 2xx that is not a valid upload response: "unexpected server response", history, file and
 *   type unchanged (6.5).
 * - 413: size limit from `max_size_bytes` (50 MB when absent), file and type kept (6.7).
 * - 415: formats from `supported_formats` (PDF, TXT and DOCX when absent), type kept, file
 *   cleared (6.12).
 * - 503 `PROCESSING_UNAVAILABLE`: "saved but could not be queued", file picker cleared (6.8).
 * Every other failure goes through `useRequest` and `ErrorBanner`.
 *
 * Limitation: `GapFinderClient.uploadMaterial` resolves with the response body and does not
 * expose the HTTP status. A 2xx other than 202 is therefore recognised by its body: a
 * response that is not a complete upload response with status `processing` counts as
 * unexpected (6.5).
 */
import { useCallback, useEffect, useId, useRef, useState, type ChangeEvent, type FormEvent } from "react";
import type { DocumentSummary, DocumentType, DocumentUploadResponse } from "@gapfinder/api-client";

import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
import { PendingIndicator } from "../../components/PendingIndicator";
import { bytesToMegabytes, formatFileSize } from "../../logic/format/bytes";
import { formatLocalDateTime } from "../../logic/format/dates";
import {
  needsStatusPolling,
  resolveUploads,
  uploadStatusLabel,
} from "../../logic/uploads/resolveUploadStatus";
import {
  ALLOWED_UPLOAD_EXTENSIONS,
  MAX_UPLOAD_BYTES,
  validateFile,
} from "../../logic/validators/fileUpload";
import { useRequest } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";
import { addUpload, loadUploadHistory, type UploadEntry } from "../../stores/uploadHistory";

/** Req 6.6. */
export const PROCESSING_NOTICE =
  "Processing runs in the background. The status of each upload below updates automatically when processing completes or fails.";
/** Req 6.14. */
export const STATUS_REFRESH_FAILED_MESSAGE =
  "The latest processing status could not be loaded. The statuses shown may be out of date.";

/** How often the server is asked for the status of uploads that are still processing (Req 6.13). */
export const STATUS_POLL_INTERVAL_MS = 3000;
/** Largest history the server list can cover (the Upload_History keeps 100 entries). */
const STATUS_LIST_LIMIT = 200;
/** Req 6.5. */
export const UNEXPECTED_RESPONSE_MESSAGE =
  "The server sent an unexpected response, so the upload could not be confirmed.";
/** Req 6.8. */
export const PROCESSING_UNAVAILABLE_MESSAGE =
  "The file was saved but could not be queued for processing.";

const DEFAULT_MAX_MB = bytesToMegabytes(MAX_UPLOAD_BYTES);
const DEFAULT_FORMATS: readonly string[] = ["PDF", "TXT", "DOCX"];
const ACCEPT = ALLOWED_UPLOAD_EXTENSIONS.join(",");
const REQUEST_KEY = "materials:upload";

export const DOCUMENT_TYPE_OPTIONS: ReadonlyArray<{ value: DocumentType; label: string }> = [
  { value: "syllabus", label: "Syllabus" },
  { value: "notes", label: "Notes" },
  { value: "past_paper", label: "Past paper" },
];

function documentTypeLabel(type: DocumentType): string {
  return DOCUMENT_TYPE_OPTIONS.find((option) => option.value === type)?.label ?? type;
}

/** Message of Req 6.7: the limit in MB from `max_size_bytes`, or 50 MB when it is absent. */
export function tooLargeMessage(maxSizeBytes: unknown): string {
  const mb =
    typeof maxSizeBytes === "number" && Number.isFinite(maxSizeBytes) && maxSizeBytes > 0
      ? bytesToMegabytes(maxSizeBytes)
      : DEFAULT_MAX_MB;
  return `The file is too large. Files can be at most ${mb} MB.`;
}

/** Message of Req 6.12: the formats from `supported_formats`, or PDF, TXT and DOCX when absent. */
export function unsupportedFormatMessage(supportedFormats: unknown): string {
  const listed = Array.isArray(supportedFormats)
    ? supportedFormats.filter((item): item is string => typeof item === "string" && item.trim() !== "")
    : [];
  const formats = listed.length > 0 ? listed : DEFAULT_FORMATS;
  return `This file format is not supported. Supported formats: ${formats.join(", ")}.`;
}

type UploadOutcome =
  | { kind: "uploaded"; entry: UploadEntry; document: DocumentSummary }
  | { kind: "unexpected" }
  | { kind: "tooLarge"; message: string }
  | { kind: "unsupported"; message: string }
  | { kind: "processingUnavailable" };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

const DOCUMENT_TYPES: readonly string[] = DOCUMENT_TYPE_OPTIONS.map((option) => option.value);

/** True when `value` is a complete upload response of an accepted (processing) upload. */
function isAcceptedUpload(value: unknown): value is DocumentUploadResponse {
  if (!isRecord(value)) return false;
  return (
    typeof value.file_name === "string" &&
    typeof value.document_type === "string" &&
    DOCUMENT_TYPES.includes(value.document_type) &&
    typeof value.file_size === "number" &&
    Number.isFinite(value.file_size) &&
    typeof value.uploaded_at === "string" &&
    value.status === "processing"
  );
}

/** Maps the errors with a screen-specific meaning to an outcome. Returns `null` for all others. */
function outcomeForError(err: unknown): UploadOutcome | null {
  if (!isRecord(err) || typeof err.status !== "number") return null;
  const detail = isRecord(err.detail) ? err.detail : {};
  if (err.status === 413) return { kind: "tooLarge", message: tooLargeMessage(detail.max_size_bytes) };
  if (err.status === 415) {
    return { kind: "unsupported", message: unsupportedFormatMessage(detail.supported_formats) };
  }
  if (err.status === 503 && err.code === "PROCESSING_UNAVAILABLE") return { kind: "processingUnavailable" };
  return null;
}

interface Submission {
  file: File;
  documentType: DocumentType;
}

/** `pollIntervalMs` is the delay between status checks while an upload is processing (tests shorten it). */
export function MaterialUploaderScreen({
  pollIntervalMs = STATUS_POLL_INTERVAL_MS,
}: { pollIntervalMs?: number } = {}) {
  const { user, getClient } = useSession();
  const userId = user?.id ?? "";
  const baseId = useId();
  const fileId = `${baseId}-file`;
  const typeId = `${baseId}-type`;

  const [file, setFile] = useState<File | null>(null);
  const [documentType, setDocumentType] = useState<DocumentType | "">("");
  const [fileError, setFileError] = useState<string | undefined>(undefined);
  const [outcome, setOutcome] = useState<UploadOutcome | null>(null);
  const [stored, setStored] = useState<{ userId: string; list: UploadEntry[] } | null>(null);
  // The user's documents as the server reports them. `null` until the first list arrives.
  const [documents, setDocuments] = useState<{ userId: string; list: DocumentSummary[] } | null>(null);
  const [statusRefreshFailed, setStatusRefreshFailed] = useState(false);
  const mountedRef = useRef(true);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // The input of the last valid submit. The request function reads it, so a retry resends it.
  const submissionRef = useRef<Submission | null>(null);

  // Only the entries of the signed-in user are shown (Req 6.9).
  const history = stored !== null && stored.userId === userId ? stored.list : loadUploadHistory(userId);
  const serverDocuments = documents !== null && documents.userId === userId ? documents.list : null;
  const resolved = resolveUploads(history, serverDocuments);
  const polling = needsStatusPolling(history, serverDocuments);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  /** Loads the server's view of the user's documents. Failures keep the last known list. */
  const refreshStatuses = useCallback(async (): Promise<void> => {
    if (userId === "") return;
    try {
      const response = await getClient().listMaterials({ limit: STATUS_LIST_LIMIT });
      if (!mountedRef.current) return;
      setDocuments({ userId, list: response.documents });
      setStatusRefreshFailed(false);
    } catch {
      if (mountedRef.current) setStatusRefreshFailed(true);
    }
  }, [getClient, userId]);

  // Load the statuses when the screen opens, then keep asking while an upload is processing.
  useEffect(() => {
    void refreshStatuses();
  }, [refreshStatuses]);

  useEffect(() => {
    if (!polling) return undefined;
    const timer = setInterval(() => void refreshStatuses(), pollIntervalMs);
    return () => clearInterval(timer);
  }, [polling, pollIntervalMs, refreshStatuses]);

  const request = useRequest<UploadOutcome>(
    REQUEST_KEY,
    async (signal) => {
      const submission = submissionRef.current;
      if (submission === null) throw new Error("No upload to send.");
      try {
        const response: unknown = await getClient().uploadMaterial(
          {
            file: submission.file,
            file_name: submission.file.name,
            document_type: submission.documentType,
          },
          { signal },
        );
        if (!isAcceptedUpload(response)) return { kind: "unexpected" };
        return {
          kind: "uploaded",
          entry: {
            fileName: response.file_name,
            documentType: response.document_type,
            fileSizeBytes: response.file_size,
            uploadedAt: response.uploaded_at,
            status: "processing",
          },
          document: {
            document_id: response.document_id,
            status: "processing",
            file_name: response.file_name,
            file_size: response.file_size,
            mime_type: response.mime_type,
            document_type: response.document_type,
            uploaded_at: response.uploaded_at,
          },
        };
      } catch (err) {
        const mapped = outcomeForError(err);
        if (mapped !== null) return mapped;
        throw err;
      }
    },
    { knownFields: ["file", "document_type"] },
  );
  const { pending, submitDisabled, error } = request;

  function clearFile(): void {
    setFile(null);
    setFileError(undefined);
    if (fileInputRef.current !== null) fileInputRef.current.value = "";
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>): void {
    const picked = event.target.files?.[0] ?? null;
    setOutcome(null);
    request.clearError();
    setFile(picked);
    if (picked === null) {
      setFileError(undefined);
      return;
    }
    const result = validateFile(picked.name, picked.size);
    setFileError(result.ok ? undefined : result.message);
  }

  function handleTypeChange(event: ChangeEvent<HTMLSelectElement>): void {
    setOutcome(null);
    setDocumentType(event.target.value as DocumentType | "");
  }

  function applyOutcome(result: UploadOutcome): void {
    setOutcome(result);
    switch (result.kind) {
      case "uploaded":
        if (userId !== "") {
          setStored({ userId, list: addUpload(userId, result.entry) });
          // Show the new upload as processing at once; the next status check replaces it.
          setDocuments((previous) =>
            previous !== null && previous.userId === userId
              ? { userId, list: [result.document, ...previous.list] }
              : previous,
          );
        }
        void refreshStatuses();
        clearFile();
        setDocumentType("");
        break;
      case "unsupported":
      case "processingUnavailable":
        clearFile();
        break;
      default:
        break;
    }
  }

  async function send(action: "run" | "retry"): Promise<void> {
    setOutcome(null);
    const result = action === "run" ? await request.run() : await request.retry();
    if (result !== undefined) applyOutcome(result);
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (pending || submitDisabled) return;
    if (file === null || documentType === "") return;

    const result = validateFile(file.name, file.size);
    if (!result.ok) {
      setFileError(result.message);
      return;
    }
    setFileError(undefined);
    submissionRef.current = { file, documentType };
    void send("run");
  }

  const server = error?.kind === "field" ? error.fieldErrors : {};
  const shownFileError = fileError ?? server.file;
  const typeError = server.document_type;
  const uploadDisabled = file === null || documentType === "" || submitDisabled;

  return (
    <section aria-labelledby={`${baseId}-heading`} data-testid="material-uploader-screen">
      <h1 id={`${baseId}-heading`} tabIndex={-1}>
        Materials
      </h1>

      <p data-testid="processing-notice">{PROCESSING_NOTICE}</p>

      <form onSubmit={handleSubmit} noValidate aria-label="Upload a study material" data-testid="upload-form">
        <div>
          <label htmlFor={fileId}>File (PDF, TXT or DOCX, up to 50 MB)</label>
          <input
            id={fileId}
            ref={fileInputRef}
            type="file"
            accept={ACCEPT}
            onChange={handleFileChange}
            {...fieldErrorProps(fileId, shownFileError)}
          />
          <FieldError controlId={fileId} message={shownFileError} />
        </div>

        <div>
          <label htmlFor={typeId}>Document type</label>
          <select
            id={typeId}
            value={documentType}
            onChange={handleTypeChange}
            {...fieldErrorProps(typeId, typeError)}
          >
            <option value="">Choose a document type</option>
            {DOCUMENT_TYPE_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
          <FieldError controlId={typeId} message={typeError} />
        </div>

        <button type="submit" disabled={uploadDisabled}>
          Upload
        </button>
      </form>

      {pending ? <PendingIndicator label="Uploading" /> : null}

      <ErrorBanner error={error} onRetry={() => void send("retry")} retryDisabled={pending} />

      {outcome?.kind === "uploaded" ? (
        <p role="status" data-testid="upload-success">
          {`${outcome.entry.fileName} was uploaded and is being processed.`}
        </p>
      ) : null}
      {outcome?.kind === "unexpected" ? (
        <p role="alert" data-testid="upload-unexpected">
          {UNEXPECTED_RESPONSE_MESSAGE}
        </p>
      ) : null}
      {outcome?.kind === "tooLarge" ? (
        <p role="alert" data-testid="upload-too-large">
          {outcome.message}
        </p>
      ) : null}
      {outcome?.kind === "unsupported" ? (
        <p role="alert" data-testid="upload-unsupported">
          {outcome.message}
        </p>
      ) : null}
      {outcome?.kind === "processingUnavailable" ? (
        <p role="alert" data-testid="upload-processing-unavailable">
          {PROCESSING_UNAVAILABLE_MESSAGE}
        </p>
      ) : null}

      <section aria-labelledby={`${baseId}-history-heading`} data-testid="upload-history">
        <h2 id={`${baseId}-history-heading`}>Upload history</h2>
        {statusRefreshFailed ? <p data-testid="upload-status-refresh-failed">{STATUS_REFRESH_FAILED_MESSAGE}</p> : null}
        {history.length === 0 ? (
          <p data-testid="upload-history-empty">No uploads yet.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th scope="col">File name</th>
                <th scope="col">Document type</th>
                <th scope="col">Size</th>
                <th scope="col">Uploaded</th>
                <th scope="col">Status</th>
              </tr>
            </thead>
            <tbody>
              {resolved.map(({ entry, status, error: failure }, index) => (
                <tr key={`${entry.uploadedAt}-${index}`} data-testid="upload-history-row">
                  <td>{entry.fileName}</td>
                  <td>{documentTypeLabel(entry.documentType)}</td>
                  <td>{formatFileSize(entry.fileSizeBytes)}</td>
                  <td>{formatLocalDateTime(entry.uploadedAt)}</td>
                  <td data-status={status}>
                    {uploadStatusLabel(status)}
                    {failure !== null ? <small data-testid="upload-failure-reason">{`: ${failure}`}</small> : null}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </section>
  );
}
