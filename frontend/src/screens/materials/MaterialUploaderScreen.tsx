/**
 * Material_Uploader_UI (Req 6.1-6.14, 20.2-20.3).
 *
 * The browser keeps a per-user upload history while the server remains the source of truth for
 * processing states. This screen deliberately keeps its upload, validation, status-refresh, and
 * error semantics separate from the presentation of the guided material-to-quiz workflow.
 */
import { useCallback, useEffect, useId, useRef, useState, type ChangeEvent, type FormEvent } from "react";
import { Link } from "react-router-dom";
import type { DocumentSummary, DocumentType, DocumentUploadResponse } from "@gapfinder/api-client";

import { Button, buttonClassName } from "../../components/Button/Button";
import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
import { Notice } from "../../components/Notice/Notice";
import { PageHeader } from "../../components/PageHeader/PageHeader";
import { PendingIndicator } from "../../components/PendingIndicator";
import { SectionCard } from "../../components/Card/Card";
import { StatusBadge } from "../../components/StatusBadge/StatusBadge";
import { bytesToMegabytes, formatFileSize } from "../../logic/format/bytes";
import { formatLocalDateTime } from "../../logic/format/dates";
import {
  needsStatusPolling,
  resolveUploads,
  uploadStatusLabel,
  type UploadDisplayStatus,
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
const QUIZ_BUILDER_PATH = "/quizzes";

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

/** Maps errors with screen-specific meanings to outcomes. All other errors use ErrorBanner. */
function outcomeForError(err: unknown): UploadOutcome | null {
  if (!isRecord(err) || typeof err.status !== "number") return null;
  const detail = isRecord(err.detail) ? err.detail : {};
  if (err.status === 413) return { kind: "tooLarge", message: tooLargeMessage(detail.max_size_bytes) };
  if (err.status === 415) return { kind: "unsupported", message: unsupportedFormatMessage(detail.supported_formats) };
  if (err.status === 503 && err.code === "PROCESSING_UNAVAILABLE") return { kind: "processingUnavailable" };
  return null;
}

function statusDescription(status: UploadDisplayStatus): string | null {
  if (status === "processing") return "Topics become available after processing completes.";
  if (status === "completed") return "This material is ready to use in a quiz.";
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
  const uploadHeadingId = `${baseId}-upload-heading`;
  const historyHeadingId = `${baseId}-history-heading`;

  const [file, setFile] = useState<File | null>(null);
  const [documentType, setDocumentType] = useState<DocumentType | "">("");
  const [fileError, setFileError] = useState<string | undefined>(undefined);
  const [outcome, setOutcome] = useState<UploadOutcome | null>(null);
  const [stored, setStored] = useState<{ userId: string; list: UploadEntry[] } | null>(null);
  const [documents, setDocuments] = useState<{ userId: string; list: DocumentSummary[] } | null>(null);
  const [statusRefreshFailed, setStatusRefreshFailed] = useState(false);
  const mountedRef = useRef(true);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const submissionRef = useRef<Submission | null>(null);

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

  /** Loads the server's view of documents. Failure retains the last known state (Req 6.14). */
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
    if (pending || submitDisabled || file === null || documentType === "") return;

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
    <section className="page-shell page-shell--form stack stack--lg" aria-labelledby={`${baseId}-heading`} data-testid="material-uploader-screen">
      <PageHeader
        eyebrow="Study materials"
        title="Upload material"
        titleProps={{ id: `${baseId}-heading`, tabIndex: -1 }}
        description="Add a syllabus, notes, or a past paper to ground your next quiz."
      />

      <Notice variant="neutral" title="Processing updates automatically" data-testid="processing-notice">
        {PROCESSING_NOTICE}
      </Notice>

      <SectionCard
        title="Add a study material"
        headingId={uploadHeadingId}
        description="Choose one file and its document type. PDF, TXT and DOCX files up to 50 MB are supported."
        className="material-upload"
      >
        <form onSubmit={handleSubmit} noValidate aria-label="Upload a study material" data-testid="upload-form" className="material-upload__form">
          <div className="field material-upload__drop-area">
            <label className="field__label" htmlFor={fileId}>File</label>
            <p className="field__description">PDF, TXT or DOCX. Maximum file size: 50 MB.</p>
            <input
              id={fileId}
              ref={fileInputRef}
              className="input material-upload__file-input"
              type="file"
              accept={ACCEPT}
              onChange={handleFileChange}
              {...fieldErrorProps(fileId, shownFileError)}
            />
            {file !== null && fileError === undefined ? <p className="material-upload__selected-file">Selected: {file.name}</p> : null}
            <FieldError controlId={fileId} message={shownFileError} />
          </div>

          <div className="field">
            <label className="field__label" htmlFor={typeId}>Document type</label>
            <select
              id={typeId}
              className="select"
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

          <div className="action-cluster material-upload__actions">
            <Button type="submit" disabled={uploadDisabled}>Upload</Button>
          </div>
        </form>

        {pending ? <PendingIndicator label="Uploading material" /> : null}
        <ErrorBanner error={error} onRetry={() => void send("retry")} retryDisabled={pending} />

        {outcome?.kind === "uploaded" ? (
          <Notice variant="success" title="Upload started" role="status" data-testid="upload-success">
            {`${outcome.entry.fileName} was uploaded and is being processed.`}
          </Notice>
        ) : null}
        {outcome?.kind === "unexpected" ? <Notice variant="error" role="alert" data-testid="upload-unexpected">{UNEXPECTED_RESPONSE_MESSAGE}</Notice> : null}
        {outcome?.kind === "tooLarge" ? <Notice variant="error" role="alert" data-testid="upload-too-large">{outcome.message}</Notice> : null}
        {outcome?.kind === "unsupported" ? <Notice variant="error" role="alert" data-testid="upload-unsupported">{outcome.message}</Notice> : null}
        {outcome?.kind === "processingUnavailable" ? (
          <Notice variant="error" role="alert" data-testid="upload-processing-unavailable">{PROCESSING_UNAVAILABLE_MESSAGE}</Notice>
        ) : null}
      </SectionCard>

      <SectionCard
        title="Processing history"
        headingId={historyHeadingId}
        description="Track every file you uploaded in this browser."
        data-testid="upload-history"
        className="material-history"
      >
        {statusRefreshFailed ? <Notice variant="warning" data-testid="upload-status-refresh-failed">{STATUS_REFRESH_FAILED_MESSAGE}</Notice> : null}
        {history.length === 0 ? (
          <p data-testid="upload-history-empty" className="material-history__empty">No uploads yet. Add your first study material above.</p>
        ) : (
          <div className="table-wrap" role="region" aria-labelledby={historyHeadingId} tabIndex={0}>
            <table className="data-table data-table--stacked">
              <caption className="visually-hidden">Uploaded study materials and their processing status</caption>
              <thead>
                <tr>
                  <th scope="col">File name</th>
                  <th scope="col">Document type</th>
                  <th scope="col">Size</th>
                  <th scope="col">Uploaded</th>
                  <th scope="col">Status</th>
                  <th scope="col">Next step</th>
                </tr>
              </thead>
              <tbody>
                {resolved.map(({ entry, status, error: failure }, index) => {
                  const label = uploadStatusLabel(status);
                  const description = statusDescription(status);
                  return (
                    <tr key={`${entry.uploadedAt}-${index}`} data-testid="upload-history-row">
                      <td data-label="File name">{entry.fileName}</td>
                      <td data-label="Document type">{documentTypeLabel(entry.documentType)}</td>
                      <td data-label="Size" className="data-table__numeric">{formatFileSize(entry.fileSizeBytes)}</td>
                      <td data-label="Uploaded">{formatLocalDateTime(entry.uploadedAt)}</td>
                      <td data-label="Status" data-status={status}>
                        <div className="material-history__status">
                          <StatusBadge status={label} />
                          {description ? <span className="material-history__status-description">{description}</span> : null}
                          {failure !== null ? <small data-testid="upload-failure-reason">{`: ${failure}`}</small> : null}
                        </div>
                      </td>
                      <td data-label="Next step" className="data-table__actions">
                        {status === "completed" ? (
                          <Link to={QUIZ_BUILDER_PATH} className={buttonClassName({ variant: "primary", size: "compact" })}>
                            Build a quiz
                          </Link>
                        ) : null}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>
    </section>
  );
}
