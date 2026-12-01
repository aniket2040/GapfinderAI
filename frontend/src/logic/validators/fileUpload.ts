/**
 * Material upload file validator (Req 6.2, 6.3, 6.11).
 * Pure logic: no React or SDK imports.
 */

export const MAX_UPLOAD_BYTES = 52_428_800; // 50 MB
export const ALLOWED_UPLOAD_EXTENSIONS = [".pdf", ".txt", ".docx"] as const;

export const FILE_FORMAT_MESSAGE = "Supported formats: PDF, TXT, DOCX";
export const FILE_SIZE_MESSAGE = "Files can be at most 50 MB";
export const FILE_EMPTY_MESSAGE = "The selected file is empty";

export type FileValidationReason = "format" | "size" | "empty";

export type FileValidationResult =
  | { ok: true }
  | { ok: false; reason: FileValidationReason; message: string };

/**
 * Accepts a file when its name ends in .pdf, .txt or .docx (case-insensitive),
 * its size is greater than 0 and at most 52,428,800 bytes.
 * Rules are checked in the order format, empty, size.
 */
export function validateFile(fileName: string, sizeBytes: number): FileValidationResult {
  const lower = fileName.toLowerCase();
  if (!ALLOWED_UPLOAD_EXTENSIONS.some((ext) => lower.endsWith(ext))) {
    return { ok: false, reason: "format", message: FILE_FORMAT_MESSAGE };
  }
  if (!(sizeBytes > 0)) {
    return { ok: false, reason: "empty", message: FILE_EMPTY_MESSAGE };
  }
  if (sizeBytes > MAX_UPLOAD_BYTES) {
    return { ok: false, reason: "size", message: FILE_SIZE_MESSAGE };
  }
  return { ok: true };
}
