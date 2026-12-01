/** Byte-size formatting (Requirements 6.4, 6.7). Pure, no I/O. */

export const BYTES_PER_KB = 1024;
export const BYTES_PER_MB = 1024 * 1024;

/**
 * Formats a byte count in KB or MB with one decimal place.
 * Sizes below 1 MB are shown in KB; sizes of 1 MB and above in MB.
 * Negative or non-finite inputs are treated as 0.
 */
export function formatFileSize(bytes: number): string {
  const safe = Number.isFinite(bytes) && bytes > 0 ? bytes : 0;
  if (safe < BYTES_PER_MB) {
    return `${(safe / BYTES_PER_KB).toFixed(1)} KB`;
  }
  return `${(safe / BYTES_PER_MB).toFixed(1)} MB`;
}

/**
 * Converts a size limit in bytes to whole-or-fractional megabytes for the
 * 413 message (Requirement 6.7). The result has at most one decimal place and
 * no trailing ".0" (52428800 -> 50).
 */
export function bytesToMegabytes(bytes: number): number {
  const safe = Number.isFinite(bytes) && bytes > 0 ? bytes : 0;
  return Math.round((safe / BYTES_PER_MB) * 10) / 10;
}
