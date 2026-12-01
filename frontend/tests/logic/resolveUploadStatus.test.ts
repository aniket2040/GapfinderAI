/** Unit tests for matching Upload_History entries with the server's document list (Req 6.13, 6.14). */
import type { DocumentSummary } from "@gapfinder/api-client";
import { describe, expect, it } from "vitest";

import {
  instantMs,
  needsStatusPolling,
  resolveUploads,
  uploadStatusLabel,
} from "../../src/logic/uploads/resolveUploadStatus";
import type { UploadEntry } from "../../src/stores/uploadHistory";

function entry(fileName: string, uploadedAt: string): UploadEntry {
  return { fileName, documentType: "notes", fileSizeBytes: 100, uploadedAt, status: "processing" };
}

function document(overrides: Partial<DocumentSummary>): DocumentSummary {
  return {
    document_id: "d1",
    status: "processing",
    file_name: "a.txt",
    file_size: 100,
    mime_type: "text/plain",
    document_type: "notes",
    processing_error: null,
    uploaded_at: "2024-05-01T10:00:00Z",
    processed_at: null,
    ...overrides,
  };
}

describe("instantMs", () => {
  it("treats a timestamp without a zone as UTC", () => {
    expect(instantMs("2024-05-01T10:00:00")).toBe(instantMs("2024-05-01T10:00:00Z"));
  });

  it("honours an explicit offset", () => {
    expect(instantMs("2024-05-01T12:00:00+02:00")).toBe(instantMs("2024-05-01T10:00:00Z"));
  });
});

describe("resolveUploads", () => {
  const history = [entry("c.txt", "2024-05-03T10:00:00Z"), entry("b.txt", "2024-05-02T10:00:00Z")];

  it("keeps the stored status while the server list is not loaded", () => {
    const resolved = resolveUploads(history, null);
    expect(resolved.map((r) => r.status)).toEqual(["processing", "processing"]);
    expect(resolved.every((r) => r.error === null)).toBe(true);
  });

  it("shows the server status of each matching document", () => {
    const resolved = resolveUploads(history, [
      document({ file_name: "c.txt", uploaded_at: "2024-05-03T10:00:00Z", status: "completed" }),
      document({
        file_name: "b.txt",
        uploaded_at: "2024-05-02T10:00:00Z",
        status: "failed",
        processing_error: "No text could be found in this document.",
      }),
    ]);
    expect(resolved.map((r) => r.status)).toEqual(["completed", "failed"]);
    expect(resolved.map((r) => r.error)).toEqual([null, "No text could be found in this document."]);
  });

  it("matches on file name and time, not on file name alone", () => {
    const resolved = resolveUploads(
      [entry("same.txt", "2024-05-02T10:00:00Z"), entry("same.txt", "2024-05-01T10:00:00Z")],
      [
        document({ file_name: "same.txt", uploaded_at: "2024-05-02T10:00:00Z", status: "completed" }),
        document({ file_name: "same.txt", uploaded_at: "2024-05-01T10:00:00Z", status: "failed" }),
      ],
    );
    expect(resolved.map((r) => r.status)).toEqual(["completed", "failed"]);
  });

  it("matches timestamps that differ by rounding or a missing zone", () => {
    const resolved = resolveUploads(
      [entry("a.txt", "2024-05-01T10:00:00.123456Z")],
      [document({ file_name: "a.txt", uploaded_at: "2024-05-01T10:00:00.123456", status: "completed" })],
    );
    expect(resolved[0]?.status).toBe("completed");
  });

  it("marks an entry the server does not list as unknown", () => {
    const resolved = resolveUploads(history, []);
    expect(resolved.map((r) => r.status)).toEqual(["unknown", "unknown"]);
  });

  it("ignores a blank failure reason", () => {
    const resolved = resolveUploads(
      [entry("a.txt", "2024-05-01T10:00:00Z")],
      [document({ status: "failed", processing_error: "  " })],
    );
    expect(resolved[0]).toMatchObject({ status: "failed", error: null });
  });

  it("does not show a failure reason for documents that did not fail", () => {
    const resolved = resolveUploads(
      [entry("a.txt", "2024-05-01T10:00:00Z")],
      [document({ status: "completed", processing_error: "stale" })],
    );
    expect(resolved[0]?.error).toBeNull();
  });
});

describe("needsStatusPolling", () => {
  const history = [entry("a.txt", "2024-05-01T10:00:00Z")];

  it("polls only while the server reports a processing document", () => {
    expect(needsStatusPolling(history, null)).toBe(false);
    expect(needsStatusPolling(history, [document({ status: "processing" })])).toBe(true);
    expect(needsStatusPolling(history, [document({ status: "completed" })])).toBe(false);
    expect(needsStatusPolling(history, [document({ status: "failed" })])).toBe(false);
    expect(needsStatusPolling(history, [])).toBe(false);
  });
});

describe("uploadStatusLabel", () => {
  it("shows the status word and calls an unmatched entry unavailable", () => {
    expect(uploadStatusLabel("completed")).toBe("completed");
    expect(uploadStatusLabel("unknown")).toBe("unavailable");
  });
});
