/**
 * Integration tests for the Material_Uploader_UI (the real `MaterialUploaderScreen`).
 *
 * The screen runs with the real `SessionProvider`, `SessionManager`, SDK client, request
 * runner and Upload_History store. Only the network is replaced by a fake `fetch`.
 *
 * Covers the 202 success path, each error branch (2xx other than 202, 413, 415, 503
 * `PROCESSING_UNAVAILABLE`), the always-visible processing notice and the per-user
 * persistence of the Upload_History.
 *
 * Requirements: 6.4, 6.5, 6.7, 6.8, 6.9, 6.12 (and 6.6 for the notice)
 */
import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { SessionProvider } from "../../src/session/SessionProvider";
import { SessionManager } from "../../src/session/SessionManager";
import { formatFileSize } from "../../src/logic/format/bytes";
import { formatLocalDateTime } from "../../src/logic/format/dates";
import {
  MaterialUploaderScreen,
  PROCESSING_NOTICE,
  PROCESSING_UNAVAILABLE_MESSAGE,
  STATUS_REFRESH_FAILED_MESSAGE,
  UNEXPECTED_RESPONSE_MESSAGE,
} from "../../src/screens/materials/MaterialUploaderScreen";
import { uploadsKey } from "../../src/stores/storage";
import { UPLOAD_HISTORY_CAP, type UploadEntry } from "../../src/stores/uploadHistory";

const BASE = "http://api.test";
const USER_A = "11111111-1111-4111-8111-111111111111";
const USER_B = "22222222-2222-4222-8222-222222222222";
const UPLOAD_PATH = "/api/materials/upload";
const LIST_PATH = "/api/materials";

// ---------------------------------------------------------------------------
// Fake backend and session helpers
// ---------------------------------------------------------------------------

function b64url(value: unknown): string {
  return btoa(JSON.stringify(value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function accessFor(sub: string): string {
  return `${b64url({ alg: "none", typ: "JWT" })}.${b64url({ sub, role: "student" })}.sig`;
}

function jsonResponse(body: unknown, status: number): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

type Responder = () => Response;

interface RecordedUpload {
  authorization: string | undefined;
  method: string;
  file: File | null;
  documentType: string | null;
}

class FakeBackend {
  readonly uploads: RecordedUpload[] = [];
  private readonly queues = new Map<string, Responder[]>();

  on(path: string, ...responders: Responder[]): this {
    this.queues.set(path, [...(this.queues.get(path) ?? []), ...responders]);
    return this;
  }

  readonly fetch: typeof fetch = async (input, init) => {
    const url = new URL(String(input));
    if (url.pathname === UPLOAD_PATH) {
      const headers = (init?.headers ?? {}) as Record<string, string>;
      const form = init?.body;
      this.uploads.push({
        authorization: headers["Authorization"],
        method: init?.method ?? "GET",
        file: form instanceof FormData ? (form.get("file") as File | null) : null,
        documentType: form instanceof FormData ? (form.get("document_type") as string | null) : null,
      });
    }
    const next = this.queues.get(url.pathname)?.shift();
    if (next === undefined) return jsonResponse({ detail: "unexpected call" }, 500);
    return next();
  };
}

const loginAs = (userId: string): Responder => () =>
  jsonResponse(
    { access_token: accessFor(userId), refresh_token: `refresh-${userId}`, token_type: "bearer" },
    200,
  );
const noContent: Responder = () => new Response(null, { status: 204 });

function accepted(overrides: Record<string, unknown> = {}): Responder {
  return () =>
    jsonResponse(
      {
        file_name: "syllabus.pdf",
        document_type: "syllabus",
        file_size: 2048,
        uploaded_at: "2024-05-01T10:00:00Z",
        status: "processing",
        ...overrides,
      },
      202,
    );
}

const failWith = (status: number, detail: unknown): Responder => () => jsonResponse({ detail }, status);

async function signedInManager(backend: FakeBackend, userId: string): Promise<SessionManager> {
  backend.on("/api/auth/login", loginAs(userId));
  const manager = new SessionManager({ baseUrl: BASE, fetch: backend.fetch });
  await manager.login(`${userId}@example.test`, "password-1");
  expect(manager.getState().status).toBe("signedIn");
  return manager;
}

function renderScreen(manager: SessionManager, pollIntervalMs?: number) {
  return render(
    <MemoryRouter>
      <SessionProvider manager={manager}>
        <MaterialUploaderScreen {...(pollIntervalMs === undefined ? {} : { pollIntervalMs })} />
      </SessionProvider>
    </MemoryRouter>,
  );
}

function makeFile(name = "syllabus.pdf", bytes = 2048): File {
  return new File([new Uint8Array(bytes)], name, { type: "application/octet-stream" });
}

const fileInput = (): HTMLInputElement => screen.getByLabelText(/^File/) as HTMLInputElement;
const typeSelect = (): HTMLSelectElement => screen.getByLabelText("Document type") as HTMLSelectElement;
const uploadButton = (): HTMLButtonElement => screen.getByRole("button", { name: "Upload" }) as HTMLButtonElement;
const historyRows = (): HTMLElement[] => screen.queryAllByTestId("upload-history-row");

/** Picks a file and a document type, then presses Upload. */
async function pickAndUpload(user: ReturnType<typeof userEvent.setup>, file: File, type = "syllabus") {
  await user.upload(fileInput(), file);
  await user.selectOptions(typeSelect(), type);
  await user.click(uploadButton());
}

function storedEntry(index: number): UploadEntry {
  return {
    fileName: `old-${index}.pdf`,
    documentType: "notes",
    fileSizeBytes: 1024,
    uploadedAt: new Date(Date.UTC(2023, 0, 1, 0, 0, index)).toISOString(),
    status: "processing",
  };
}

beforeEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
});

afterEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
});

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe("MaterialUploaderScreen: initial state and notice (Req 6.1, 6.6, 19.6-19.10)", () => {
  it("shows the bounded upload area, the exact document choices, processing explanation and empty history", async () => {
    const backend = new FakeBackend();
    renderScreen(await signedInManager(backend, USER_A));

    expect(screen.getByRole("heading", { name: "Upload material" })).toBeInTheDocument();
    expect(screen.getByTestId("processing-notice")).toHaveTextContent(PROCESSING_NOTICE);
    expect(fileInput().closest(".material-upload__drop-area")).not.toBeNull();
    expect(within(typeSelect()).getAllByRole("option").map((option) => option.textContent)).toEqual([
      "Choose a document type",
      "Syllabus",
      "Notes",
      "Past paper",
    ]);
    expect(screen.getByTestId("upload-history-empty")).toBeInTheDocument();
    expect(typeSelect().value).toBe("");
    expect(uploadButton()).toBeDisabled();
  });
});

describe("MaterialUploaderScreen: 202 success (Req 6.4)", () => {
  it("adds the entry as the first row, clears the picker and the type, and keeps the notice", async () => {
    const backend = new FakeBackend().on(UPLOAD_PATH, accepted());
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A));

    const file = makeFile();
    await pickAndUpload(user, file);

    expect(await screen.findByTestId("upload-success")).toHaveTextContent("syllabus.pdf");

    // The request carried the file, the document type and the access token.
    expect(backend.uploads).toHaveLength(1);
    expect(backend.uploads[0]?.method).toBe("POST");
    expect(backend.uploads[0]?.authorization).toMatch(/^Bearer /);
    expect(backend.uploads[0]?.file?.name).toBe("syllabus.pdf");
    expect(backend.uploads[0]?.documentType).toBe("syllabus");

    const rows = historyRows();
    expect(rows).toHaveLength(1);
    const cells = within(rows[0] as HTMLElement).getAllByRole("cell");
    expect(cells.map((c) => c.textContent)).toEqual([
      "syllabus.pdf",
      "Syllabus",
      formatFileSize(2048),
      formatLocalDateTime("2024-05-01T10:00:00Z"),
      "ProcessingTopics become available after processing completes.",
      "",
    ]);
    expect(cells[2]).toHaveTextContent("2.0 KB");

    expect(fileInput().files?.length ?? 0).toBe(0);
    expect(fileInput().value).toBe("");
    expect(typeSelect().value).toBe("");
    expect(uploadButton()).toBeDisabled();
    expect(screen.getByTestId("processing-notice")).toHaveTextContent(PROCESSING_NOTICE);
  });

  it("shows a megabyte size with one decimal and puts the newest upload first", async () => {
    const backend = new FakeBackend().on(
      UPLOAD_PATH,
      accepted({ file_name: "first.pdf", uploaded_at: "2024-05-01T10:00:00Z" }),
      accepted({
        file_name: "second.pdf",
        document_type: "past_paper",
        file_size: 3 * 1024 * 1024 + 512 * 1024,
        uploaded_at: "2024-05-02T10:00:00Z",
      }),
    );
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A));

    await pickAndUpload(user, makeFile("first.pdf"));
    await screen.findByTestId("upload-success");
    await pickAndUpload(user, makeFile("second.pdf"), "past_paper");
    await screen.findByText(/second\.pdf was uploaded/);

    const rows = historyRows();
    expect(rows).toHaveLength(2);
    expect(within(rows[0] as HTMLElement).getAllByRole("cell")[0]).toHaveTextContent("second.pdf");
    expect(within(rows[0] as HTMLElement).getAllByRole("cell")[1]).toHaveTextContent("Past paper");
    expect(within(rows[0] as HTMLElement).getAllByRole("cell")[2]).toHaveTextContent("3.5 MB");
    expect(within(rows[1] as HTMLElement).getAllByRole("cell")[0]).toHaveTextContent("first.pdf");
  });
});

describe("MaterialUploaderScreen: 2xx other than 202 (Req 6.5)", () => {
  it.each([
    ["200 with a JSON body", () => jsonResponse({ message: "ok" }, 200)],
    ["201 with a JSON body", () => jsonResponse({ message: "created" }, 201)],
    ["204 without a body", noContent],
  ])("%s shows an unexpected-response error and keeps history, file and type", async (_name, responder) => {
    const backend = new FakeBackend().on(UPLOAD_PATH, responder);
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A));

    const file = makeFile();
    await pickAndUpload(user, file);

    expect(await screen.findByTestId("upload-unexpected")).toHaveTextContent(UNEXPECTED_RESPONSE_MESSAGE);
    expect(historyRows()).toHaveLength(0);
    expect(screen.getByTestId("upload-history-empty")).toBeInTheDocument();
    expect(window.localStorage.getItem(uploadsKey(USER_A))).toBeNull();
    expect(fileInput().files?.[0]).toBe(file);
    expect(typeSelect().value).toBe("syllabus");
    expect(screen.queryByTestId("upload-success")).not.toBeInTheDocument();
  });
});

describe("MaterialUploaderScreen: 413 (Req 6.7)", () => {
  it("converts max_size_bytes to MB, keeps file and type, and leaves the history unchanged", async () => {
    const backend = new FakeBackend().on(
      UPLOAD_PATH,
      failWith(413, { code: "FILE_TOO_LARGE", message: "too big", max_size_bytes: 10 * 1024 * 1024 }),
    );
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A));

    const file = makeFile();
    await pickAndUpload(user, file);

    expect(await screen.findByTestId("upload-too-large")).toHaveTextContent("at most 10 MB");
    expect(historyRows()).toHaveLength(0);
    expect(fileInput().files?.[0]).toBe(file);
    expect(typeSelect().value).toBe("syllabus");
  });

  it("uses 50 MB when max_size_bytes is absent", async () => {
    const backend = new FakeBackend().on(UPLOAD_PATH, failWith(413, "Payload too large"));
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A));

    const file = makeFile("notes.txt");
    await pickAndUpload(user, file, "notes");

    expect(await screen.findByTestId("upload-too-large")).toHaveTextContent("at most 50 MB");
    expect(historyRows()).toHaveLength(0);
    expect(fileInput().files?.[0]).toBe(file);
    expect(typeSelect().value).toBe("notes");
  });
});

describe("MaterialUploaderScreen: 415 (Req 6.12)", () => {
  it("lists the formats from supported_formats, keeps the type, and leaves the history unchanged", async () => {
    const backend = new FakeBackend().on(
      UPLOAD_PATH,
      failWith(415, { code: "UNSUPPORTED_FORMAT", message: "no", supported_formats: ["PDF", "MD"] }),
    );
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A));

    await pickAndUpload(user, makeFile(), "past_paper");

    const message = await screen.findByTestId("upload-unsupported");
    expect(message).toHaveTextContent("Supported formats: PDF, MD");
    expect(message).not.toHaveTextContent("TXT");
    expect(historyRows()).toHaveLength(0);
    expect(typeSelect().value).toBe("past_paper");
  });

  it("lists PDF, TXT and DOCX when supported_formats is absent", async () => {
    const backend = new FakeBackend().on(UPLOAD_PATH, failWith(415, "Unsupported media type"));
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A));

    await pickAndUpload(user, makeFile(), "notes");

    expect(await screen.findByTestId("upload-unsupported")).toHaveTextContent("Supported formats: PDF, TXT, DOCX");
    expect(historyRows()).toHaveLength(0);
    expect(typeSelect().value).toBe("notes");
  });
});

describe("MaterialUploaderScreen: 503 PROCESSING_UNAVAILABLE (Req 6.8)", () => {
  it("says the file was saved but not queued, clears the picker, and leaves the history unchanged", async () => {
    const backend = new FakeBackend().on(
      UPLOAD_PATH,
      failWith(503, { code: "PROCESSING_UNAVAILABLE", message: "queue down" }),
    );
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A));

    await pickAndUpload(user, makeFile());

    expect(await screen.findByTestId("upload-processing-unavailable")).toHaveTextContent(
      PROCESSING_UNAVAILABLE_MESSAGE,
    );
    expect(PROCESSING_UNAVAILABLE_MESSAGE).toMatch(/saved/);
    expect(PROCESSING_UNAVAILABLE_MESSAGE).toMatch(/could not be queued/);
    expect(historyRows()).toHaveLength(0);
    expect(window.localStorage.getItem(uploadsKey(USER_A))).toBeNull();
    expect(fileInput().files?.length ?? 0).toBe(0);
    expect(fileInput().value).toBe("");
    expect(uploadButton()).toBeDisabled();
  });

  it("does not show the saved-but-not-queued message for a 503 with another code", async () => {
    const backend = new FakeBackend().on(UPLOAD_PATH, failWith(503, { code: "SOMETHING_ELSE", message: "down" }));
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A));

    await pickAndUpload(user, makeFile());

    // Wait for the request to finish: the pending indicator goes away and the control is usable again.
    await screen.findByRole("alert");
    expect(screen.queryByTestId("upload-processing-unavailable")).not.toBeInTheDocument();
    expect(screen.queryByText(PROCESSING_UNAVAILABLE_MESSAGE)).not.toBeInTheDocument();
    expect(historyRows()).toHaveLength(0);
  });
});

describe("MaterialUploaderScreen: the notice stays visible after every outcome (Req 6.6)", () => {
  it.each([
    ["413", failWith(413, "too large")],
    ["415", failWith(415, "unsupported")],
    ["503 PROCESSING_UNAVAILABLE", failWith(503, { code: "PROCESSING_UNAVAILABLE" })],
  ])("after %s", async (_name, responder) => {
    const backend = new FakeBackend().on(UPLOAD_PATH, responder);
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A));

    await pickAndUpload(user, makeFile());
    await screen.findByRole("alert");

    expect(screen.getByTestId("processing-notice")).toHaveTextContent(PROCESSING_NOTICE);
  });
});

describe("MaterialUploaderScreen: Upload_History per user (Req 6.9)", () => {
  it("stores entries under the user id and shows them after a reload", async () => {
    const backend = new FakeBackend().on(UPLOAD_PATH, accepted());
    const user = userEvent.setup();
    const first = renderScreen(await signedInManager(backend, USER_A));

    await pickAndUpload(user, makeFile());
    await screen.findByTestId("upload-success");

    const stored = JSON.parse(window.localStorage.getItem(uploadsKey(USER_A)) ?? "null") as UploadEntry[];
    expect(stored).toHaveLength(1);
    expect(stored[0]).toMatchObject({ fileName: "syllabus.pdf", documentType: "syllabus", status: "processing" });
    expect(window.localStorage.getItem(uploadsKey(USER_B))).toBeNull();

    // Page reload: a new manager and a new render of the screen, same browser storage.
    first.unmount();
    renderScreen(await signedInManager(backend, USER_A));

    const rows = historyRows();
    expect(rows).toHaveLength(1);
    expect(within(rows[0] as HTMLElement).getAllByRole("cell")[0]).toHaveTextContent("syllabus.pdf");
  });

  it("shows only the entries of the signed-in user, also after sign-out and sign-in as another user", async () => {
    const backend = new FakeBackend().on(UPLOAD_PATH, accepted({ file_name: "a-file.pdf" }));
    const user = userEvent.setup();
    const managerA = await signedInManager(backend, USER_A);
    renderScreen(managerA);

    await pickAndUpload(user, makeFile("a-file.pdf"));
    await screen.findByTestId("upload-success");
    expect(historyRows()).toHaveLength(1);

    // Same user signs out and in again: the entry is still there.
    backend.on("/api/auth/logout", noContent).on("/api/auth/login", loginAs(USER_A));
    await act(async () => {
      await managerA.logout();
      await managerA.login(`${USER_A}@example.test`, "password-1");
    });
    expect(historyRows()).toHaveLength(1);
    expect(within(historyRows()[0] as HTMLElement).getAllByRole("cell")[0]).toHaveTextContent("a-file.pdf");

    // A different user in the same browser sees none of them.
    backend.on("/api/auth/logout", noContent).on("/api/auth/login", loginAs(USER_B));
    await act(async () => {
      await managerA.logout();
      await managerA.login(`${USER_B}@example.test`, "password-2");
    });
    expect(historyRows()).toHaveLength(0);
    expect(screen.getByTestId("upload-history-empty")).toBeInTheDocument();
    expect(window.localStorage.getItem(uploadsKey(USER_A))).not.toBeNull();
    expect(window.localStorage.getItem(uploadsKey(USER_B))).toBeNull();

    // User B uploads: B's list holds only B's entry, A's list is untouched.
    backend.on(UPLOAD_PATH, accepted({ file_name: "b-file.pdf", uploaded_at: "2024-06-01T10:00:00Z" }));
    await pickAndUpload(user, makeFile("b-file.pdf"));
    await screen.findByText(/b-file\.pdf was uploaded/);
    expect(historyRows()).toHaveLength(1);
    expect(within(historyRows()[0] as HTMLElement).getAllByRole("cell")[0]).toHaveTextContent("b-file.pdf");

    const storedA = JSON.parse(window.localStorage.getItem(uploadsKey(USER_A)) ?? "[]") as UploadEntry[];
    expect(storedA.map((e) => e.fileName)).toEqual(["a-file.pdf"]);
  });

  it("keeps at most the 100 most recent entries, newest first", async () => {
    const existing = Array.from({ length: UPLOAD_HISTORY_CAP }, (_, i) => storedEntry(UPLOAD_HISTORY_CAP - i));
    window.localStorage.setItem(uploadsKey(USER_A), JSON.stringify(existing));

    const backend = new FakeBackend().on(
      UPLOAD_PATH,
      accepted({ file_name: "newest.pdf", uploaded_at: "2024-05-01T10:00:00Z" }),
    );
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A));
    expect(historyRows()).toHaveLength(UPLOAD_HISTORY_CAP);

    await pickAndUpload(user, makeFile("newest.pdf"));
    await screen.findByTestId("upload-success");

    const rows = historyRows();
    expect(rows).toHaveLength(UPLOAD_HISTORY_CAP);
    expect(within(rows[0] as HTMLElement).getAllByRole("cell")[0]).toHaveTextContent("newest.pdf");
    // The oldest stored entry (old-1.pdf, last in the list) was dropped.
    const names = rows.map((row) => within(row).getAllByRole("cell")[0]?.textContent);
    expect(names).not.toContain("old-1.pdf");
    expect(names[UPLOAD_HISTORY_CAP - 1]).toBe("old-2.pdf");

    const stored = JSON.parse(window.localStorage.getItem(uploadsKey(USER_A)) ?? "[]") as UploadEntry[];
    expect(stored).toHaveLength(UPLOAD_HISTORY_CAP);
    expect(stored[0]?.fileName).toBe("newest.pdf");
  });
});

// ---------------------------------------------------------------------------
// Processing status from the server (Req 6.13, 6.14)
// ---------------------------------------------------------------------------

function serverDocument(entry: UploadEntry, status: string, overrides: Record<string, unknown> = {}) {
  return {
    document_id: `doc-${entry.fileName}`,
    status,
    file_name: entry.fileName,
    file_size: entry.fileSizeBytes,
    mime_type: "text/plain",
    document_type: entry.documentType,
    processing_error: null,
    uploaded_at: entry.uploadedAt,
    processed_at: null,
    ...overrides,
  };
}

const listOf = (...documents: unknown[]): Responder => () => jsonResponse({ documents }, 200);
const statusTexts = (): (string | null)[] =>
  historyRows().map((row) => row.querySelector(".badge")?.textContent ?? null);

describe("MaterialUploaderScreen: processing status from the server (Req 6.13, 6.14)", () => {
  it("shows completed, failed with its reason, and processing for each stored upload", async () => {
    const entries = [storedEntry(3), storedEntry(2), storedEntry(1)];
    window.localStorage.setItem(uploadsKey(USER_A), JSON.stringify(entries));
    const backend = new FakeBackend().on(
      LIST_PATH,
      listOf(
        serverDocument(entries[0] as UploadEntry, "completed"),
        serverDocument(entries[1] as UploadEntry, "failed", {
          processing_error: "No text could be found in this document.",
        }),
        serverDocument(entries[2] as UploadEntry, "processing"),
      ),
    );
    renderScreen(await signedInManager(backend, USER_A), 60_000);

    await waitFor(() =>
      expect(statusTexts()).toEqual([
        "Completed",
        "Failed",
        "Processing",
      ]),
    );
    expect(screen.getByTestId("upload-failure-reason")).toHaveTextContent("No text could be found in this document.");
    expect(within(historyRows()[0] as HTMLElement).getByText("This material is ready to use in a quiz.")).toBeInTheDocument();
    expect(within(historyRows()[2] as HTMLElement).getByText("Topics become available after processing completes.")).toBeInTheDocument();
    expect(screen.getByRole("table")).toHaveClass("data-table--stacked");
    const buildQuiz = within(historyRows()[0] as HTMLElement).getByRole("link", { name: "Build a quiz" });
    expect(buildQuiz).toHaveAttribute("href", "/quizzes");
    expect(within(historyRows()[1] as HTMLElement).queryByRole("link", { name: "Build a quiz" })).toBeNull();
    expect(within(historyRows()[2] as HTMLElement).queryByRole("link", { name: "Build a quiz" })).toBeNull();
    expect(screen.queryByTestId("upload-status-refresh-failed")).toBeNull();
  });

  it("asks again while an upload is processing and stops once it has completed", async () => {
    const entry = storedEntry(1);
    window.localStorage.setItem(uploadsKey(USER_A), JSON.stringify([entry]));
    let calls = 0;
    const respond =
      (status: string): Responder =>
      () => {
        calls += 1;
        return jsonResponse({ documents: [serverDocument(entry, status)] }, 200);
      };
    const backend = new FakeBackend().on(LIST_PATH, respond("processing"), respond("processing"), respond("completed"));
    renderScreen(await signedInManager(backend, USER_A), 20);

    await waitFor(() => expect(statusTexts()).toEqual(["Completed"]));
    expect(calls).toBe(3);

    // No further requests once nothing is processing.
    await new Promise((resolve) => setTimeout(resolve, 150));
    expect(calls).toBe(3);
  });

  it("shows a new upload as processing, then as failed when the server reports the failure", async () => {
    const backend = new FakeBackend()
      .on(UPLOAD_PATH, accepted())
      .on(LIST_PATH, listOf())
      .on(
        LIST_PATH,
        listOf({
          document_id: "d1",
          status: "failed",
          file_name: "syllabus.pdf",
          file_size: 2048,
          mime_type: "application/pdf",
          document_type: "syllabus",
          processing_error: "Processing failed due to an internal error. Please try again later.",
          uploaded_at: "2024-05-01T10:00:00Z",
          processed_at: null,
        }),
      );
    const user = userEvent.setup();
    renderScreen(await signedInManager(backend, USER_A), 60_000);
    await waitFor(() => expect(backend.uploads).toHaveLength(0));

    await pickAndUpload(user, makeFile());

    await waitFor(() =>
      expect(statusTexts()).toEqual(["Failed"]),
    );
  });

  it("keeps the stored status and explains when the status cannot be loaded", async () => {
    window.localStorage.setItem(uploadsKey(USER_A), JSON.stringify([storedEntry(1)]));
    const backend = new FakeBackend();
    renderScreen(await signedInManager(backend, USER_A), 60_000);

    expect(await screen.findByTestId("upload-status-refresh-failed")).toHaveTextContent(STATUS_REFRESH_FAILED_MESSAGE);
    expect(statusTexts()).toEqual(["Processing"]);
  });

  it("marks an upload the server does not list as unavailable", async () => {
    window.localStorage.setItem(uploadsKey(USER_A), JSON.stringify([storedEntry(1)]));
    const backend = new FakeBackend().on(LIST_PATH, listOf());
    renderScreen(await signedInManager(backend, USER_A), 60_000);

    await waitFor(() => expect(statusTexts()).toEqual(["unavailable"]));
  });
});