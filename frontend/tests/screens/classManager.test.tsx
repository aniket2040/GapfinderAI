/**
 * Integration tests for class management (ClassListScreen and ClassDetailScreen).
 *
 * The real screens run inside the real SessionProvider, SessionManager (signed in as a teacher),
 * SDK client, request runner and a MemoryRouter. Only the network (`fetch`) is replaced by a small
 * in-memory backend.
 *
 * Validates: Requirements 15.3, 15.5, 15.8, 15.9, 15.12
 */
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ClassDetailScreen } from "../../src/screens/teacher/ClassDetailScreen";
import { CLASS_NAME_TAKEN_MESSAGE, ClassListScreen } from "../../src/screens/teacher/ClassListScreen";
import { SessionManager } from "../../src/session/SessionManager";
import { SessionProvider } from "../../src/session/SessionProvider";

const BASE = "http://api.test";
const TEACHER_ID = "99999999-9999-4999-8999-999999999999";
const CLASS_ID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc";
const STUDENT_ID = "11111111-1111-4111-8111-111111111111";
const CLASSES_PATH = "/api/teacher/classes";
const ENROLL_PATH = `${CLASSES_PATH}/${CLASS_ID}/enroll`;
const STUDENTS_PATH = `${CLASSES_PATH}/${CLASS_ID}/students`;

// ---------------------------------------------------------------------------
// In-memory backend
// ---------------------------------------------------------------------------

type JsonBody = Record<string, unknown>;

function reply(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function codedError(status: number, code: string, message: string): Response {
  return reply(status, { detail: { code, message } });
}

function base64Url(value: unknown): string {
  return btoa(JSON.stringify(value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function accessToken(): string {
  return `${base64Url({ alg: "none" })}.${base64Url({ sub: TEACHER_ID, role: "teacher" })}.sig`;
}

interface Request {
  method: string;
  url: URL;
  body: unknown;
}

type Handler = (req: Request) => Response | Promise<Response>;

/** Handlers keyed by `METHOD path`. A request without a handler answers 404. */
function makeFetch(handlers: Record<string, Handler>) {
  const requests: Request[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = new URL(String(input));
    const method = (init?.method ?? "GET").toUpperCase();
    if (url.pathname === "/api/auth/login") {
      return reply(200, { access_token: accessToken(), refresh_token: "refresh-1", token_type: "bearer", expires_in: 900 });
    }
    const raw = init?.body;
    const req: Request = { method, url, body: typeof raw === "string" ? (JSON.parse(raw) as unknown) : undefined };
    requests.push(req);
    const handler = handlers[`${method} ${url.pathname}`];
    return handler ? handler(req) : reply(404, { detail: "unexpected request" });
  });
  const calls = (method: string, path: string): Request[] =>
    requests.filter((r) => r.method === method && r.url.pathname === path);
  return { fetchMock, calls };
}

// ---------------------------------------------------------------------------
// Response builders
// ---------------------------------------------------------------------------

function classJson(id: string, name: string, extra: JsonBody = {}): JsonBody {
  return {
    id,
    teacher_id: TEACHER_ID,
    name,
    description: null,
    student_count: 0,
    created_at: "2024-05-01T10:00:00Z",
    updated_at: "2024-05-01T10:00:00Z",
    ...extra,
  };
}

function classPage(classes: JsonBody[], total = classes.length, offset = 0, limit = 50): JsonBody {
  return { classes, total, limit, offset };
}

function studentJson(id: string, fullName: string, email: string): JsonBody {
  return { student_id: id, full_name: fullName, email, enrolled_at: "2024-05-02T10:00:00Z" };
}

function studentPage(students: JsonBody[], total = students.length, offset = 0, limit = 50): JsonBody {
  return { class_id: CLASS_ID, students, total, limit, offset };
}

function pad(n: number): string {
  return String(n).padStart(3, "0");
}

function uuidFor(n: number): string {
  return `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
}

/** A backend page handler that slices `items` by the `limit` and `offset` query parameters. */
function pagedBy(items: JsonBody[], build: (slice: JsonBody[], total: number, offset: number, limit: number) => JsonBody): Handler {
  return ({ url }) => {
    const limit = Number(url.searchParams.get("limit") ?? 50);
    const offset = Number(url.searchParams.get("offset") ?? 0);
    return reply(200, build(items.slice(offset, offset + limit), items.length, offset, limit));
  };
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

async function renderAt(handlers: Record<string, Handler>, entry: string | { pathname: string; state?: unknown }) {
  const { fetchMock, calls } = makeFetch(handlers);
  const manager = new SessionManager({ baseUrl: BASE, fetch: fetchMock as unknown as typeof fetch });
  await manager.login("teacher@example.com", "Password1!");
  const user = userEvent.setup();
  render(
    <SessionProvider manager={manager}>
      <MemoryRouter initialEntries={[entry]}>
        <Routes>
          <Route path="/classes" element={<ClassListScreen />} />
          <Route path="/classes/:classId" element={<ClassDetailScreen />} />
          <Route path="/classes/:classId/analytics" element={<h1>Analytics page</h1>} />
        </Routes>
      </MemoryRouter>
    </SessionProvider>,
  );
  return { user, calls, fetchMock };
}

const renderList = (handlers: Record<string, Handler>) => renderAt(handlers, "/classes");
const renderDetail = (handlers: Record<string, Handler>, className = "Physics 101") =>
  renderAt(handlers, { pathname: `/classes/${CLASS_ID}`, state: { className } });

/** The text of the field error linked to `control` through `aria-describedby`. */
function fieldErrorFor(control: HTMLElement): string {
  expect(control).toHaveAttribute("aria-invalid", "true");
  const ids = String(control.getAttribute("aria-describedby")).split(" ");
  const element = document.getElementById(ids[ids.length - 1]);
  expect(element).not.toBeNull();
  return element?.textContent ?? "";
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
// Class list and create-class errors (Req 15.1, 15.3, 15.5, 15.9)
// ---------------------------------------------------------------------------

describe("Class_Manager: create-class form", () => {
  const emptyList: Handler = () => reply(200, classPage([]));

  it("rejects a blank name locally, sends nothing and focuses the name field (15.5)", async () => {
    const { user, calls } = await renderList({ [`GET ${CLASSES_PATH}`]: emptyList });
    await screen.findByTestId("class-list-empty");

    await user.type(screen.getByLabelText("Class name"), "   ");
    await user.click(screen.getByRole("button", { name: "Create class" }));

    const nameInput = screen.getByLabelText("Class name");
    expect(fieldErrorFor(nameInput)).toBe("Class name must be 1 to 200 characters");
    expect(nameInput).toHaveFocus();
    expect(calls("POST", CLASSES_PATH)).toHaveLength(0);
  });

  it("rejects a name longer than 200 characters and a description longer than 2000 characters (15.5)", async () => {
    const { user, calls } = await renderList({ [`GET ${CLASSES_PATH}`]: emptyList });
    await screen.findByTestId("class-list-empty");

    fireEvent.change(screen.getByLabelText("Class name"), { target: { value: "n".repeat(201) } });
    fireEvent.change(screen.getByLabelText("Description (optional)"), { target: { value: "d".repeat(2001) } });
    await user.click(screen.getByRole("button", { name: "Create class" }));

    expect(fieldErrorFor(screen.getByLabelText("Class name"))).toBe("Class name must be 1 to 200 characters");
    expect(fieldErrorFor(screen.getByLabelText("Description (optional)"))).toBe(
      "Description can be at most 2000 characters",
    );
    expect(screen.getByText("2001 of 2000 characters")).toBeInTheDocument();
    expect(calls("POST", CLASSES_PATH)).toHaveLength(0);
  });

  it("shows CLASS_NAME_TAKEN next to the name field and keeps the entered values (15.3)", async () => {
    const { user, calls } = await renderList({
      [`GET ${CLASSES_PATH}`]: emptyList,
      [`POST ${CLASSES_PATH}`]: () => codedError(409, "CLASS_NAME_TAKEN", "Class name already used"),
    });
    await screen.findByTestId("class-list-empty");

    await user.type(screen.getByLabelText("Class name"), "Physics 101");
    await user.type(screen.getByLabelText("Description (optional)"), "Morning group");
    await user.click(screen.getByRole("button", { name: "Create class" }));

    const nameInput = screen.getByLabelText("Class name");
    await waitFor(() => expect(fieldErrorFor(nameInput)).toBe(CLASS_NAME_TAKEN_MESSAGE));
    expect(CLASS_NAME_TAKEN_MESSAGE).toBe("You already have a class with this name");
    expect(nameInput).toHaveValue("Physics 101");
    expect(screen.getByLabelText("Description (optional)")).toHaveValue("Morning group");
    expect(nameInput).toHaveFocus();
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.queryByTestId("class-created")).not.toBeInTheDocument();
    expect(calls("POST", CLASSES_PATH)).toHaveLength(1);
    // The list is not reloaded after a rejected create.
    expect(calls("GET", CLASSES_PATH)).toHaveLength(1);
  });

  it("places a 422 name message next to the name field and keeps the values (15.5)", async () => {
    const { user } = await renderList({
      [`GET ${CLASSES_PATH}`]: emptyList,
      [`POST ${CLASSES_PATH}`]: () =>
        reply(422, { detail: [{ loc: ["body", "name"], msg: "name contains invalid characters", type: "value_error" }] }),
    });
    await screen.findByTestId("class-list-empty");

    await user.type(screen.getByLabelText("Class name"), "Bad name");
    await user.click(screen.getByRole("button", { name: "Create class" }));

    const nameInput = screen.getByLabelText("Class name");
    await waitFor(() => expect(fieldErrorFor(nameInput)).toContain("name contains invalid characters"));
    expect(nameInput).toHaveValue("Bad name");
  });

  it("shows a retry control for a 503 and resends the same body (15.3)", async () => {
    let attempt = 0;
    const { user, calls } = await renderList({
      [`GET ${CLASSES_PATH}`]: emptyList,
      [`POST ${CLASSES_PATH}`]: () => {
        attempt += 1;
        return attempt === 1 ? reply(503, { detail: "down" }) : reply(201, classJson("c-1", "Physics 101"));
      },
    });
    await screen.findByTestId("class-list-empty");

    await user.type(screen.getByLabelText("Class name"), "Physics 101");
    await user.click(screen.getByRole("button", { name: "Create class" }));

    expect(await screen.findByTestId("error-banner")).toHaveAttribute("data-kind", "serviceUnavailable");
    expect(screen.getByLabelText("Class name")).toHaveValue("Physics 101");

    await user.click(screen.getByRole("button", { name: /^Retry/ }));
    await screen.findByTestId("class-created");
    const posts = calls("POST", CLASSES_PATH);
    expect(posts).toHaveLength(2);
    expect(posts[1].body).toEqual(posts[0].body);
  });

  it("sends the trimmed name, clears the form and reloads the list after success (15.3)", async () => {
    const created: JsonBody[] = [];
    const { user, calls } = await renderList({
      [`GET ${CLASSES_PATH}`]: () => reply(200, classPage([...created])),
      [`POST ${CLASSES_PATH}`]: ({ body }) => {
        const info = classJson("c-1", (body as { name: string }).name);
        created.push(info);
        return reply(201, info);
      },
    });
    await screen.findByTestId("class-list-empty");

    await user.type(screen.getByLabelText("Class name"), "  Physics 101  ");
    await user.click(screen.getByRole("button", { name: "Create class" }));

    expect(await screen.findByTestId("class-created")).toHaveTextContent('Class "Physics 101" was created.');
    expect(calls("POST", CLASSES_PATH)[0].body).toEqual({ name: "Physics 101" });
    expect(screen.getByLabelText("Class name")).toHaveValue("");
    expect(screen.getByLabelText("Description (optional)")).toHaveValue("");
    await waitFor(() => expect(screen.getAllByTestId("class-row")).toHaveLength(1));
    expect(calls("GET", CLASSES_PATH)).toHaveLength(2);
  });
});

// ---------------------------------------------------------------------------
// Class list ordering and pagination controls (Req 15.1, 15.9)
// ---------------------------------------------------------------------------

describe("Class_Manager: class list", () => {
  it("lists classes ordered by name, case-insensitive, with the total count", async () => {
    const items = [classJson("c-3", "charlie"), classJson("c-1", "Alpha", { student_count: 4 }), classJson("c-2", "beta")];
    await renderList({ [`GET ${CLASSES_PATH}`]: () => reply(200, classPage(items)) });

    const rows = await screen.findAllByTestId("class-row");
    expect(rows.map((row) => within(row).getByRole("link", { name: /^(Alpha|beta|charlie)$/ }).textContent)).toEqual([
      "Alpha",
      "beta",
      "charlie",
    ]);
    expect(within(rows[0]).getByText("4")).toBeInTheDocument();
    expect(screen.getByTestId("classes-total")).toHaveTextContent("Total classes: 3");
  });

  it("disables both page controls when everything fits on one page", async () => {
    await renderList({ [`GET ${CLASSES_PATH}`]: () => reply(200, classPage([classJson("c-1", "Alpha")])) });

    await screen.findByTestId("classes-pager");
    expect(screen.getByTestId("classes-previous")).toBeDisabled();
    expect(screen.getByTestId("classes-next")).toBeDisabled();
    expect(screen.getByTestId("classes-pager")).toHaveTextContent("Showing 1 to 1");
  });

  it("enables next only on the first page, both in the middle, previous only on the last page", async () => {
    const items = Array.from({ length: 120 }, (_, i) => classJson(`c-${i}`, `Class ${pad(i)}`));
    const { user, calls } = await renderList({
      [`GET ${CLASSES_PATH}`]: pagedBy(items, (slice, total, offset, limit) => classPage(slice, total, offset, limit)),
    });

    // First page: offset 0.
    await screen.findByText("Showing 1 to 50");
    expect(screen.getByTestId("classes-total")).toHaveTextContent("Total classes: 120");
    expect(screen.getAllByTestId("class-row")).toHaveLength(50);
    expect(screen.getByTestId("classes-previous")).toBeDisabled();
    expect(screen.getByTestId("classes-next")).toBeEnabled();
    expect(calls("GET", CLASSES_PATH)[0].url.searchParams.get("limit")).toBe("50");
    expect(calls("GET", CLASSES_PATH)[0].url.searchParams.get("offset")).toBe("0");

    // Middle page: offset 50.
    await user.click(screen.getByTestId("classes-next"));
    await screen.findByText("Showing 51 to 100");
    expect(screen.getByTestId("classes-previous")).toBeEnabled();
    expect(screen.getByTestId("classes-next")).toBeEnabled();
    expect(screen.getByText("Class 050")).toBeInTheDocument();
    expect(calls("GET", CLASSES_PATH).at(-1)?.url.searchParams.get("offset")).toBe("50");

    // Last page: offset 100 with 20 classes.
    await user.click(screen.getByTestId("classes-next"));
    await screen.findByText("Showing 101 to 120");
    expect(screen.getAllByTestId("class-row")).toHaveLength(20);
    expect(screen.getByTestId("classes-previous")).toBeEnabled();
    expect(screen.getByTestId("classes-next")).toBeDisabled();

    // Back to the middle page.
    await user.click(screen.getByTestId("classes-previous"));
    await screen.findByText("Showing 51 to 100");
    expect(calls("GET", CLASSES_PATH).at(-1)?.url.searchParams.get("offset")).toBe("50");
  });

  it("disables next when the total equals the page size exactly", async () => {
    const items = Array.from({ length: 50 }, (_, i) => classJson(`c-${i}`, `Class ${pad(i)}`));
    await renderList({
      [`GET ${CLASSES_PATH}`]: pagedBy(items, (slice, total, offset, limit) => classPage(slice, total, offset, limit)),
    });

    await screen.findByText("Showing 1 to 50");
    expect(screen.getByTestId("classes-previous")).toBeDisabled();
    expect(screen.getByTestId("classes-next")).toBeDisabled();
  });
});

// ---------------------------------------------------------------------------
// Enrollment form validation (Req 15.5, 15.12)
// ---------------------------------------------------------------------------

const noStudents: Handler = () => reply(200, studentPage([]));

describe("Class_Manager: enrollment input validation", () => {
  it("shows the live reference count with duplicates removed (15.5)", async () => {
    const { user } = await renderDetail({ [`GET ${STUDENTS_PATH}`]: noStudents });
    await screen.findByTestId("student-list-empty");

    expect(screen.getByTestId("reference-count")).toHaveTextContent("0 of 100 references");
    await user.type(screen.getByLabelText(/Student emails or ids/), "a@x.com, B@x.com\n A@X.com");
    expect(screen.getByTestId("reference-count")).toHaveTextContent("2 of 100 references");
  });

  it("keeps the form unsent with a message next to the input for an empty input (15.5)", async () => {
    const { user, calls } = await renderDetail({ [`GET ${STUDENTS_PATH}`]: noStudents });
    await screen.findByTestId("student-list-empty");

    await user.click(screen.getByRole("button", { name: "Enroll students" }));

    const input = screen.getByLabelText(/Student emails or ids/);
    expect(fieldErrorFor(input)).toBe("Enter 1 to 100 different student emails or ids. Current count: 0");
    expect(input).toHaveFocus();
    expect(calls("POST", ENROLL_PATH)).toHaveLength(0);
    expect(screen.queryByTestId("enroll-results")).not.toBeInTheDocument();
  });

  it("rejects more than 100 different references and leaves the input unchanged (15.5)", async () => {
    const { user, calls } = await renderDetail({ [`GET ${STUDENTS_PATH}`]: noStudents });
    await screen.findByTestId("student-list-empty");

    const value = Array.from({ length: 101 }, (_, i) => `s${i}@example.com`).join(", ");
    fireEvent.change(screen.getByLabelText(/Student emails or ids/), { target: { value } });
    expect(screen.getByTestId("reference-count")).toHaveTextContent("101 of 100 references");
    await user.click(screen.getByRole("button", { name: "Enroll students" }));

    const input = screen.getByLabelText(/Student emails or ids/);
    expect(fieldErrorFor(input)).toBe("Enter 1 to 100 different student emails or ids. Current count: 101");
    expect(input).toHaveValue(value);
    expect(calls("POST", ENROLL_PATH)).toHaveLength(0);
  });

  it("accepts exactly 100 different references (15.5)", async () => {
    const { user, calls } = await renderDetail({
      [`GET ${STUDENTS_PATH}`]: noStudents,
      [`POST ${ENROLL_PATH}`]: () =>
        reply(200, { class_id: CLASS_ID, outcomes: [], enrolled: 100, already_enrolled: 0, not_found: 0, not_a_student: 0 }),
    });
    await screen.findByTestId("student-list-empty");

    const value = Array.from({ length: 100 }, (_, i) => `s${i}@example.com`).join(" ");
    fireEvent.change(screen.getByLabelText(/Student emails or ids/), { target: { value } });
    await user.click(screen.getByRole("button", { name: "Enroll students" }));

    await screen.findByTestId("enroll-results");
    expect((calls("POST", ENROLL_PATH)[0].body as { emails: string[] }).emails).toHaveLength(100);
  });

  it("names the malformed student ids, keeps the input and sends nothing (15.12)", async () => {
    const { user, calls } = await renderDetail({ [`GET ${STUDENTS_PATH}`]: noStudents });
    await screen.findByTestId("student-list-empty");

    const value = `ok@example.com, not-a-uuid, ${STUDENT_ID}, 1234`;
    await user.type(screen.getByLabelText(/Student emails or ids/), value);
    await user.click(screen.getByRole("button", { name: "Enroll students" }));

    const input = screen.getByLabelText(/Student emails or ids/);
    expect(fieldErrorFor(input)).toBe("These student ids are not valid UUIDs: not-a-uuid, 1234");
    expect(input).toHaveValue(value);
    expect(input).toHaveFocus();
    expect(calls("POST", ENROLL_PATH)).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// Enrollment outcomes display (Req 15.8)
// ---------------------------------------------------------------------------

describe("Class_Manager: enrollment outcomes", () => {
  const enrollResponse = {
    class_id: CLASS_ID,
    outcomes: [
      { reference: "new@example.com", status: "enrolled", student_id: uuidFor(1) },
      { reference: STUDENT_ID, status: "already_enrolled", student_id: STUDENT_ID },
      { reference: "ghost@example.com", status: "not_found", student_id: null },
      { reference: "teacher@example.com", status: "not_a_student", student_id: uuidFor(4) },
    ],
    enrolled: 1,
    already_enrolled: 1,
    not_found: 1,
    not_a_student: 1,
  };

  it("sends emails and student ids separately without duplicates (15.4, 15.6)", async () => {
    const { user, calls } = await renderDetail({
      [`GET ${STUDENTS_PATH}`]: noStudents,
      [`POST ${ENROLL_PATH}`]: () => reply(200, enrollResponse),
    });
    await screen.findByTestId("student-list-empty");

    await user.type(
      screen.getByLabelText(/Student emails or ids/),
      `new@example.com,\n${STUDENT_ID} NEW@example.com ghost@example.com\tteacher@example.com`,
    );
    await user.click(screen.getByRole("button", { name: "Enroll students" }));
    await screen.findByTestId("enroll-results");

    expect(calls("POST", ENROLL_PATH)[0].body).toEqual({
      emails: ["new@example.com", "ghost@example.com", "teacher@example.com"],
      student_ids: [STUDENT_ID],
    });
  });

  it("shows one outcome per reference, in order, with the four totals (15.8)", async () => {
    const { user } = await renderDetail({
      [`GET ${STUDENTS_PATH}`]: noStudents,
      [`POST ${ENROLL_PATH}`]: () => reply(200, enrollResponse),
    });
    await screen.findByTestId("student-list-empty");

    await user.type(screen.getByLabelText(/Student emails or ids/), "new@example.com");
    await user.click(screen.getByRole("button", { name: "Enroll students" }));

    const results = within(await screen.findByTestId("enroll-results"));
    const outcomes = results.getAllByTestId("enroll-outcome");
    expect(outcomes.map((o) => o.textContent)).toEqual([
      "new@example.com: Enrolled",
      `${STUDENT_ID}: Already enrolled`,
      "ghost@example.com: Not found",
      "teacher@example.com: Not a student",
    ]);
    expect(outcomes.map((o) => o.getAttribute("data-status"))).toEqual([
      "enrolled",
      "already_enrolled",
      "not_found",
      "not_a_student",
    ]);
    const totals = within(results.getByTestId("enroll-totals"))
      .getAllByRole("listitem")
      .map((li) => li.textContent);
    expect(totals).toEqual(["Enrolled: 1", "Already enrolled: 1", "Not found: 1", "Not a student: 1"]);
  });

  it("falls back to the raw status text for an unknown outcome status (15.8)", async () => {
    const { user } = await renderDetail({
      [`GET ${STUDENTS_PATH}`]: noStudents,
      [`POST ${ENROLL_PATH}`]: () =>
        reply(200, {
          class_id: CLASS_ID,
          outcomes: [{ reference: "x@example.com", status: "pending_review" }],
          enrolled: 0,
          already_enrolled: 0,
          not_found: 0,
          not_a_student: 0,
        }),
    });
    await screen.findByTestId("student-list-empty");

    await user.type(screen.getByLabelText(/Student emails or ids/), "x@example.com");
    await user.click(screen.getByRole("button", { name: "Enroll students" }));

    expect(await screen.findByTestId("enroll-outcome")).toHaveTextContent("x@example.com: pending_review");
  });

  it("reloads the enrolled-student list and count after the request returns (15.8)", async () => {
    const enrolled: JsonBody[] = [];
    const { user, calls } = await renderDetail({
      [`GET ${STUDENTS_PATH}`]: () => reply(200, studentPage([...enrolled])),
      [`POST ${ENROLL_PATH}`]: () => {
        enrolled.push(studentJson(uuidFor(1), "Nia New", "new@example.com"));
        return reply(200, enrollResponse);
      },
    });
    await screen.findByTestId("student-list-empty");
    expect(screen.getByTestId("students-total")).toHaveTextContent("Total students: 0");

    await user.type(screen.getByLabelText(/Student emails or ids/), "new@example.com");
    await user.click(screen.getByRole("button", { name: "Enroll students" }));

    expect(await screen.findByText("Nia New")).toBeInTheDocument();
    expect(screen.getByTestId("students-total")).toHaveTextContent("Total students: 1");
    expect(calls("GET", STUDENTS_PATH)).toHaveLength(2);
  });

  it("places a 422 emails message next to the input and keeps the text (15.5)", async () => {
    const { user } = await renderDetail({
      [`GET ${STUDENTS_PATH}`]: noStudents,
      [`POST ${ENROLL_PATH}`]: () =>
        reply(422, { detail: [{ loc: ["body", "emails"], msg: "not a valid email address", type: "value_error" }] }),
    });
    await screen.findByTestId("student-list-empty");

    await user.type(screen.getByLabelText(/Student emails or ids/), "bad@@example.com");
    await user.click(screen.getByRole("button", { name: "Enroll students" }));

    const input = screen.getByLabelText(/Student emails or ids/);
    await waitFor(() => expect(fieldErrorFor(input)).toContain("not a valid email address"));
    expect(input).toHaveValue("bad@@example.com");
    expect(screen.queryByTestId("enroll-results")).not.toBeInTheDocument();
  });

  it("shows the not found screen when the class does not exist (15.8)", async () => {
    const { user } = await renderDetail({
      [`GET ${STUDENTS_PATH}`]: noStudents,
      [`POST ${ENROLL_PATH}`]: () => codedError(404, "CLASS_NOT_FOUND", "Class not found"),
    });
    await screen.findByTestId("student-list-empty");

    await user.type(screen.getByLabelText(/Student emails or ids/), "a@example.com");
    await user.click(screen.getByRole("button", { name: "Enroll students" }));

    expect(await screen.findByTestId("not-found-screen")).toHaveAttribute("data-resource-type", "class");
  });
});

// ---------------------------------------------------------------------------
// Enrolled-student list and pagination control states (Req 15.9)
// ---------------------------------------------------------------------------

describe("Class_Manager: enrolled-student list", () => {
  it("shows the class name from the link state and orders students by full name, case-insensitive", async () => {
    await renderDetail(
      {
        [`GET ${STUDENTS_PATH}`]: () =>
          reply(
            200,
            studentPage([
              studentJson(uuidFor(1), "zed Zebra", "zed@example.com"),
              studentJson(uuidFor(2), "Amy Adams", "amy@example.com"),
              studentJson(uuidFor(3), "bob Brown", "bob@example.com"),
            ]),
          ),
      },
      "Physics 101",
    );

    const rows = await screen.findAllByTestId("student-row");
    expect(rows.map((row) => within(row).getByRole("rowheader").textContent)).toEqual([
      "Amy Adams",
      "bob Brown",
      "zed Zebra",
    ]);
    expect(within(rows[0]).getByText("amy@example.com")).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Class: Physics 101");
    expect(screen.getByTestId("students-total")).toHaveTextContent("Total students: 3");
  });

  it("disables both page controls on a single page", async () => {
    await renderDetail({
      [`GET ${STUDENTS_PATH}`]: () => reply(200, studentPage([studentJson(uuidFor(1), "Amy Adams", "amy@example.com")])),
    });

    await screen.findByTestId("students-pager");
    expect(screen.getByTestId("students-previous")).toBeDisabled();
    expect(screen.getByTestId("students-next")).toBeDisabled();
  });

  it("requests pages of 50 and updates the control states on the first, middle and last page", async () => {
    const items = Array.from({ length: 120 }, (_, i) =>
      studentJson(uuidFor(i + 1), `Student ${pad(i)}`, `s${i}@example.com`),
    );
    const { user, calls } = await renderDetail({
      [`GET ${STUDENTS_PATH}`]: pagedBy(items, (slice, total, offset, limit) => studentPage(slice, total, offset, limit)),
    });

    await screen.findByText("Showing 1 to 50");
    expect(screen.getByTestId("students-total")).toHaveTextContent("Total students: 120");
    expect(screen.getByTestId("students-previous")).toBeDisabled();
    expect(screen.getByTestId("students-next")).toBeEnabled();
    expect(calls("GET", STUDENTS_PATH)[0].url.searchParams.get("limit")).toBe("50");
    expect(calls("GET", STUDENTS_PATH)[0].url.searchParams.get("offset")).toBe("0");

    await user.click(screen.getByTestId("students-next"));
    await screen.findByText("Showing 51 to 100");
    expect(screen.getByText("Student 050")).toBeInTheDocument();
    expect(screen.getByTestId("students-previous")).toBeEnabled();
    expect(screen.getByTestId("students-next")).toBeEnabled();
    expect(calls("GET", STUDENTS_PATH).at(-1)?.url.searchParams.get("offset")).toBe("50");

    await user.click(screen.getByTestId("students-next"));
    await screen.findByText("Showing 101 to 120");
    expect(screen.getAllByTestId("student-row")).toHaveLength(20);
    expect(screen.getByTestId("students-previous")).toBeEnabled();
    expect(screen.getByTestId("students-next")).toBeDisabled();

    await user.click(screen.getByTestId("students-previous"));
    await screen.findByText("Showing 51 to 100");
    expect(calls("GET", STUDENTS_PATH).at(-1)?.url.searchParams.get("offset")).toBe("50");
  });

  it("shows the not found screen when the student list answers 404", async () => {
    await renderDetail({ [`GET ${STUDENTS_PATH}`]: () => codedError(404, "CLASS_NOT_FOUND", "Class not found") });

    expect(await screen.findByTestId("not-found-screen")).toHaveAttribute("data-resource-type", "class");
  });
});
