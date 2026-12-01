/**
 * Integration tests for the authentication screens: the real RegisterScreen and SignInScreen
 * inside the real router (`createAppMemoryRouter`), layout, route guard and session provider,
 * with a fake backend behind `fetch`.
 *
 * Covers registration validation and server errors (409, 422, sign-in failure after 201),
 * sign-in success and 401, the post-sign-in redirect and an axe scan of both screens.
 *
 * Requirements: 1.2, 1.6, 1.7, 1.8, 2.2, 2.3
 */
import { configure, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { RouterProvider } from "react-router-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { createAppMemoryRouter } from "../../src/routing/routes";
import { RegisterScreen } from "../../src/screens/auth/RegisterScreen";
import { SignInScreen } from "../../src/screens/auth/SignInScreen";
import { SessionManager, ACCOUNT_CREATED_MESSAGE } from "../../src/session/SessionManager";
import { SessionProvider } from "../../src/session/SessionProvider";
import { EMAIL_ERROR_MESSAGE } from "../../src/logic/validators/email";
import { FULL_NAME_ERROR_MESSAGE } from "../../src/logic/validators/fullName";
import { PASSWORD_ERROR_MESSAGE } from "../../src/logic/validators/password";
import { REFRESH_TOKEN_KEY } from "../../src/stores/storage";

const BASE = "http://api.test";
const USER_ID = "11111111-1111-4111-8111-111111111111";
const GOOD_EMAIL = "ada@example.com";
const GOOD_PASSWORD = "correct horse";
const GOOD_NAME = "Ada Lovelace";

// ---------------------------------------------------------------------------
// Fake backend
// ---------------------------------------------------------------------------

function b64url(value: unknown): string {
  return btoa(JSON.stringify(value)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function tokenBody(role: string): Record<string, unknown> {
  const access = `${b64url({ alg: "none", typ: "JWT" })}.${b64url({ sub: USER_ID, role })}.sig`;
  return { access_token: access, refresh_token: "refresh-token-1", token_type: "bearer" };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

type Responder = () => Response;

interface RecordedCall {
  path: string;
  body: unknown;
}

/** One queued responder list per path. An unqueued path answers 500. */
class FakeBackend {
  readonly calls: RecordedCall[] = [];
  private readonly queues = new Map<string, Responder[]>();

  on(path: string, ...responders: Responder[]): this {
    this.queues.set(path, [...(this.queues.get(path) ?? []), ...responders]);
    return this;
  }

  callsTo(path: string): RecordedCall[] {
    return this.calls.filter((call) => call.path === path);
  }

  readonly fetch: typeof fetch = async (input, init) => {
    const url = new URL(String(input));
    const raw = init?.body;
    this.calls.push({ path: url.pathname, body: typeof raw === "string" ? (JSON.parse(raw) as unknown) : undefined });
    const next = this.queues.get(url.pathname)?.shift();
    return next === undefined ? jsonResponse({ detail: "unexpected call" }, 500) : next();
  };
}

const ok = (body: unknown, status = 200): Responder => () => jsonResponse(body, status);
const fail = (status: number, detail: unknown = "error"): Responder => () => jsonResponse({ detail }, status);
const createdUser = (role: string): Responder =>
  ok({ id: USER_ID, email: GOOD_EMAIL, full_name: GOOD_NAME, role, created_at: "2024-01-01T00:00:00Z" }, 201);

const REGISTER = "/api/auth/register";
const LOGIN = "/api/auth/login";

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function renderApp(backend: FakeBackend, initialEntry: string) {
  const manager = new SessionManager({ baseUrl: BASE, fetch: backend.fetch });
  const router = createAppMemoryRouter([initialEntry], {
    signIn: <SignInScreen />,
    register: <RegisterScreen />,
  });
  const view = render(
    <SessionProvider manager={manager}>
      <RouterProvider router={router} />
    </SessionProvider>,
  );
  return { ...view, manager, router };
}

function currentAddress(router: ReturnType<typeof createAppMemoryRouter>): string {
  return `${router.state.location.pathname}${router.state.location.search}`;
}

async function fillRegistration(
  user: ReturnType<typeof userEvent.setup>,
  values: { email?: string; password?: string; fullName?: string; role?: "Student" | "Teacher" } = {},
) {
  const { email = GOOD_EMAIL, password = GOOD_PASSWORD, fullName = GOOD_NAME, role } = values;
  if (email !== "") await user.type(screen.getByLabelText("Email"), email);
  if (password !== "") await user.type(screen.getByLabelText("Password"), password);
  if (fullName !== "") await user.type(screen.getByLabelText("Full name"), fullName);
  if (role !== undefined) await user.click(screen.getByRole("radio", { name: role }));
}

function fieldErrorFor(control: HTMLElement): HTMLElement {
  const describedBy = control.getAttribute("aria-describedby");
  expect(describedBy).toBeTruthy();
  const element = document.getElementById(String(describedBy).split(" ").pop() as string);
  expect(element).not.toBeNull();
  return element as HTMLElement;
}

// Full router, layout and session render on a loaded machine: allow slow async queries.
configure({ asyncUtilTimeout: 5000 });

// Under jsdom, React Router builds a native `Request` with jsdom's `AbortSignal`, which Node's
// `Request` rejects. Drop the signal in this file so that redirects and navigation work.
const NativeRequest = globalThis.Request;
class SignalFreeRequest extends NativeRequest {
  constructor(input: RequestInfo | URL, init?: RequestInit) {
    if (init?.signal) {
      const { signal: _signal, ...rest } = init;
      void _signal;
      super(input, rest);
    } else {
      super(input, init);
    }
  }
}

beforeAll(() => {
  globalThis.Request = SignalFreeRequest as typeof Request;
});

afterAll(() => {
  globalThis.Request = NativeRequest;
});

beforeEach(() => {
  window.sessionStorage.clear();
  window.localStorage.clear();
});

afterEach(() => {
  window.sessionStorage.clear();
  window.localStorage.clear();
});

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

describe("RegisterScreen", () => {
  it("offers exactly student and teacher with student preselected and a masked password", async () => {
    renderApp(new FakeBackend(), "/register");

    expect(await screen.findByRole("heading", { name: "Create an account" })).toBeInTheDocument();
    const radios = screen.getAllByRole("radio");
    expect(radios.map((radio) => (radio as HTMLInputElement).value)).toEqual(["student", "teacher"]);
    expect(screen.getByRole("radio", { name: "Student" })).toBeChecked();
    expect(screen.getByLabelText("Password")).toHaveAttribute("type", "password");
  });

  it("shows an email field error, keeps all values and sends nothing (1.2)", async () => {
    const backend = new FakeBackend();
    const user = userEvent.setup();
    renderApp(backend, "/register");
    await screen.findByRole("heading", { name: "Create an account" });

    await fillRegistration(user, { email: "not-an-email", role: "Teacher" });
    await user.click(screen.getByRole("button", { name: "Create account" }));

    const emailInput = screen.getByLabelText("Email");
    expect(fieldErrorFor(emailInput)).toHaveTextContent(EMAIL_ERROR_MESSAGE);
    expect(emailInput).toHaveAttribute("aria-invalid", "true");
    expect(emailInput).toHaveFocus();
    expect(emailInput).toHaveValue("not-an-email");
    expect(screen.getByLabelText("Password")).toHaveValue(GOOD_PASSWORD);
    expect(screen.getByLabelText("Full name")).toHaveValue(GOOD_NAME);
    expect(screen.getByRole("radio", { name: "Teacher" })).toBeChecked();
    expect(backend.calls).toHaveLength(0);
  });

  it("shows password and full name field errors together and sends nothing", async () => {
    const backend = new FakeBackend();
    const user = userEvent.setup();
    renderApp(backend, "/register");
    await screen.findByRole("heading", { name: "Create an account" });

    await fillRegistration(user, { password: "short", fullName: "" });
    await user.type(screen.getByLabelText("Full name"), "   ");
    await user.click(screen.getByRole("button", { name: "Create account" }));

    expect(fieldErrorFor(screen.getByLabelText("Password"))).toHaveTextContent(PASSWORD_ERROR_MESSAGE);
    expect(fieldErrorFor(screen.getByLabelText("Full name"))).toHaveTextContent(FULL_NAME_ERROR_MESSAGE);
    expect(screen.getByLabelText("Email")).not.toHaveAttribute("aria-invalid");
    expect(screen.getByLabelText("Password")).toHaveFocus();
    expect(screen.getByLabelText("Email")).toHaveValue(GOOD_EMAIL);
    expect(backend.calls).toHaveLength(0);
  });

  it("registers, signs in with the same credentials and opens the student home (1.5, 2.2)", async () => {
    const backend = new FakeBackend().on(REGISTER, createdUser("student")).on(LOGIN, ok(tokenBody("student")));
    const user = userEvent.setup();
    const { router, manager } = renderApp(backend, "/register");
    await screen.findByRole("heading", { name: "Create an account" });

    await fillRegistration(user);
    await user.click(screen.getByRole("button", { name: "Create account" }));

    await waitFor(() => expect(currentAddress(router)).toBe("/dashboard"));
    expect(backend.callsTo(REGISTER)[0]?.body).toEqual({
      email: GOOD_EMAIL,
      password: GOOD_PASSWORD,
      full_name: GOOD_NAME,
      role: "student",
    });
    expect(backend.callsTo(LOGIN)[0]?.body).toEqual({ email: GOOD_EMAIL, password: GOOD_PASSWORD });
    expect(manager.getState().status).toBe("signedIn");
  });

  it("opens the teacher home after a teacher registration", async () => {
    const backend = new FakeBackend().on(REGISTER, createdUser("teacher")).on(LOGIN, ok(tokenBody("teacher")));
    const user = userEvent.setup();
    const { router } = renderApp(backend, "/register");
    await screen.findByRole("heading", { name: "Create an account" });

    await fillRegistration(user, { role: "Teacher" });
    await user.click(screen.getByRole("button", { name: "Create account" }));

    await waitFor(() => expect(currentAddress(router)).toBe("/classes"));
    expect(backend.callsTo(REGISTER)[0]?.body).toMatchObject({ role: "teacher" });
  });

  it("answers 409 with 'Email already registered' next to the email and keeps the values (1.6)", async () => {
    const backend = new FakeBackend().on(REGISTER, fail(409, "Email already registered"));
    const user = userEvent.setup();
    const { router } = renderApp(backend, "/register");
    await screen.findByRole("heading", { name: "Create an account" });

    await fillRegistration(user, { role: "Teacher" });
    await user.click(screen.getByRole("button", { name: "Create account" }));

    const emailInput = screen.getByLabelText("Email");
    await waitFor(() => expect(fieldErrorFor(emailInput)).toHaveTextContent("Email already registered"));
    expect(emailInput).toHaveValue(GOOD_EMAIL);
    expect(screen.getByLabelText("Full name")).toHaveValue(GOOD_NAME);
    expect(screen.getByRole("radio", { name: "Teacher" })).toBeChecked();
    expect(currentAddress(router)).toBe("/register");
    expect(screen.getByRole("heading", { name: "Create an account" })).toBeInTheDocument();
    expect(backend.callsTo(LOGIN)).toHaveLength(0);
  });

  it("places 422 messages next to their fields and lists the others above the form (1.7)", async () => {
    const backend = new FakeBackend().on(
      REGISTER,
      fail(422, [
        { loc: ["body", "email"], msg: "value is not a valid email address", type: "value_error" },
        { loc: ["body", "password"], msg: "password too weak", type: "value_error" },
        { loc: ["body", "full_name"], msg: "name rejected", type: "value_error" },
        { loc: ["body", "referral"], msg: "unknown referral code", type: "value_error" },
        { loc: ["body"], msg: "request body is inconsistent", type: "value_error" },
      ]),
    );
    const user = userEvent.setup();
    const { router } = renderApp(backend, "/register");
    await screen.findByRole("heading", { name: "Create an account" });

    await fillRegistration(user);
    await user.click(screen.getByRole("button", { name: "Create account" }));

    await waitFor(() =>
      expect(fieldErrorFor(screen.getByLabelText("Email"))).toHaveTextContent("value is not a valid email address"),
    );
    expect(fieldErrorFor(screen.getByLabelText("Password"))).toHaveTextContent("password too weak");
    expect(fieldErrorFor(screen.getByLabelText("Full name"))).toHaveTextContent("name rejected");

    const listed = within(screen.getByTestId("error-banner-messages"));
    expect(listed.getByText("unknown referral code")).toBeInTheDocument();
    expect(listed.getByText("request body is inconsistent")).toBeInTheDocument();
    expect(listed.queryByText("password too weak")).not.toBeInTheDocument();

    expect(screen.getByLabelText("Email")).toHaveValue(GOOD_EMAIL);
    expect(screen.getByLabelText("Password")).toHaveValue(GOOD_PASSWORD);
    expect(screen.getByLabelText("Full name")).toHaveValue(GOOD_NAME);
    expect(currentAddress(router)).toBe("/register");
  });

  it("opens the sign-in screen with the email prefilled when the automatic sign-in fails (1.8)", async () => {
    const backend = new FakeBackend().on(REGISTER, createdUser("student")).on(LOGIN, fail(500, "boom"));
    const user = userEvent.setup();
    const { router, manager } = renderApp(backend, "/register");
    await screen.findByRole("heading", { name: "Create an account" });

    await fillRegistration(user);
    await user.click(screen.getByRole("button", { name: "Create account" }));

    await screen.findByRole("heading", { name: "Sign in" });
    expect(currentAddress(router)).toBe("/signin");
    expect(screen.getByLabelText("Email")).toHaveValue(GOOD_EMAIL);
    expect(screen.getByLabelText("Password")).toHaveValue("");
    expect(screen.getByTestId("sign-in-session-message")).toHaveTextContent(ACCOUNT_CREATED_MESSAGE);
    expect(manager.getState().status).toBe("signedOut");
  });
});

// ---------------------------------------------------------------------------
// Sign in
// ---------------------------------------------------------------------------

async function signInWith(user: ReturnType<typeof userEvent.setup>, email: string, password: string) {
  await user.type(screen.getByLabelText("Email"), email);
  await user.type(screen.getByLabelText("Password"), password);
  await user.click(screen.getByRole("button", { name: "Sign in" }));
}

describe("SignInScreen", () => {
  it("signs a student in and opens the student home when no screen was requested (2.2)", async () => {
    const backend = new FakeBackend().on(LOGIN, ok(tokenBody("student")));
    const user = userEvent.setup();
    const { router, manager } = renderApp(backend, "/signin");
    await screen.findByRole("heading", { name: "Sign in" });

    await signInWith(user, GOOD_EMAIL, GOOD_PASSWORD);

    await waitFor(() => expect(currentAddress(router)).toBe("/dashboard"));
    expect(backend.callsTo(LOGIN)[0]?.body).toEqual({ email: GOOD_EMAIL, password: GOOD_PASSWORD });
    const state = manager.getState();
    expect(state.status === "signedIn" && state.user).toMatchObject({ id: USER_ID, role: "student" });
    expect(window.sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBe("refresh-token-1");
    expect(window.localStorage.length).toBe(0);
    expect(await screen.findByTestId("current-user-role")).toHaveTextContent("Student");
  });

  it("signs a teacher in and opens the class list (2.2)", async () => {
    const backend = new FakeBackend().on(LOGIN, ok(tokenBody("teacher")));
    const user = userEvent.setup();
    const { router } = renderApp(backend, "/signin");
    await screen.findByRole("heading", { name: "Sign in" });

    await signInWith(user, GOOD_EMAIL, GOOD_PASSWORD);

    await waitFor(() => expect(currentAddress(router)).toBe("/classes"));
  });

  it("opens the originally requested address, with its filter values, after sign-in (2.2, 3.1)", async () => {
    const backend = new FakeBackend().on(LOGIN, ok(tokenBody("student")));
    const user = userEvent.setup();
    const requested = "/gaps?topic_ids=a1&completed_only=true";
    const { router } = renderApp(backend, requested);

    await screen.findByRole("heading", { name: "Sign in" });
    expect(router.state.location.pathname).toBe("/signin");
    expect(router.state.location.search).toContain("returnTo=");

    await signInWith(user, GOOD_EMAIL, GOOD_PASSWORD);

    await waitFor(() => expect(currentAddress(router)).toBe(requested));
  });

  it("ignores a return address that is not a Web_App screen and opens the role home (3.3)", async () => {
    const backend = new FakeBackend().on(LOGIN, ok(tokenBody("student")));
    const user = userEvent.setup();
    const { router } = renderApp(backend, `/signin?returnTo=${encodeURIComponent("https://evil.example/x")}`);
    await screen.findByRole("heading", { name: "Sign in" });

    await signInWith(user, GOOD_EMAIL, GOOD_PASSWORD);

    await waitFor(() => expect(currentAddress(router)).toBe("/dashboard"));
  });

  it("answers 401 with 'Incorrect email or password', clears the password and keeps the email (2.3)", async () => {
    const backend = new FakeBackend().on(LOGIN, fail(401, "Invalid credentials"));
    const user = userEvent.setup();
    const { router, manager } = renderApp(backend, "/signin");
    await screen.findByRole("heading", { name: "Sign in" });

    await signInWith(user, GOOD_EMAIL, "wrong password");

    expect(await screen.findByText("Incorrect email or password")).toBeInTheDocument();
    expect(screen.getByLabelText("Password")).toHaveValue("");
    expect(screen.getByLabelText("Email")).toHaveValue(GOOD_EMAIL);
    expect(manager.getState().status).toBe("signedOut");
    expect(window.sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBeNull();
    expect(currentAddress(router)).toBe("/signin");
    expect(screen.getByRole("heading", { name: "Sign in" })).toBeInTheDocument();
  });

  it("shows field errors for an invalid email and an empty password and sends nothing (2.9)", async () => {
    const backend = new FakeBackend();
    const user = userEvent.setup();
    renderApp(backend, "/signin");
    await screen.findByRole("heading", { name: "Sign in" });

    await user.type(screen.getByLabelText("Email"), "nope");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    expect(fieldErrorFor(screen.getByLabelText("Email"))).toHaveTextContent(EMAIL_ERROR_MESSAGE);
    expect(fieldErrorFor(screen.getByLabelText("Password"))).toHaveTextContent("A password is required");
    expect(backend.calls).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// Accessibility
// ---------------------------------------------------------------------------

describe("authentication screens accessibility", () => {
  it("has no axe violations on the registration screen, also with field errors shown", async () => {
    const user = userEvent.setup();
    const { container } = renderApp(new FakeBackend(), "/register");
    await screen.findByRole("heading", { name: "Create an account" });
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByRole("button", { name: "Create account" }));
    expect(fieldErrorFor(screen.getByLabelText("Email"))).toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("has no axe violations on the sign-in screen, also with the 401 message shown", async () => {
    const backend = new FakeBackend().on(LOGIN, fail(401, "Invalid credentials"));
    const user = userEvent.setup();
    const { container } = renderApp(backend, "/signin");
    await screen.findByRole("heading", { name: "Sign in" });
    expect(await axe(container)).toHaveNoViolations();

    await signInWith(user, GOOD_EMAIL, "wrong password");
    await screen.findByText("Incorrect email or password");
    expect(await axe(container)).toHaveNoViolations();
  });
});
