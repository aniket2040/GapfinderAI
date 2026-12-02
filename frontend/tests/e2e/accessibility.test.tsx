/**
 * Accessibility tests of the whole Web_App through the real router: an axe scan of every screen
 * (and of the blocked, not-found and unknown-address screens), the document title and focus move
 * on each screen change, and keyboard-only operation of the shell and the sign-in screen.
 *
 * Validates: Requirements 17.1, 17.10, 17.11
 */
import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { describe, expect, it } from "vitest";

import { SCREENS, navigationFor } from "../../src/routing/paths";
import { REFRESH_TOKEN_KEY } from "../../src/stores/storage";
import {
  ATTEMPT_ID,
  CLASS_ID,
  FakeApi,
  GOOD_PASSWORD,
  PLAN_ID,
  QUIZ_ID,
  SESSION_ID,
  currentAddress,
  emailFor,
  installE2eSetup,
  renderApp,
  settle,
  type Role,
} from "./harness";

installE2eSetup();

type Call = readonly [method: string, path: string];

interface ScreenCase {
  name: string;
  address: string;
  /** Who is signed in. `null` opens the screen signed out (sign-in and registration). */
  role: Role | null;
  /** Document title expected once the screen is open. */
  title: string;
  /** Requests the screen sends when it opens. */
  calls: readonly Call[];
  /** False when focus is known not to stay on the heading once the screen has loaded (see KNOWN_ISSUES). */
  focusStaysOnHeading?: false;
}

function titleOf(key: string): string {
  const definition = SCREENS.find((screenDefinition) => screenDefinition.key === key);
  if (definition === undefined) throw new Error(`Unknown screen ${key}`);
  return `${definition.title} - GapFinder`;
}

const DASHBOARD_CALLS: readonly Call[] = [
  ["GET", "/api/dashboard/overview"],
  ["GET", "/api/dashboard/topics"],
  ["GET", "/api/dashboard/trends"],
  ["GET", "/api/dashboard/insights"],
];

const CLASS_CALLS: readonly Call[] = [
  ["GET", `/api/teacher/classes/${CLASS_ID}/analytics`],
  ["GET", `/api/teacher/classes/${CLASS_ID}/weak-topics`],
  ["GET", `/api/teacher/classes/${CLASS_ID}/reports`],
];

const SCREEN_CASES: readonly ScreenCase[] = [
  { name: "sign in", address: "/signin", role: null, title: titleOf("signIn"), calls: [] },
  { name: "register", address: "/register", role: null, title: titleOf("register"), calls: [] },
  { name: "dashboard", address: "/dashboard", role: "student", title: titleOf("dashboard"), calls: DASHBOARD_CALLS },
  { name: "materials", address: "/materials", role: "student", title: titleOf("materials"), calls: [] },
  { name: "quiz builder", address: "/quizzes", role: "student", title: titleOf("quizBuilder"), calls: [["GET", "/api/topics"]] },
  { name: "quiz player start", address: `/quizzes/${QUIZ_ID}`, role: "student", title: titleOf("quizPlayer"), calls: [] },
  {
    name: "quiz attempt",
    address: `/attempts/${ATTEMPT_ID}`,
    role: "student",
    title: titleOf("attemptPlayer"),
    calls: [["GET", `/api/attempts/${ATTEMPT_ID}`]],
    focusStaysOnHeading: false,
  },
  {
    name: "gap report",
    address: "/gaps",
    role: "student",
    title: titleOf("gapReport"),
    calls: [
      ["GET", "/api/gaps/analysis"],
      ["GET", "/api/gaps/trends"],
    ],
  },
  { name: "plan list", address: "/plans", role: "student", title: titleOf("planList"), calls: [["GET", "/api/plans"]] },
  { name: "plan form", address: "/plans/new", role: "student", title: titleOf("planForm"), calls: [] },
  {
    name: "plan detail",
    address: `/plans/${PLAN_ID}`,
    role: "student",
    title: titleOf("planDetail"),
    calls: [["GET", `/api/plans/${PLAN_ID}`]],
  },
  { name: "assistant sessions", address: "/assistant", role: "student", title: titleOf("assistantList"), calls: [["GET", "/api/assistant/sessions"]] },
  {
    name: "assistant chat",
    address: `/assistant/${SESSION_ID}`,
    role: "student",
    title: titleOf("assistantChat"),
    calls: [["GET", `/api/assistant/sessions/${SESSION_ID}/messages`]],
  },
  { name: "class list", address: "/classes", role: "teacher", title: titleOf("classList"), calls: [["GET", "/api/teacher/classes"]] },
  {
    name: "class detail",
    address: `/classes/${CLASS_ID}`,
    role: "teacher",
    title: titleOf("classDetail"),
    calls: [["GET", `/api/teacher/classes/${CLASS_ID}/students`]],
  },
  { name: "class analytics", address: `/classes/${CLASS_ID}/analytics`, role: "teacher", title: titleOf("classAnalytics"), calls: CLASS_CALLS },
  // Screens that replace another screen.
  { name: "not available for your role", address: "/classes", role: "student", title: "Not available for your role - GapFinder", calls: [] },
  { name: "not found (bad quiz id)", address: "/quizzes/not-a-uuid", role: "student", title: "Not found - GapFinder", calls: [] },
  { name: "unknown address", address: "/nowhere", role: "student", title: "Page not found - GapFinder", calls: [] },
];

// ---------------------------------------------------------------------------
// axe scan, title and focus of every screen (Req 17.1, 17.10)
// ---------------------------------------------------------------------------

describe("every screen", () => {
  it.each(SCREEN_CASES)("$name: has no axe violations, a screen title and focus on the main heading", async (testCase) => {
    const api = new FakeApi();
    const { container } = await renderApp(api, testCase.address, testCase.role === null ? {} : { signedInAs: testCase.role });

    await screen.findByRole("heading", { level: 1 });
    for (const [method, path] of testCase.calls) {
      await waitFor(() => expect(api.callsTo(method, path).length).toBeGreaterThan(0));
    }
    await settle(100);

    // The fixtures were accepted: no error message replaced the data.
    expect(screen.queryAllByTestId("error-banner")).toHaveLength(0);
    expect(api.unhandled).toEqual([]);

    // Document title names the screen and focus is on its main heading (Req 17.10).
    expect(document.title).toBe(testCase.title);
    if (testCase.focusStaysOnHeading !== false) {
      await waitFor(() => expect(screen.getByRole("heading", { level: 1 })).toHaveFocus());
    }
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);

    // Keyboard order follows the reading order: no positive tabindex anywhere (Req 17.1).
    const positive = Array.from(container.querySelectorAll("[tabindex]")).filter((element) => Number(element.getAttribute("tabindex")) > 0);
    expect(positive).toHaveLength(0);

    expect(await axe(container)).toHaveNoViolations();
  });

  it("quiz player with a question on screen has no axe violations", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { container } = await renderApp(api, `/quizzes/${QUIZ_ID}`, { signedInAs: "student" });

    await user.click(await screen.findByRole("button", { name: "Start quiz" }));
    await screen.findByTestId("quiz-question-heading");
    await settle(100);

    expect(screen.queryAllByTestId("error-banner")).toHaveLength(0);
    expect(await axe(container)).toHaveNoViolations();
  });

  /**
   * KNOWN_ISSUES: `/attempts/:attemptId` first shows a loading view with the heading "Quiz attempt"
   * and then swaps it for the attempt player, whose heading is the quiz title. The layout moves
   * focus to the heading only once per screen change (and watches for a late heading only when
   * there was none), so focus falls to <body> when the heading element is replaced. Req 17.10
   * asks for focus on the main heading on each screen change.
   *
   * `it.fails` passes while the issue exists and fails once it is fixed, which is the signal to
   * turn it into a plain `it` and drop `focusStaysOnHeading: false` from the case above.
   */
  it.fails("KNOWN ISSUE: quiz attempt keeps focus on its heading after the attempt has loaded", async () => {
    const api = new FakeApi();
    await renderApp(api, `/attempts/${ATTEMPT_ID}`, { signedInAs: "student" });
    await screen.findByRole("heading", { level: 1, name: "Algebra basics" });
    await settle(100);
    await waitFor(() => expect(screen.getByRole("heading", { level: 1 })).toHaveFocus(), { timeout: 1000 });
  });

  it("moves the title and focus on every screen change within the app", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { router } = await renderApp(api, "/dashboard", { signedInAs: "student" });
    await screen.findByTestId("dashboard-screen");

    await user.click(screen.getByRole("link", { name: "Materials" }));
    await waitFor(() => expect(currentAddress(router)).toBe("/materials"));
    await waitFor(() => expect(document.title).toBe(titleOf("materials")));
    await waitFor(() => expect(screen.getByRole("heading", { level: 1 })).toHaveFocus());

    await user.click(screen.getByRole("link", { name: "Assistant" }));
    await waitFor(() => expect(currentAddress(router)).toBe("/assistant"));
    await waitFor(() => expect(document.title).toBe(titleOf("assistantList")));
    await waitFor(() => expect(screen.getByRole("heading", { level: 1 })).toHaveFocus());
  });
});

// ---------------------------------------------------------------------------
// Keyboard-only focus movement (Req 17.1, 17.10, 17.11)
// ---------------------------------------------------------------------------

function activeText(): string {
  return document.activeElement?.textContent?.trim() ?? "";
}

function blurActive(): void {
  (document.activeElement as HTMLElement | null)?.blur();
}

describe("keyboard-only operation", () => {
  it("reaches the skip link first and moves focus to the main heading with Enter", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    await renderApp(api, "/materials", { signedInAs: "student" });
    await waitFor(() => expect(screen.getByRole("heading", { level: 1 })).toHaveFocus());

    blurActive();
    await user.tab();
    expect(screen.getByRole("link", { name: "Skip to main content" })).toHaveFocus();

    await user.keyboard("{Enter}");
    expect(screen.getByRole("heading", { level: 1 })).toHaveFocus();
  });

  it.each([
    ["student", ["Dashboard", "Materials", "Quizzes", "Gap Report", "Revision Plans", "Assistant"]],
    ["teacher", ["Dashboard", "Materials", "Quizzes", "Gap Report", "Revision Plans", "Assistant", "Classes"]],
  ] as const)("tabs through the %s navigation in display order, then to Sign out", async (role, labels) => {
    const api = new FakeApi();
    const user = userEvent.setup();
    await renderApp(api, "/materials", { signedInAs: role });
    await waitFor(() => expect(screen.getByRole("heading", { level: 1 })).toHaveFocus());
    expect(navigationFor(role).map((entry) => entry.label)).toEqual(labels);

    blurActive();
    await user.tab();
    expect(activeText()).toBe("Skip to main content");
    for (const label of labels) {
      await user.tab();
      expect(activeText()).toBe(label);
      expect(document.activeElement?.tagName).toBe("A");
    }
    await user.tab();
    expect(activeText()).toBe("Sign out");
    expect(document.activeElement?.tagName).toBe("BUTTON");

    // Shift+Tab walks back.
    await user.tab({ shift: true });
    expect(activeText()).toBe(labels[labels.length - 1]);
  });

  it("follows a navigation link with Enter and focuses the heading of the new screen", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { router } = await renderApp(api, "/materials", { signedInAs: "student" });
    await waitFor(() => expect(screen.getByRole("heading", { level: 1 })).toHaveFocus());

    blurActive();
    await user.tab(); // skip link
    await user.tab(); // Dashboard
    await user.tab(); // Materials
    await user.tab(); // Quizzes
    expect(activeText()).toBe("Quizzes");
    await user.keyboard("{Enter}");

    await waitFor(() => expect(currentAddress(router)).toBe("/quizzes"));
    await waitFor(() => expect(document.title).toBe(titleOf("quizBuilder")));
    await waitFor(() => expect(screen.getByRole("heading", { level: 1, name: "Build a quiz" })).toHaveFocus());
  });

  it("signs in with the keyboard alone and focuses the first failing field on a rejected submit", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { router, manager } = await renderApp(api, "/signin");
    await waitFor(() => expect(screen.getByRole("heading", { level: 1, name: "Sign in" })).toHaveFocus());

    // The fields come in reading order after the skip link.
    blurActive();
    await user.tab();
    expect(screen.getByRole("link", { name: "Skip to main content" })).toHaveFocus();
    await user.tab();
    expect(screen.getByLabelText("Email")).toHaveFocus();
    await user.tab();
    expect(screen.getByLabelText("Password")).toHaveFocus();
    await user.tab();
    expect(screen.getByRole("button", { name: "Sign in" })).toHaveFocus();

    // Enter on the empty form: nothing is sent and focus goes to the first failing field (Req 17.11).
    await user.keyboard("{Enter}");
    await waitFor(() => expect(screen.getByLabelText("Email")).toHaveFocus());
    expect(screen.getByLabelText("Email")).toHaveAttribute("aria-invalid", "true");
    expect(api.callsTo("POST", "/api/auth/login")).toHaveLength(0);

    // Type and submit with Enter in the password field.
    await user.keyboard(emailFor("student"));
    await user.tab();
    expect(screen.getByLabelText("Password")).toHaveFocus();
    await user.keyboard(`${GOOD_PASSWORD}{Enter}`);

    await waitFor(() => expect(manager.getState().status).toBe("signedIn"));
    await waitFor(() => expect(currentAddress(router)).toBe("/dashboard"));
    await waitFor(() => expect(screen.getByRole("heading", { level: 1, name: "Dashboard" })).toHaveFocus());
    expect(api.callsTo("POST", "/api/auth/login")[0]?.body).toEqual({ email: emailFor("student"), password: GOOD_PASSWORD });
  });

  it("signs out with the keyboard and lands on the sign-in heading", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { router } = await renderApp(api, "/materials", { signedInAs: "student" });
    await waitFor(() => expect(screen.getByRole("heading", { level: 1 })).toHaveFocus());

    blurActive();
    await user.tab(); // skip link
    for (let step = 0; step < navigationFor("student").length; step += 1) await user.tab();
    await user.tab();
    expect(screen.getByRole("button", { name: "Sign out" })).toHaveFocus();
    await user.keyboard(" ");

    await waitFor(() => expect(currentAddress(router)).toBe("/signin"));
    await waitFor(() => expect(screen.getByRole("heading", { level: 1, name: "Sign in" })).toHaveFocus());
    expect(window.sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBeNull();
  });
});
