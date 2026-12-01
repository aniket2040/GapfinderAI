/**
 * End-to-end integration tests of the whole Web_App: the real router (`createAppMemoryRouter`
 * with every real screen), layout, route guard, session provider, session manager, request
 * runner and in-memory cache, with a fake backend behind `fetch`.
 *
 * Covers the sign-in to guarded route return flow, a student blocked from teacher routes, and
 * sign-out clearing the in-memory cache, the Topic_Registry and the stored refresh token.
 *
 * Validates: Requirements 3.1, 3.6, 17.10, 18.7
 */
import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { cacheGet, cacheSet, getCacheUser } from "../../src/requests/cache";
import { REFRESH_TOKEN_KEY, topicsKey } from "../../src/stores/storage";
import {
  CLASS_ID,
  FakeApi,
  GOOD_PASSWORD,
  PLAN_ID,
  STUDENT_ID,
  T_ALGEBRA,
  currentAddress,
  emailFor,
  installE2eSetup,
  jsonResponse,
  renderApp,
  tokenPair,
  type Role,
} from "./harness";

installE2eSetup();

async function signInThroughTheScreen(user: ReturnType<typeof userEvent.setup>, role: Role) {
  await screen.findByRole("heading", { level: 1, name: "Sign in" });
  await user.type(screen.getByLabelText("Email"), emailFor(role));
  await user.type(screen.getByLabelText("Password"), GOOD_PASSWORD);
  await user.click(screen.getByRole("button", { name: "Sign in" }));
}

// ---------------------------------------------------------------------------
// Sign-in to guarded route return flow (Req 3.1)
// ---------------------------------------------------------------------------

describe("sign-in to guarded route return flow", () => {
  it("sends a signed-out visitor to sign-in without loading the guarded screen, then returns to the resource address", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const requested = `/plans/${PLAN_ID}`;
    const { router } = await renderApp(api, requested);

    await screen.findByRole("heading", { level: 1, name: "Sign in" });
    expect(router.state.location.pathname).toBe("/signin");
    expect(new URLSearchParams(router.state.location.search).get("returnTo")).toBe(requested);
    expect(api.callsUnder("/api/plans")).toHaveLength(0);

    await signInThroughTheScreen(user, "student");

    await waitFor(() => expect(currentAddress(router)).toBe(requested));
    await waitFor(() => expect(api.callsTo("GET", `/api/plans/${PLAN_ID}`).length).toBeGreaterThan(0));
    expect(document.title).toBe("Revision plan - GapFinder");
  });

  it("keeps the filter values of the requested address through sign-in", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { router } = await renderApp(api, `/gaps?topic_ids=${T_ALGEBRA}&completed_only=true`);

    await screen.findByRole("heading", { level: 1, name: "Sign in" });
    expect(router.state.location.search).toContain("returnTo=");

    await signInThroughTheScreen(user, "student");

    await waitFor(() => expect(router.state.location.pathname).toBe("/gaps"));
    const params = new URLSearchParams(router.state.location.search);
    expect(params.get("completed_only")).toBe("true");
    expect(params.get("topic_ids")).toBe(T_ALGEBRA);
    await waitFor(() => expect(api.callsTo("GET", "/api/gaps/analysis").length).toBeGreaterThan(0));
    expect(api.callsTo("GET", "/api/gaps/analysis")[0]?.search).toContain("completed_only=true");
  });

  it("opens the role home screen when no screen was requested", async () => {
    const student = await renderApp(new FakeApi(), "/signin");
    await signInThroughTheScreen(userEvent.setup(), "student");
    await waitFor(() => expect(currentAddress(student.router)).toBe("/dashboard"));
    student.unmount();

    const teacher = await renderApp(new FakeApi(), "/signin");
    await signInThroughTheScreen(userEvent.setup(), "teacher");
    await waitFor(() => expect(currentAddress(teacher.router)).toBe("/classes"));
  });

  it("restores a stored session on load and opens the requested screen without visiting sign-in", async () => {
    const api = new FakeApi().on("POST", "/api/auth/refresh", () => jsonResponse(tokenPair("student")));
    window.sessionStorage.setItem(REFRESH_TOKEN_KEY, "refresh-token-student");
    const { router, manager } = await renderApp(api, "/materials");

    // The guard waits for the restore instead of redirecting (Req 3.2).
    expect(router.state.location.pathname).toBe("/materials");
    expect(screen.queryByRole("heading", { level: 1, name: "Sign in" })).not.toBeInTheDocument();

    await waitFor(() => expect(manager.getState().status).toBe("signedIn"));
    await waitFor(() => expect(document.title).toBe("Materials - GapFinder"));
    expect(currentAddress(router)).toBe("/materials");
    expect(api.callsTo("POST", "/api/auth/login")).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// Student blocked from teacher routes (Req 3.6)
// ---------------------------------------------------------------------------

const TEACHER_ADDRESSES = ["/classes", `/classes/${CLASS_ID}`, `/classes/${CLASS_ID}/analytics`];

describe("student blocked from teacher routes", () => {
  it.each(TEACHER_ADDRESSES)("shows 'not available for your role' for %s and sends no teacher request", async (address) => {
    const api = new FakeApi();
    const { router } = await renderApp(api, address, { signedInAs: "student" });

    const forbidden = await screen.findByTestId("forbidden-screen");
    expect(forbidden).toHaveTextContent("This screen is not available for your role.");
    expect(screen.getByRole("heading", { level: 1, name: "Not available for your role" })).toBeInTheDocument();
    expect(document.title).toBe("Not available for your role - GapFinder");
    expect(currentAddress(router)).toBe(address);

    // The teacher screen was not rendered, so it asked the backend for nothing (Req 3.6).
    expect(screen.queryByTestId("class-list-screen")).not.toBeInTheDocument();
    expect(api.callsUnder("/api/teacher")).toHaveLength(0);

    // The student navigation has no Classes entry (Req 3.4).
    expect(screen.queryByRole("link", { name: "Classes" })).not.toBeInTheDocument();
  });

  it("offers a link from the blocked screen back to the student home screen", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { router } = await renderApp(api, "/classes", { signedInAs: "student" });

    await user.click(await screen.findByRole("link", { name: "Go to your home screen" }));

    await waitFor(() => expect(currentAddress(router)).toBe("/dashboard"));
    expect(await screen.findByTestId("dashboard-screen")).toBeInTheDocument();
  });

  it("blocks a student who signs in after opening a teacher address", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { router } = await renderApp(api, `/classes/${CLASS_ID}/analytics`);

    await screen.findByRole("heading", { level: 1, name: "Sign in" });
    expect(api.callsUnder("/api/teacher")).toHaveLength(0);
    await signInThroughTheScreen(user, "student");

    await screen.findByTestId("forbidden-screen");
    expect(currentAddress(router)).toBe(`/classes/${CLASS_ID}/analytics`);
    expect(api.callsUnder("/api/teacher")).toHaveLength(0);
  });

  it("lets a teacher and an admin open the teacher screens", async () => {
    for (const role of ["teacher", "admin"] as const) {
      const api = new FakeApi();
      const view = await renderApp(api, "/classes", { signedInAs: role });

      expect(await screen.findByTestId("class-list-screen")).toBeInTheDocument();
      expect(screen.queryByTestId("forbidden-screen")).not.toBeInTheDocument();
      expect(screen.getByRole("link", { name: "Classes" })).toBeInTheDocument();
      expect(api.callsTo("GET", "/api/teacher/classes").length).toBeGreaterThan(0);
      view.unmount();
    }
  });
});

// ---------------------------------------------------------------------------
// Sign-out clears the caches (Req 18.7)
// ---------------------------------------------------------------------------

describe("sign-out clears caches", () => {
  it("clears the in-memory cache, the Topic_Registry and the stored refresh token, and opens sign-in", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { router, manager } = await renderApp(api, "/dashboard", { signedInAs: "student" });

    await screen.findByTestId("dashboard-insight");
    // Topics seen in responses are learned in the per-user Topic_Registry (Req 7.1).
    await waitFor(() => expect(window.localStorage.getItem(topicsKey(STUDENT_ID))).not.toBeNull());
    cacheSet("e2e:probe", { secret: "student data" });
    expect(getCacheUser()).toBe(STUDENT_ID);
    expect(cacheGet("e2e:probe")).toEqual({ secret: "student data" });
    expect(window.sessionStorage.getItem(REFRESH_TOKEN_KEY)).not.toBeNull();
    expect(manager.getAccessToken()).not.toBeNull();

    await user.click(screen.getByRole("button", { name: "Sign out" }));

    await screen.findByRole("heading", { level: 1, name: "Sign in" });
    expect(api.callsTo("POST", "/api/auth/logout")).toHaveLength(1);
    // Explicit sign-out does not remember the address the user left (Req 2.7).
    expect(currentAddress(router)).toBe("/signin");
    expect(manager.getState().status).toBe("signedOut");
    expect(manager.getAccessToken()).toBeNull();
    expect(window.sessionStorage.getItem(REFRESH_TOKEN_KEY)).toBeNull();
    expect(window.localStorage.getItem(topicsKey(STUDENT_ID))).toBeNull();
    expect(getCacheUser()).toBeNull();
    expect(cacheGet("e2e:probe")).toBeUndefined();
    expect(screen.queryByTestId("current-user")).not.toBeInTheDocument();
    expect(screen.queryByTestId("dashboard-screen")).not.toBeInTheDocument();
  });

  it("does not show the previous user's data to the next user and refetches for the same user", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { router } = await renderApp(api, "/dashboard", { signedInAs: "student" });
    await screen.findByTestId("dashboard-insight");
    cacheSet("e2e:probe", "first user");
    const overviewCalls = api.callsTo("GET", "/api/dashboard/overview").length;
    expect(overviewCalls).toBeGreaterThan(0);

    await user.click(screen.getByRole("button", { name: "Sign out" }));
    await screen.findByRole("heading", { level: 1, name: "Sign in" });

    // A different user signs in: nothing of the first user is reachable.
    await signInThroughTheScreen(user, "teacher");
    await waitFor(() => expect(currentAddress(router)).toBe("/classes"));
    expect(cacheGet("e2e:probe")).toBeUndefined();
    expect(screen.getByTestId("current-user-role")).toHaveTextContent("Teacher");

    // The same user signs in again: the dashboard asks the backend again instead of using old data.
    await user.click(screen.getByRole("button", { name: "Sign out" }));
    await screen.findByRole("heading", { level: 1, name: "Sign in" });
    await signInThroughTheScreen(user, "student");
    await waitFor(() => expect(currentAddress(router)).toBe("/dashboard"));
    await screen.findByTestId("dashboard-insight");
    expect(api.callsTo("GET", "/api/dashboard/overview").length).toBeGreaterThan(overviewCalls);
    expect(cacheGet("e2e:probe")).toBeUndefined();
  });

  it("sends a signed-out user who opens a guarded address to sign-in", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    const { router } = await renderApp(api, "/dashboard", { signedInAs: "student" });
    await screen.findByTestId("dashboard-insight");
    await user.click(screen.getByRole("button", { name: "Sign out" }));
    await screen.findByRole("heading", { level: 1, name: "Sign in" });
    const callsBefore = api.calls.length;

    await router.navigate("/gaps");

    await waitFor(() => expect(router.state.location.pathname).toBe("/signin"));
    expect(new URLSearchParams(router.state.location.search).get("returnTo")).toBe("/gaps");
    expect(screen.queryByTestId("dashboard-screen")).not.toBeInTheDocument();
    expect(api.calls.slice(callsBefore).filter((call) => call.path.startsWith("/api/gaps"))).toHaveLength(0);
  });
});
