/**
 * Application layout: header with role-based navigation and the Current_User, the main
 * area for the screen, and the mounted live regions.
 *
 * - Navigation: Student entries, plus Classes for a Teacher, in a fixed order (Req 3.4, 3.5).
 * - Header: the role and, when known, the full name, otherwise the email (Req 3.8).
 * - On each screen change the document title names the screen and keyboard focus moves to
 *   the main heading of the screen (Req 17.10). When the screen has no heading yet, focus
 *   goes to the main area, and moves to the heading when one appears.
 * - `LiveRegion` is mounted here once for the whole app (Req 17.4, 17.5).
 *
 * Requirements: 3.4, 3.5, 3.8, 17.1, 17.10
 */
import { useCallback, useContext, useEffect, useRef, useState, type CSSProperties } from "react";
import { NavLink, Outlet, useLocation, useMatches } from "react-router-dom";
import { ApiError } from "@gapfinder/api-client";

import { LiveRegion } from "../components/LiveRegion";
import { AUTH_UNAVAILABLE_MESSAGE, type CurrentUser } from "../session/SessionManager";
import { useSession } from "../session/SessionProvider";
import { SIGN_IN_PATH, navigationFor, roleLabel } from "./paths";
import { ScreenTitleContext, SignOutIntentContext, isScreenHandle } from "./screenContext";

export const APP_NAME = "GapFinder";

/** Document title for a screen name, for example "Dashboard - GapFinder" (Req 17.10). */
export function documentTitleFor(screenTitle: string | null | undefined): string {
  return screenTitle ? `${screenTitle} - ${APP_NAME}` : APP_NAME;
}

/** The name to show next to the role: full name, else email, else nothing (Req 3.8). */
export function userDisplayName(user: Pick<CurrentUser, "fullName" | "email">): string | null {
  if (user.fullName !== undefined && user.fullName.trim() !== "") return user.fullName;
  if (user.email !== undefined && user.email.trim() !== "") return user.email;
  return null;
}

/** How long a screen may take to render its heading before focus stays on the main area. */
const HEADING_WAIT_MS = 3000;

/**
 * Moves focus to the first `h1` inside `main`. When there is none yet, focuses `main` and
 * watches for a heading for a short time, moving focus to it only while focus is still on
 * `main` or on the page body. Returns a function that stops the watching.
 */
export function focusMainHeading(main: HTMLElement): () => void {
  const focusElement = (element: HTMLElement): void => {
    if (!element.hasAttribute("tabindex")) element.setAttribute("tabindex", "-1");
    element.focus();
  };

  const heading = main.querySelector<HTMLElement>("h1");
  if (heading !== null) {
    focusElement(heading);
    return () => undefined;
  }

  focusElement(main);
  if (typeof MutationObserver === "undefined") return () => undefined;

  const stop = (): void => {
    observer.disconnect();
    window.clearTimeout(timer);
  };
  const observer = new MutationObserver(() => {
    const found = main.querySelector<HTMLElement>("h1");
    if (found === null) return;
    stop();
    const active = document.activeElement;
    if (active === main || active === document.body || active === null) focusElement(found);
  });
  const timer = window.setTimeout(stop, HEADING_WAIT_MS);
  observer.observe(main, { childList: true, subtree: true });
  return stop;
}

const headerStyle: CSSProperties = {
  display: "flex",
  flexWrap: "wrap",
  alignItems: "center",
  gap: "0.5rem 1rem",
  padding: "0.5rem 1rem",
  borderBottom: "1px solid #595959",
};

const listStyle: CSSProperties = {
  display: "flex",
  flexWrap: "wrap",
  gap: "0.25rem 1rem",
  listStyle: "none",
  margin: 0,
  padding: 0,
};

const skipLinkStyle: CSSProperties = { position: "absolute", left: "0.5rem", top: "-3rem" };

function UserBar({ user }: { user: CurrentUser }) {
  const { logout } = useSession();
  const signOutIntent = useContext(SignOutIntentContext);
  const [unavailable, setUnavailable] = useState(false);
  const [signingOut, setSigningOut] = useState(false);
  const name = userDisplayName(user);

  const signOut = useCallback(async () => {
    if (signOutIntent !== null) signOutIntent.current = true;
    setSigningOut(true);
    setUnavailable(false);
    try {
      await logout();
    } catch (error) {
      // 503: the user stays signed in and can retry (Req 2.8).
      if (signOutIntent !== null) signOutIntent.current = false;
      if (error instanceof ApiError && error.status === 503) setUnavailable(true);
      setSigningOut(false);
    }
  }, [logout, signOutIntent]);

  return (
    <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "0.5rem", marginLeft: "auto" }}>
      <span data-testid="current-user">
        <span data-testid="current-user-role">{roleLabel(user.role)}</span>
        {name !== null ? (
          <>
            {": "}
            <span data-testid="current-user-name">{name}</span>
          </>
        ) : null}
      </span>
      <button type="button" onClick={() => void signOut()} disabled={signingOut}>
        Sign out
      </button>
      {unavailable ? (
        <span role="alert" data-testid="sign-out-unavailable">
          {AUTH_UNAVAILABLE_MESSAGE}{" "}
          <button type="button" onClick={() => void signOut()}>
            Retry
          </button>
        </span>
      ) : null}
    </div>
  );
}

export function AppLayout() {
  const { state, user } = useSession();
  const location = useLocation();
  const matches = useMatches();
  const mainRef = useRef<HTMLElement | null>(null);
  const signOutIntent = useRef(false);
  const [titleOverride, setTitleOverride] = useState<string | null>(null);

  const routeTitle = [...matches].reverse().find((match) => isScreenHandle(match.handle));
  const screenTitle = titleOverride ?? (routeTitle !== undefined && isScreenHandle(routeTitle.handle) ? routeTitle.handle.title : null);

  useEffect(() => {
    document.title = documentTitleFor(screenTitle);
  }, [screenTitle]);

  // The explicit sign-out has done its job once the sign-in screen is open.
  useEffect(() => {
    if (location.pathname === SIGN_IN_PATH && state.status === "signedOut") signOutIntent.current = false;
  }, [location.pathname, state.status]);

  // Screen change: move focus to the main heading (Req 17.10). The session status is part of
  // the key because the screen replaces the "restoring" indicator when restoration ends.
  const sessionStatus = state.status;
  useEffect(() => {
    const main = mainRef.current;
    if (main === null) return undefined;
    return focusMainHeading(main);
  }, [location.pathname, sessionStatus]);

  const focusMain = (event: { preventDefault(): void }): void => {
    event.preventDefault();
    const main = mainRef.current;
    if (main !== null) focusMainHeading(main);
  };

  return (
    <SignOutIntentContext.Provider value={signOutIntent}>
      <ScreenTitleContext.Provider value={setTitleOverride}>
        <a href="#main" style={skipLinkStyle} onClick={focusMain} onFocus={(e) => (e.currentTarget.style.top = "0.5rem")} onBlur={(e) => (e.currentTarget.style.top = "-3rem")}>
          Skip to main content
        </a>
        <header style={headerStyle}>
          <strong>GapFinder AI</strong>
          {user !== null ? (
            <>
              <nav aria-label="Main navigation">
                <ul style={listStyle}>
                  {navigationFor(user.role).map((entry) => (
                    <li key={entry.path}>
                      <NavLink to={entry.path}>{entry.label}</NavLink>
                    </li>
                  ))}
                </ul>
              </nav>
              <UserBar user={user} />
            </>
          ) : null}
        </header>
        <main id="main" ref={mainRef} tabIndex={-1} style={{ padding: "1rem", maxWidth: "100%", boxSizing: "border-box" }}>
          <Outlet />
        </main>
        <LiveRegion />
      </ScreenTitleContext.Provider>
    </SignOutIntentContext.Provider>
  );
}
