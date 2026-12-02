/**
 * Application layout: the responsive signed-in shell and the mounted live regions.
 *
 * - Desktop (1024px and wider): a left sidebar with the wordmark and the primary navigation,
 *   and a content column with a compact top bar (user actions) above the screen. The active
 *   destination is marked visually and with `aria-current="page"` (Req 19.3).
 * - Below 1024px: the sidebar becomes a navigation drawer opened by the menu button in the
 *   top bar. While open it is a labelled dialog. It closes on Escape, on the backdrop, with
 *   its close button and after navigation. Focus returns to the menu button when the drawer
 *   is dismissed without opening another screen, and the page behind it does not scroll
 *   (Req 19.4, 17.1).
 * - Navigation: Student entries, plus Classes for a Teacher, in a fixed order (Req 3.4, 3.5).
 * - User menu: the role and, when known, the full name, otherwise the email (Req 3.8).
 * - On each screen change the document title names the screen and keyboard focus moves to
 *   the main heading of the screen (Req 17.10). When the screen has no heading yet, focus
 *   goes to the main area, and moves to the heading when one appears. The skip link is the
 *   first focusable element.
 * - `LiveRegion` is mounted here once for the whole app (Req 17.4, 17.5).
 *
 * Requirements: 3.4, 3.5, 3.8, 17.1, 17.6, 17.9, 17.10, 19.3, 19.4, 19.5, 19.14
 */
import { useCallback, useContext, useEffect, useRef, useState } from "react";
import { NavLink, Outlet, useLocation, useMatches } from "react-router-dom";
import { ApiError } from "@gapfinder/api-client";

import { Button } from "../components/Button";
import { cx } from "../components/classNames";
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

/** The persistent sidebar starts at 1024 CSS pixels (64rem). Keep in sync with `layout.css`. */
const DESKTOP_SHELL_QUERY = "(min-width: 64rem)";

/** Class on `body` that stops the page behind the open drawer from scrolling. */
const SCROLL_LOCK_CLASS = "is-scroll-locked";

const SIDEBAR_ID = "app-sidebar";

function readCompactShell(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
  return !window.matchMedia(DESKTOP_SHELL_QUERY).matches;
}

/**
 * True below 1024px, where the sidebar is a drawer. Without `matchMedia` the desktop shell is
 * assumed, so the navigation is always present.
 */
function useCompactShell(): boolean {
  const [compact, setCompact] = useState(readCompactShell);

  useEffect(() => {
    if (typeof window.matchMedia !== "function") return undefined;
    const query = window.matchMedia(DESKTOP_SHELL_QUERY);
    const update = (): void => setCompact(!query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);

  return compact;
}

function MenuIcon() {
  return (
    <svg className="app-icon" width="20" height="20" viewBox="0 0 20 20" aria-hidden="true" focusable="false">
      <path d="M3 5h14M3 10h14M3 15h14" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

function CloseIcon() {
  return (
    <svg className="app-icon" width="20" height="20" viewBox="0 0 20 20" aria-hidden="true" focusable="false">
      <path d="M5 5l10 10M15 5L5 15" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

function UserMenu({ user }: { user: CurrentUser }) {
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
    <div className="user-menu">
      <span className="user-menu__identity" data-testid="current-user">
        {name !== null ? (
          <span className="user-menu__name" data-testid="current-user-name">
            {name}
          </span>
        ) : null}
        <span className="user-menu__role" data-testid="current-user-role">
          {roleLabel(user.role)}
        </span>
      </span>
      <Button variant="quiet" onClick={() => void signOut()} disabled={signingOut}>
        Sign out
      </Button>
      {unavailable ? (
        <span className="user-menu__alert" role="alert" data-testid="sign-out-unavailable">
          {AUTH_UNAVAILABLE_MESSAGE}{" "}
          <Button variant="secondary" size="compact" onClick={() => void signOut()}>
            Retry
          </Button>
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
  const menuButtonRef = useRef<HTMLButtonElement | null>(null);
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);
  const signOutIntent = useRef(false);
  const [titleOverride, setTitleOverride] = useState<string | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const compact = useCompactShell();
  const drawerVisible = compact && drawerOpen;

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

  /** Closes the drawer. `restoreFocus` returns focus to the menu button that opened it. */
  const closeDrawer = useCallback((restoreFocus: boolean): void => {
    setDrawerOpen(false);
    if (restoreFocus) menuButtonRef.current?.focus();
  }, []);

  // A new address closes the drawer. Focus then goes to the new screen's heading, not the button.
  useEffect(() => {
    setDrawerOpen(false);
  }, [location.pathname]);

  // The drawer is meaningless on the desktop shell.
  useEffect(() => {
    if (!compact) setDrawerOpen(false);
  }, [compact]);

  // Open drawer: focus its close button, close on Escape and lock page scroll.
  useEffect(() => {
    if (!drawerVisible) return undefined;
    closeButtonRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      closeDrawer(true);
    };
    document.addEventListener("keydown", onKeyDown);
    document.body.classList.add(SCROLL_LOCK_CLASS);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.body.classList.remove(SCROLL_LOCK_CLASS);
    };
  }, [drawerVisible, closeDrawer]);

  /** Choosing the current destination opens no new screen, so focus returns to the menu button. */
  const onNavigate = (path: string): void => {
    closeDrawer(path === location.pathname);
  };

  const main = (
    <main id="main" ref={mainRef} tabIndex={-1} className="app-main page-shell">
      <Outlet />
    </main>
  );

  return (
    <SignOutIntentContext.Provider value={signOutIntent}>
      <ScreenTitleContext.Provider value={setTitleOverride}>
        <a href="#main" className="skip-link" onClick={focusMain}>
          Skip to main content
        </a>
        {user !== null ? (
          <div className="app-shell">
            {drawerVisible ? <div className="app-backdrop" aria-hidden="true" onClick={() => closeDrawer(true)} /> : null}
            <div
              id={SIDEBAR_ID}
              className={cx("app-sidebar", drawerVisible && "app-sidebar--open")}
              hidden={compact && !drawerOpen}
              role={compact ? "dialog" : undefined}
              aria-modal={compact ? true : undefined}
              aria-label={compact ? "Navigation menu" : undefined}
            >
              <div className="app-sidebar__head">
                <span className="app-brand">GapFinder AI</span>
                {compact ? (
                  <Button ref={closeButtonRef} variant="quiet" className="app-sidebar__close" onClick={() => closeDrawer(true)}>
                    <CloseIcon />
                    <span className="visually-hidden">Close menu</span>
                  </Button>
                ) : null}
              </div>
              <nav aria-label="Main navigation">
                <ul className="app-nav" role="list">
                  {navigationFor(user.role).map((entry) => (
                    <li key={entry.path}>
                      <NavLink
                        to={entry.path}
                        className={({ isActive }) => cx("app-nav__link", isActive && "app-nav__link--active")}
                        onClick={() => onNavigate(entry.path)}
                      >
                        {entry.label}
                      </NavLink>
                    </li>
                  ))}
                </ul>
              </nav>
              <p className="app-sidebar__descriptor">A study workspace that finds and closes your knowledge gaps.</p>
            </div>
            <div className="app-content">
              <header className="app-topbar">
                {compact ? (
                  <Button
                    ref={menuButtonRef}
                    variant="secondary"
                    className="app-topbar__menu"
                    aria-expanded={drawerOpen}
                    aria-controls={SIDEBAR_ID}
                    onClick={() => setDrawerOpen(true)}
                  >
                    <MenuIcon />
                    <span>Menu</span>
                  </Button>
                ) : null}
                {compact ? <p className="app-topbar__context">{screenTitle ?? APP_NAME}</p> : null}
                <UserMenu user={user} />
              </header>
              {main}
            </div>
          </div>
        ) : (
          <div className="app-shell app-shell--bare">
            <header className="app-topbar app-topbar--bare">
              <span className="app-brand">GapFinder AI</span>
            </header>
            {main}
          </div>
        )}
        <LiveRegion />
      </ScreenTitleContext.Provider>
    </SignOutIntentContext.Provider>
  );
}
