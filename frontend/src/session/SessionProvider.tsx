/**
 * React binding for the Session_Manager.
 *
 * `SessionProvider` owns one `SessionManager`, starts the load-time restore when it
 * mounts, and publishes the session state and commands through context.
 * Pass `manager` to supply a preconfigured instance, for example one created with the
 * `clearCaches` callback that clears the in-memory API cache (Req 18.7, 18.8).
 *
 * Requirements: 2.5, 3.2
 */
import { createContext, useContext, useEffect, useMemo, useRef, useSyncExternalStore, type ReactNode } from "react";
import type { GapFinderClient, RegisterRequest } from "@gapfinder/api-client";

import { SessionManager, type CurrentUser, type SessionState } from "./SessionManager";

export interface SessionContextValue {
  state: SessionState;
  /** The signed-in user, or `null` while restoring or signed out. */
  user: CurrentUser | null;
  login(email: string, password: string): Promise<void>;
  registerAndSignIn(body: RegisterRequest): Promise<void>;
  logout(): Promise<void>;
  /** Repeats the load-time restore, for the retry control after a 503. */
  restore(): Promise<void>;
  getClient(): GapFinderClient;
  /** The manager itself, for code outside React. */
  manager: SessionManager;
}

const SessionContext = createContext<SessionContextValue | null>(null);

export interface SessionProviderProps {
  children: ReactNode;
  /** Preconfigured manager. A default one is created when omitted. */
  manager?: SessionManager;
}

export function SessionProvider({ children, manager: provided }: SessionProviderProps): JSX.Element {
  const created = useRef<SessionManager | null>(null);
  if (provided === undefined && created.current === null) created.current = new SessionManager();
  const manager = provided ?? (created.current as SessionManager);

  const state = useSyncExternalStore(
    (onChange) => manager.subscribe(onChange),
    () => manager.getState(),
  );

  useEffect(() => {
    void manager.restore();
  }, [manager]);

  const value = useMemo<SessionContextValue>(
    () => ({
      state,
      user: state.status === "signedIn" ? state.user : null,
      login: (email, password) => manager.login(email, password),
      registerAndSignIn: (body) => manager.registerAndSignIn(body),
      logout: () => manager.logout(),
      restore: () => manager.restore(),
      getClient: () => manager.getClient(),
      manager,
    }),
    [manager, state],
  );

  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

/** Session state and commands. Must be used inside `SessionProvider`. */
export function useSession(): SessionContextValue {
  const value = useContext(SessionContext);
  if (value === null) throw new Error("useSession must be used inside SessionProvider");
  return value;
}
