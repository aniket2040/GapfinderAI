/**
 * Application root: the session provider around the router.
 *
 * `createAppSessionManager` wires the Session_Manager to the in-memory API cache: the cache
 * is cleared on sign-out and on auth loss (Req 18.7, 18.8), and its current user follows the
 * session so cached data is never shared between users.
 */
import { StrictMode } from "react";
import { RouterProvider, type createBrowserRouter } from "react-router-dom";

import { clearAll, setCacheUser } from "./requests/cache";
import { SessionManager } from "./session/SessionManager";
import { SessionProvider } from "./session/SessionProvider";

export function createAppSessionManager(): SessionManager {
  const manager = new SessionManager({ clearCaches: () => clearAll() });
  const syncCacheUser = (): void => {
    const state = manager.getState();
    setCacheUser(state.status === "signedIn" ? state.user.id : null);
  };
  syncCacheUser();
  manager.subscribe(syncCacheUser);
  return manager;
}

export interface AppProps {
  manager: SessionManager;
  router: ReturnType<typeof createBrowserRouter>;
}

export function App({ manager, router }: AppProps) {
  return (
    <StrictMode>
      <SessionProvider manager={manager}>
        <RouterProvider router={router} />
      </SessionProvider>
    </StrictMode>
  );
}
