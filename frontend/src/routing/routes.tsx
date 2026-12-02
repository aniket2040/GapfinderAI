/**
 * Route table of the Web_App.
 *
 * Every screen of `SCREENS` (`paths.ts`) gets a route wrapped in the `RouteGuard` with the
 * access rule of the screen. Screens are plugged in through the `screens` argument of
 * `createAppRoutes`, keyed by `ScreenKey`; a screen that is not given renders a placeholder
 * with the screen name. This is the extension point used when the screens are wired in.
 *
 * Layout: one `AppLayout` route holds all screens, so the header, the live regions and the
 * focus handling are shared. Each route carries `handle.title`, the screen name for the
 * document title (Req 17.10).
 *
 * Requirements: 3.1, 3.4, 3.5, 3.6, 3.9, 17.10
 */
import type { ReactElement } from "react";
import { Navigate, createBrowserRouter, createMemoryRouter, type RouteObject } from "react-router-dom";

import { useSession } from "../session/SessionProvider";
import { RouteState } from "../screens/shared/RouteState";
import { AppLayout } from "./AppLayout";
import { RouteGuard } from "./RouteGuard";
import { SCREENS, STUDENT_HOME_PATH, homePathFor, type ScreenDefinition, type ScreenKey } from "./paths";
import type { ScreenHandle } from "./screenContext";

/** Screen elements by key. Missing keys render a placeholder. */
export type ScreenElements = Partial<Record<ScreenKey, ReactElement>>;

/** Placeholder for a screen that is not wired in yet. */
export function PlaceholderScreen({ title }: { title: string }) {
  return (
    <section data-testid="placeholder-screen">
      <h1 tabIndex={-1}>{title}</h1>
    </section>
  );
}

/** Opens the home screen of the signed-in user. Used for the address "/". */
function HomeRedirect() {
  const { user } = useSession();
  return <Navigate to={user === null ? STUDENT_HOME_PATH : homePathFor(user.role)} replace />;
}

/** Shown for an address that is not a screen of the Web_App. */
export const UNKNOWN_ADDRESS_TITLE = "Page not found";

function UnknownAddressScreen() {
  return (
    <RouteState
      title={UNKNOWN_ADDRESS_TITLE}
      action={{ to: "/", label: "Go to your home screen" }}
      data-testid="unknown-address-screen"
    >
      There is no screen at this address.
    </RouteState>
  );
}

function routeFor(definition: ScreenDefinition, screens: ScreenElements): RouteObject {
  const handle: ScreenHandle = { title: definition.title };
  const element = screens[definition.key] ?? <PlaceholderScreen title={definition.title} />;
  return {
    path: definition.path,
    handle,
    element: (
      <RouteGuard access={definition.access} honorReturnAddress={definition.key !== "register"}>
        {element}
      </RouteGuard>
    ),
  };
}

export function createAppRoutes(screens: ScreenElements = {}): RouteObject[] {
  return [
    {
      element: <AppLayout />,
      children: [
        ...SCREENS.map((definition) => routeFor(definition, screens)),
        {
          index: true,
          element: (
            <RouteGuard access="signedIn">
              <HomeRedirect />
            </RouteGuard>
          ),
        },
        {
          path: "*",
          handle: { title: UNKNOWN_ADDRESS_TITLE } satisfies ScreenHandle,
          element: <UnknownAddressScreen />,
        },
      ],
    },
  ];
}

/** Router with browser history, for `main.tsx`. */
export function createAppRouter(screens: ScreenElements = {}) {
  return createBrowserRouter(createAppRoutes(screens));
}

/** Router with in-memory history, for tests. */
export function createAppMemoryRouter(initialEntries: string[], screens: ScreenElements = {}) {
  return createMemoryRouter(createAppRoutes(screens), { initialEntries });
}
