/**
 * Route_Guard: decides whether a screen can be shown for the Current_User.
 *
 * - `access="signedIn"` and `"teacher"`:
 *   - while the Session_Manager restores the session, shows a Pending_Indicator in place of
 *     the screen and defers the redirect decision (Req 3.2);
 *   - while signed out, redirects to the sign-in screen with the requested address,
 *     including its filter values, as return address, without rendering the screen (Req 3.1);
 *   - `"teacher"` only: a Student gets the "not available for your role" screen, and the
 *     requested screen is not rendered, so it sends no API requests (Req 3.6).
 * - `access="guest"` (sign-in, registration): a signed-in user is sent on. The sign-in screen
 *   opens the return address after a sign-in that happened on that screen (Req 2.2, 3.3);
 *   a user who is already signed in on arrival, and the registration screen, go to the home
 *   screen of the role (Req 1.5, 3.9).
 *
 * `decideRoute` holds the decision as a pure function.
 *
 * Requirements: 2.2, 3.1, 3.2, 3.3, 3.6, 3.9
 */
import { useContext, useState, type ReactNode } from "react";
import { Navigate, useLocation } from "react-router-dom";

import { PendingIndicator } from "../components/PendingIndicator";
import { useSession } from "../session/SessionProvider";
import type { SessionState } from "../session/SessionManager";
import { ForbiddenScreen } from "../screens/shared/ForbiddenScreen";
import { STUDENT_HOME_PATH, homePathFor, isTeacherRole, type ScreenAccess } from "./paths";
import { addressOf, readReturnAddress, resolvePostSignInPath, signInPathFor } from "./returnAddress";
import { ScreenTitle, SignOutIntentContext } from "./screenContext";

export const FORBIDDEN_SCREEN_TITLE = "Not available for your role";

export type RouteDecision =
  | { kind: "pending" }
  | { kind: "redirect"; to: string }
  | { kind: "forbidden"; homePath: string }
  | { kind: "render" };

export interface DecideRouteInput {
  session: SessionState;
  access: ScreenAccess;
  /** Address of the requested screen, with its query string. */
  requestedAddress: string;
  /** Query string of the requested address, used to read the return address of the sign-in screen. */
  search: string;
  /** Sign-in and registration only: the user was already signed in when the screen opened. */
  signedInOnArrival?: boolean;
  /** Registration ignores the return address and always opens the home screen (Req 1.5). */
  honorReturnAddress?: boolean;
  /** True after an explicit sign-out: the address the user left is not stored (Req 2.7). */
  suppressReturnAddress?: boolean;
}

export function decideRoute(input: DecideRouteInput): RouteDecision {
  const { session, access } = input;

  if (session.status === "restoring") return { kind: "pending" };

  if (access === "guest") {
    if (session.status !== "signedIn") return { kind: "render" };
    const { role } = session.user;
    const useReturnAddress = input.honorReturnAddress !== false && input.signedInOnArrival !== true;
    return {
      kind: "redirect",
      to: useReturnAddress ? resolvePostSignInPath(readReturnAddress(input.search), role) : homePathFor(role),
    };
  }

  if (session.status !== "signedIn") {
    return { kind: "redirect", to: signInPathFor(input.suppressReturnAddress ? null : input.requestedAddress) };
  }
  if (access === "teacher" && !isTeacherRole(session.user.role)) {
    return { kind: "forbidden", homePath: STUDENT_HOME_PATH };
  }
  return { kind: "render" };
}

export interface RouteGuardProps {
  access: ScreenAccess;
  children: ReactNode;
  /** Guest screens only. Defaults to true; the registration screen passes false. */
  honorReturnAddress?: boolean;
}

export function RouteGuard({ access, children, honorReturnAddress = true }: RouteGuardProps) {
  const { state } = useSession();
  const location = useLocation();
  const signOutIntent = useContext(SignOutIntentContext);
  // Fixed at the first render of this screen: tells a sign-in made here from an arrival while signed in.
  const [signedInOnArrival] = useState(() => state.status === "signedIn");

  const decision = decideRoute({
    session: state,
    access,
    requestedAddress: addressOf(location),
    search: location.search,
    signedInOnArrival,
    honorReturnAddress,
    suppressReturnAddress: signOutIntent?.current === true,
  });

  switch (decision.kind) {
    case "pending":
      return <PendingIndicator label="Restoring your session" />;
    case "redirect":
      return <Navigate to={decision.to} replace />;
    case "forbidden":
      return (
        <>
          <ScreenTitle title={FORBIDDEN_SCREEN_TITLE} />
          <ForbiddenScreen homePath={decision.homePath} />
        </>
      );
    case "render":
      return <>{children}</>;
  }
}
