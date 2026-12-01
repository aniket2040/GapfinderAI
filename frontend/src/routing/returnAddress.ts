/**
 * Return-address handling (Req 2.2, 3.1, 3.3).
 *
 * When a signed-out user opens a screen, the Route_Guard sends the user to the sign-in
 * screen and carries the requested address, including its filter values, in the `returnTo`
 * query parameter of the sign-in address. After sign-in the Web_App opens that address.
 * The parameter holds an address only, never a token (Req 2.4).
 *
 * A return address is used only when it is the address of a Web_App screen other than
 * sign-in and registration; anything else, including addresses that point to other sites,
 * is ignored and the home screen of the role opens instead (Req 3.3).
 *
 * Pure logic, no React.
 */
import type { UserRole } from "../logic/jwt/decodeTokenPayload";
import { REGISTER_PATH, SCREENS, SIGN_IN_PATH, homePathFor, type ScreenDefinition } from "./paths";

/** Query parameter of the sign-in address that carries the return address. */
export const RETURN_TO_PARAM = "returnTo";

/** Upper bound for a stored return address, to keep the sign-in address short. */
const MAX_RETURN_ADDRESS_LENGTH = 2048;

function segmentsOf(path: string): string[] {
  return path.split("/").filter((segment) => segment !== "");
}

/** True when `pathname` matches the pattern; `:name` segments match one non-empty segment. */
export function matchesPattern(pattern: string, pathname: string): boolean {
  const expected = segmentsOf(pattern);
  const actual = segmentsOf(pathname);
  if (expected.length !== actual.length) return false;
  return expected.every((segment, index) => segment.startsWith(":") || segment === actual[index]);
}

/** Splits an address into its path and query string. The hash is dropped. */
function splitAddress(address: string): { pathname: string; search: string } {
  const withoutHash = address.split("#", 1)[0];
  const queryStart = withoutHash.indexOf("?");
  if (queryStart === -1) return { pathname: withoutHash, search: "" };
  return { pathname: withoutHash.slice(0, queryStart), search: withoutHash.slice(queryStart) };
}

const RETURN_EXCLUDED_PATHS: readonly string[] = [SIGN_IN_PATH, REGISTER_PATH];

/**
 * True when `address` (path with optional query string) is the address of a Web_App screen
 * and not the sign-in or registration screen. The address must be a path on this site:
 * it starts with a single "/", has no backslash and no control characters.
 */
export function isReturnableScreenAddress(address: string, screens: readonly ScreenDefinition[] = SCREENS): boolean {
  if (typeof address !== "string" || address === "" || address.length > MAX_RETURN_ADDRESS_LENGTH) return false;
  if (!address.startsWith("/") || address.startsWith("//")) return false;
  // eslint-disable-next-line no-control-regex
  if (address.includes("\\") || /[\u0000-\u001f\u007f]/.test(address)) return false;

  const { pathname } = splitAddress(address);
  if (RETURN_EXCLUDED_PATHS.some((excluded) => matchesPattern(excluded, pathname))) return false;
  return screens.some((screen) => matchesPattern(screen.path, pathname));
}

/** Returns the address without its hash when it is a returnable screen address, otherwise `null`. */
export function sanitizeReturnAddress(value: string | null | undefined): string | null {
  if (value === null || value === undefined) return null;
  const { pathname, search } = splitAddress(value);
  const address = `${pathname}${search}`;
  return isReturnableScreenAddress(address) ? address : null;
}

/** The address of a location, including its filter values (Req 3.1). */
export function addressOf(location: { pathname: string; search?: string }): string {
  return `${location.pathname}${location.search ?? ""}`;
}

/**
 * Sign-in address that remembers `returnAddress`. When the address is not returnable, the
 * plain sign-in address is returned, so the home screen opens after sign-in (Req 3.3).
 */
export function signInPathFor(returnAddress: string | null | undefined): string {
  const safe = sanitizeReturnAddress(returnAddress);
  return safe === null ? SIGN_IN_PATH : `${SIGN_IN_PATH}?${RETURN_TO_PARAM}=${encodeURIComponent(safe)}`;
}

/** Reads the return address from a query string. Returns `null` when absent or not returnable. */
export function readReturnAddress(search: string): string | null {
  return sanitizeReturnAddress(new URLSearchParams(search).get(RETURN_TO_PARAM));
}

/**
 * The address to open after sign-in: the return address when it is valid, otherwise the
 * home screen of the role (Req 2.2, 3.3).
 */
export function resolvePostSignInPath(returnAddress: string | null | undefined, role: UserRole): string {
  return sanitizeReturnAddress(returnAddress) ?? homePathFor(role);
}
