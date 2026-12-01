/**
 * Small contexts shared by the app layout and the Route_Guard.
 *
 * - Screen title override: a screen that is not the route's own screen (the "not available
 *   for your role" screen, a "not found" screen for a resource id) renders `<ScreenTitle>`
 *   so that the document title names what is on screen (Req 17.10).
 * - Sign-out intent: set by the header's sign-out control, so that the guard does not store
 *   the screen the user left as a return address after an explicit sign-out (Req 2.7).
 */
import { createContext, useContext, useEffect, type MutableRefObject } from "react";

export type TitleOverrideSetter = (title: string | null) => void;

export const ScreenTitleContext = createContext<TitleOverrideSetter | null>(null);

/** Sets the screen name for the document title while it is mounted. Renders nothing. */
export function ScreenTitle({ title }: { title: string }): null {
  const setOverride = useContext(ScreenTitleContext);
  useEffect(() => {
    setOverride?.(title);
    return () => setOverride?.(null);
  }, [setOverride, title]);
  return null;
}

/** `true` while the user is signing out on purpose. The layout resets it on the sign-in screen. */
export const SignOutIntentContext = createContext<MutableRefObject<boolean> | null>(null);

/** Route `handle` data: the screen name used for the document title. */
export interface ScreenHandle {
  title: string;
}

export function isScreenHandle(value: unknown): value is ScreenHandle {
  return typeof value === "object" && value !== null && typeof (value as { title?: unknown }).title === "string";
}
