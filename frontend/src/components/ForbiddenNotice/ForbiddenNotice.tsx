/**
 * Non-destructive 403 notice (Req 3.7).
 *
 * Renders "You do not have permission for this action" through `ErrorBanner` and nothing
 * else: it does not navigate, sign the user out or clear any state, so the screen keeps its
 * loaded data and form input. Renders nothing for errors of any other kind.
 *
 * Usage: `<ForbiddenNotice error={presented} />` next to the screen's own `ErrorBanner`
 * (which also renders a forbidden error), or use it alone for actions whose only special
 * failure is 403.
 */
import { ErrorBanner } from "../ErrorBanner";
import { MSG_FORBIDDEN } from "../../errors/errorMessages";
import type { PresentedError } from "../../errors/presentError";

/** A `PresentedError` of kind `forbidden`, for callers that detect 403 outside `presentError`. */
export function forbiddenError(): PresentedError {
  return {
    message: MSG_FORBIDDEN,
    fieldErrors: {},
    unmatchedMessages: [],
    retryAfterSeconds: null,
    kind: "forbidden",
  };
}

export function isForbiddenError(error: PresentedError | null): error is PresentedError {
  return error !== null && error.kind === "forbidden";
}

export interface ForbiddenNoticeProps {
  error: PresentedError | null;
}

export function ForbiddenNotice({ error }: ForbiddenNoticeProps) {
  if (!isForbiddenError(error)) return null;
  return <ErrorBanner error={error} />;
}
