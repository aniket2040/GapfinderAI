/**
 * Shared request plumbing of the Gap_Report_View (Req 10.11-10.13).
 *
 * `useGapRequest` wraps `useRequest` and remembers the domain `code` of the failure, because
 * `PresentedError` does not carry it. `GapRequestFailure` renders the failure:
 *  - `TOPICS_NOT_FOUND`: states that one or more selected topics do not exist and offers a
 *    control that clears the topic selection of the Filter_Panel (Req 10.12);
 *  - `GAP_ANALYSIS_UNAVAILABLE`: states that gap analysis is temporarily unavailable and shows
 *    a retry control that repeats the request with the same parameters (Req 10.13);
 *  - anything else goes through the Error_Presenter (`ErrorBanner`).
 *
 * These codes never reach the generic table, so a 404 `TOPICS_NOT_FOUND` does not open the
 * "not found" screen.
 */
import { useState } from "react";

import { buttonClassName } from "../../components/Button";
import { ErrorBanner } from "../../components/ErrorBanner";
import { Notice } from "../../components/Notice";
import { errorCode } from "../../logic/gaps/gapReport";
import { useRequest, type UseRequestOptions, type UseRequestResult } from "../../requests/useRequest";

export const TOPICS_NOT_FOUND_MESSAGE = "One or more selected topics do not exist for your account.";
export const GAP_ANALYSIS_UNAVAILABLE_MESSAGE = "Gap analysis is temporarily unavailable.";

export type GapRequestResult<T> = UseRequestResult<T> & {
  /** Domain code of the current error, `undefined` when there is no error or no code. */
  code: string | undefined;
};

export function useGapRequest<T>(
  key: string,
  fn: (signal: AbortSignal) => Promise<T>,
  opts?: UseRequestOptions,
): GapRequestResult<T> {
  const [failureCode, setFailureCode] = useState<string | undefined>(undefined);
  const request = useRequest<T>(
    key,
    async (signal) => {
      setFailureCode(undefined);
      try {
        return await fn(signal);
      } catch (err) {
        // An abandoned run (filters changed, screen left) must not overwrite the code of a newer run.
        if (!signal.aborted) setFailureCode(errorCode(err));
        throw err;
      }
    },
    opts,
  );
  return { ...request, code: request.error === null ? undefined : failureCode };
}

export interface GapRequestFailureProps {
  request: Pick<GapRequestResult<unknown>, "error" | "code" | "pending" | "retryDisabled" | "retry">;
  /** Clears the topic selection of the Filter_Panel. */
  onClearTopics: () => void;
  testIdPrefix: string;
}

export function GapRequestFailure({ request, onClearTopics, testIdPrefix }: GapRequestFailureProps) {
  const { error, code, pending, retryDisabled, retry } = request;
  if (error === null) return null;

  if (code === "TOPICS_NOT_FOUND") {
    return (
      <Notice variant="warning" role="alert" data-testid={`${testIdPrefix}-topics-not-found`} className="gap-request-failure">
        <p>{TOPICS_NOT_FOUND_MESSAGE}</p>
        <button type="button" className={buttonClassName({ variant: "secondary" })} onClick={onClearTopics}>
          Clear topic selection
        </button>
      </Notice>
    );
  }

  if (code === "GAP_ANALYSIS_UNAVAILABLE") {
    return (
      <Notice variant="error" role="alert" data-testid={`${testIdPrefix}-unavailable`} className="gap-request-failure">
        <p>{GAP_ANALYSIS_UNAVAILABLE_MESSAGE}</p>
        <button
          type="button"
          className={buttonClassName({ variant: "secondary" })}
          onClick={() => void retry()}
          disabled={pending || retryDisabled}
        >
          Retry
        </button>
      </Notice>
    );
  }

  return <ErrorBanner error={error} onRetry={() => void retry()} retryDisabled={pending} />;
}
