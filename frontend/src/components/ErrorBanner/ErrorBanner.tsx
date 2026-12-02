/**
 * Renders a `PresentedError` (Req 4.2-4.6, 17.4).
 *
 * - 429 (`rateLimit`): shows "Too many requests. Try again in N seconds." with N counting
 *   down once per second. At 0 the message is removed and `onCountdownEnd` is called so the
 *   caller can re-enable the control that sent the request (Req 4.4).
 * - 503 (`serviceUnavailable`), status 0 and Slow_Call timeouts (`network`): show the message
 *   with a retry control when `onRetry` is given. The 503 retry control stays disabled for
 *   `retryAfterSeconds` seconds when the error carries that value (Req 4.5).
 * - 422 (`field`): lists the messages that match no form field above the form (Req 4.2).
 *   Messages next to fields are rendered by `FieldError`.
 *
 * Announcement (Req 17.4): when a `LiveRegion` is mounted, the error text is sent to its
 * assertive region. Otherwise the banner itself is a `role="alert"` region. Either way the
 * text is announced as soon as it appears, well within 1 second.
 */
import { useEffect, useRef } from "react";

import { rateLimitMessage } from "../../errors/errorMessages";
import type { PresentedError } from "../../errors/presentError";
import { buttonClassName } from "../Button";
import { announceAssertive, useAnnouncerState } from "../LiveRegion/announcer";
import { NOTICE_LABELS } from "../Notice";
import { useCountdown } from "./useCountdown";

export interface ErrorBannerProps {
  error: PresentedError | null;
  /** Re-sends the failed request with the same input values. */
  onRetry?: () => void;
  /** Disables the retry control from outside, for example while the retry is pending. */
  retryDisabled?: boolean;
  /** Called once when a 429 countdown reaches 0. */
  onCountdownEnd?: () => void;
}

export function ErrorBanner({ error, onRetry, retryDisabled = false, onCountdownEnd }: ErrorBannerProps) {
  const { regionMounted } = useAnnouncerState();

  const countsDown = error !== null && (error.kind === "rateLimit" || error.kind === "serviceUnavailable");
  const remaining = useCountdown(countsDown ? error.retryAfterSeconds : null, error);

  // Announce each new error once, not on every countdown tick.
  const announcedFor = useRef<{ error: PresentedError; viaRegion: boolean } | null>(null);
  useEffect(() => {
    if (error === null) {
      announcedFor.current = null;
      return;
    }
    const last = announcedFor.current;
    if (last && last.error === error && last.viaRegion === regionMounted) return;
    announcedFor.current = { error, viaRegion: regionMounted };
    if (regionMounted) announceAssertive([error.message, ...error.unmatchedMessages].join(" "));
  }, [error, regionMounted]);

  const ended = error?.kind === "rateLimit" && remaining === 0;
  const endNotified = useRef<PresentedError | null>(null);
  useEffect(() => {
    if (error && ended && endNotified.current !== error) {
      endNotified.current = error;
      onCountdownEnd?.();
    }
  }, [error, ended, onCountdownEnd]);

  if (error === null || ended) return null;

  const message =
    error.kind === "rateLimit" && remaining !== null ? rateLimitMessage(remaining) : error.message;
  const showRetry = onRetry !== undefined && (error.kind === "serviceUnavailable" || error.kind === "network");
  const waiting = error.kind === "serviceUnavailable" && remaining !== null && remaining > 0;

  return (
    <div
      data-testid="error-banner"
      data-kind={error.kind}
      role={regionMounted ? undefined : "alert"}
      className="notice notice--error error-banner"
    >
      <span className="notice__label">{NOTICE_LABELS.error}</span>
      <p className="error-banner__message">{message}</p>
      {error.unmatchedMessages.length > 0 ? (
        <ul data-testid="error-banner-messages" className="error-banner__list">
          {error.unmatchedMessages.map((text, index) => (
            <li key={index}>{text}</li>
          ))}
        </ul>
      ) : null}
      {showRetry ? (
        <div className="action-cluster">
          <button
            type="button"
            className={buttonClassName({ variant: "secondary" })}
            onClick={onRetry}
            disabled={retryDisabled || waiting}
          >
            {waiting ? `Retry (available in ${remaining} s)` : "Retry"}
          </button>
        </div>
      ) : null}
    </div>
  );
}
