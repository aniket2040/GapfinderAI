/**
 * Pending_Indicator (Req 5.1, 5.2). Render it while a request is in progress; it is
 * a `role="status"` node, so screen readers also learn that work is running.
 * For a Slow_Call, pass `slowCall` to show the "can take up to a minute" message
 * next to the indicator.
 */
export const SLOW_CALL_MESSAGE = "This can take up to a minute.";

export interface PendingIndicatorProps {
  /** Short description of what is running. Defaults to "Loading". */
  label?: string;
  /** True for a Slow_Call: shows the slow-call message (Req 5.2). */
  slowCall?: boolean;
  /** Overrides the default slow-call message. */
  slowCallMessage?: string;
}

export function PendingIndicator({ label = "Loading", slowCall = false, slowCallMessage }: PendingIndicatorProps) {
  return (
    <div role="status" data-testid="pending-indicator" style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
      <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true" focusable="false">
        <circle cx="10" cy="10" r="8" fill="none" stroke="#595959" strokeWidth="2" strokeDasharray="35 15">
          <animateTransform
            attributeName="transform"
            type="rotate"
            from="0 10 10"
            to="360 10 10"
            dur="1s"
            repeatCount="indefinite"
          />
        </circle>
      </svg>
      <span>{label}…</span>
      {slowCall ? <span data-testid="slow-call-message">{slowCallMessage ?? SLOW_CALL_MESSAGE}</span> : null}
    </div>
  );
}
