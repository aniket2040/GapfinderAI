/**
 * The two singleton live regions, mounted once in `App` (Req 17.4, 17.5):
 * assertive for error messages, polite for Slow_Call completion messages.
 * Messages are plain text children, so server-provided text is never parsed as HTML.
 */
import { useEffect, type CSSProperties } from "react";

import { registerRegion, useAnnouncerState } from "./announcer";

/** Visually hidden but still read by screen readers. */
const visuallyHidden: CSSProperties = {
  position: "absolute",
  width: "1px",
  height: "1px",
  margin: "-1px",
  padding: 0,
  overflow: "hidden",
  clip: "rect(0 0 0 0)",
  whiteSpace: "nowrap",
  border: 0,
};

export function LiveRegion() {
  const { assertive, polite } = useAnnouncerState();

  useEffect(() => registerRegion(), []);

  return (
    <>
      <div
        data-testid="live-region-assertive"
        role="alert"
        aria-live="assertive"
        aria-atomic="true"
        style={visuallyHidden}
      >
        {assertive ? <div key={assertive.id}>{assertive.text}</div> : null}
      </div>
      <div
        data-testid="live-region-polite"
        role="status"
        aria-live="polite"
        aria-atomic="true"
        style={visuallyHidden}
      >
        {polite ? <div key={polite.id}>{polite.text}</div> : null}
      </div>
    </>
  );
}
