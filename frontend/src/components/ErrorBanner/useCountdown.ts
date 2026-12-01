/**
 * Countdown in whole seconds for 429 and 503 responses (Req 4.4, 4.5).
 *
 * Returns `null` when `seconds` is `null`. Otherwise returns the remaining whole
 * seconds, updated at least once per second, down to 0. The countdown restarts when
 * `seconds` or `resetKey` changes (pass the `PresentedError` object as `resetKey`).
 * The end time is fixed when the countdown starts, so timer throttling cannot make it drift.
 */
import { useEffect, useState } from "react";

interface CountdownState {
  seconds: number | null;
  resetKey: unknown;
  remaining: number | null;
}

const TICK_MS = 250;

export function useCountdown(seconds: number | null, resetKey: unknown): number | null {
  const [state, setState] = useState<CountdownState>({ seconds, resetKey, remaining: seconds });

  useEffect(() => {
    if (seconds === null) {
      setState({ seconds, resetKey, remaining: null });
      return undefined;
    }
    const deadline = Date.now() + seconds * 1000;
    setState({ seconds, resetKey, remaining: seconds });
    const timer = setInterval(() => {
      const remaining = Math.max(0, Math.ceil((deadline - Date.now()) / 1000));
      setState((prev) => (prev.remaining === remaining ? prev : { seconds, resetKey, remaining }));
      if (remaining === 0) clearInterval(timer);
    }, TICK_MS);
    return () => clearInterval(timer);
  }, [seconds, resetKey]);

  // Until the effect restarts the countdown for a new error, show the new starting value.
  return state.seconds === seconds && state.resetKey === resetKey ? state.remaining : seconds;
}
