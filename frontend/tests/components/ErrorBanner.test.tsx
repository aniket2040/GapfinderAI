/**
 * Unit and accessibility tests for ErrorBanner (and the LiveRegion it announces through).
 * Covers the 429 countdown (fake timers), 503, status 0, the 422 unmatched list and axe scans.
 *
 * Validates: Requirements 4.3, 4.4, 4.5, 4.6, 17.3, 17.4
 */
import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ErrorBanner } from "../../src/components/ErrorBanner";
import { LiveRegion } from "../../src/components/LiveRegion";
import { resetAnnouncer } from "../../src/components/LiveRegion/announcer";
import { MSG_NETWORK, MSG_SERVICE_UNAVAILABLE } from "../../src/errors/errorMessages";
import { presentError, type PresentedError } from "../../src/errors/presentError";

function rateLimit(seconds: number): PresentedError {
  return presentError({ status: 429, message: "Rate limited", code: "RATE_LIMITED", retryAfterSeconds: seconds });
}

function serviceUnavailable(retryAfterSeconds?: number): PresentedError {
  return presentError({ status: 503, message: "Unavailable", retryAfterSeconds });
}

function networkDown(): PresentedError {
  return presentError({ status: 0, message: "Failed to fetch", code: "NETWORK_ERROR" });
}

function tick(ms: number): void {
  act(() => {
    vi.advanceTimersByTime(ms);
  });
}

afterEach(() => {
  // Mounted components still subscribe to the announcer here, so reset inside act.
  act(() => {
    resetAnnouncer();
  });
});

describe("ErrorBanner: 429 countdown", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it("shows the countdown, decrements once per second and removes the message at 0", () => {
    const onCountdownEnd = vi.fn();
    render(<ErrorBanner error={rateLimit(3)} onCountdownEnd={onCountdownEnd} />);

    expect(screen.getByText("Too many requests. Try again in 3 seconds.")).toBeInTheDocument();
    expect(onCountdownEnd).not.toHaveBeenCalled();

    tick(1000);
    expect(screen.getByText("Too many requests. Try again in 2 seconds.")).toBeInTheDocument();

    tick(1000);
    expect(screen.getByText("Too many requests. Try again in 1 seconds.")).toBeInTheDocument();
    expect(onCountdownEnd).not.toHaveBeenCalled();

    tick(1000);
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
    expect(screen.queryByText(/Too many requests/)).not.toBeInTheDocument();
    expect(onCountdownEnd).toHaveBeenCalledTimes(1);

    tick(5000);
    expect(onCountdownEnd).toHaveBeenCalledTimes(1);
  });

  it("offers no retry control for a 429", () => {
    render(<ErrorBanner error={rateLimit(10)} onRetry={vi.fn()} />);
    expect(screen.queryByRole("button", { name: /retry/i })).not.toBeInTheDocument();
  });

  it("uses the default of 60 seconds when the error carries no wait value", () => {
    render(<ErrorBanner error={presentError({ status: 429, message: "Slow down" })} />);
    expect(screen.getByText("Too many requests. Try again in 60 seconds.")).toBeInTheDocument();
  });

  it("restarts the countdown for a new 429 error", () => {
    const { rerender } = render(<ErrorBanner error={rateLimit(5)} />);
    tick(2000);
    expect(screen.getByText("Too many requests. Try again in 3 seconds.")).toBeInTheDocument();

    rerender(<ErrorBanner error={rateLimit(8)} />);
    expect(screen.getByText("Too many requests. Try again in 8 seconds.")).toBeInTheDocument();
  });
});

describe("ErrorBanner: 503", () => {
  it("shows the service-unavailable message with an enabled Retry that calls onRetry", async () => {
    const onRetry = vi.fn();
    const user = userEvent.setup();
    render(<ErrorBanner error={serviceUnavailable()} onRetry={onRetry} />);

    expect(screen.getByText(MSG_SERVICE_UNAVAILABLE)).toBeInTheDocument();
    const retry = screen.getByRole("button", { name: "Retry" });
    expect(retry).toBeEnabled();
    await user.click(retry);
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it("disables Retry from outside while a retry is pending", () => {
    render(<ErrorBanner error={serviceUnavailable()} onRetry={vi.fn()} retryDisabled />);
    expect(screen.getByRole("button", { name: "Retry" })).toBeDisabled();
  });

  it("shows no Retry control when no onRetry is given", () => {
    render(<ErrorBanner error={serviceUnavailable()} />);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  describe("with Retry-After (fake timers)", () => {
    beforeEach(() => {
      vi.useFakeTimers();
    });
    afterEach(() => {
      vi.useRealTimers();
    });

    it("keeps Retry disabled with a countdown label until the wait is over", () => {
      const onRetry = vi.fn();
      render(<ErrorBanner error={serviceUnavailable(3)} onRetry={onRetry} />);

      const waiting = screen.getByRole("button", { name: "Retry (available in 3 s)" });
      expect(waiting).toBeDisabled();

      tick(2000);
      expect(screen.getByRole("button", { name: "Retry (available in 1 s)" })).toBeDisabled();

      tick(1000);
      const ready = screen.getByRole("button", { name: "Retry" });
      expect(ready).toBeEnabled();
      // The 503 message stays visible after the wait.
      expect(screen.getByText(MSG_SERVICE_UNAVAILABLE)).toBeInTheDocument();
    });
  });
});

describe("ErrorBanner: status 0", () => {
  it("shows the cannot-reach-server message with a working Retry", async () => {
    const onRetry = vi.fn();
    const user = userEvent.setup();
    render(<ErrorBanner error={networkDown()} onRetry={onRetry} />);

    expect(screen.getByTestId("error-banner")).toHaveAttribute("data-kind", "network");
    expect(screen.getByText(MSG_NETWORK)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });
});

describe("ErrorBanner: other states", () => {
  it("renders nothing for a null error", () => {
    const { container } = render(<ErrorBanner error={null} />);
    expect(container).toBeEmptyDOMElement();
  });

  it("lists 422 messages that match no field", () => {
    const error = presentError(
      { status: 422, message: "Unprocessable", fieldErrors: { "body.unknown": ["Unknown thing is wrong"] } },
      { knownFields: ["title"] },
    );
    render(<ErrorBanner error={error} />);
    const list = screen.getByTestId("error-banner-messages");
    expect(list).toHaveTextContent("Unknown thing is wrong");
  });
});

describe("ErrorBanner: announcement (Req 17.4)", () => {
  it("is itself an alert region when no LiveRegion is mounted", () => {
    render(<ErrorBanner error={networkDown()} />);
    expect(screen.getByRole("alert")).toHaveTextContent(MSG_NETWORK);
  });

  it("sends the text to the assertive live region when one is mounted", async () => {
    render(
      <>
        <LiveRegion />
        <ErrorBanner error={networkDown()} />
      </>,
    );
    const assertive = screen.getByTestId("live-region-assertive");
    expect(assertive).toHaveAttribute("aria-live", "assertive");
    expect(await screen.findByText(MSG_NETWORK, { selector: "[data-testid='live-region-assertive'] *" })).toBeInTheDocument();
    // The banner is no longer a second alert region.
    expect(screen.getByTestId("error-banner")).not.toHaveAttribute("role");
  });

  it("announces a countdown error once, not on every tick", () => {
    vi.useFakeTimers();
    try {
      render(
        <>
          <LiveRegion />
          <ErrorBanner error={rateLimit(5)} />
        </>,
      );
      const assertive = screen.getByTestId("live-region-assertive");
      const first = assertive.innerHTML;
      expect(first).toContain("Too many requests. Try again in 5 seconds.");
      tick(3000);
      expect(assertive.innerHTML).toBe(first);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("ErrorBanner: axe scans (Req 17.3, 17.4)", () => {
  it("has no violations for the 429, 503, status 0 and 422 variants", async () => {
    const variants: PresentedError[] = [
      rateLimit(30),
      serviceUnavailable(),
      networkDown(),
      presentError({ status: 422, message: "x", fieldErrors: { "body.nope": ["Bad value"] } }, { knownFields: [] }),
    ];
    for (const error of variants) {
      const { container, unmount } = render(<ErrorBanner error={error} onRetry={vi.fn()} />);
      expect(await axe(container)).toHaveNoViolations();
      unmount();
    }
  });

  it("has no violations together with the live regions", async () => {
    const { container } = render(
      <main>
        <LiveRegion />
        <ErrorBanner error={networkDown()} onRetry={vi.fn()} />
      </main>,
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});
