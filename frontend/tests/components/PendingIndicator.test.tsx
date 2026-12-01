/**
 * Unit and accessibility tests for PendingIndicator and its 200 ms budget when driven by
 * `useRequest`.
 *
 * Validates: Requirements 5.1, 5.2, 17.3
 */
import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PendingIndicator, SLOW_CALL_MESSAGE } from "../../src/components/PendingIndicator";
import { useRequest } from "../../src/requests/useRequest";

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

let keyCounter = 0;
function uniqueKey(): string {
  keyCounter += 1;
  return `pending-indicator-test-${keyCounter}`;
}

function Harness({ requestKey, fn, slowCall }: { requestKey: string; fn: () => Promise<string>; slowCall: boolean }) {
  const request = useRequest<string>(requestKey, fn, { slowCall });
  return (
    <div>
      <button type="button" onClick={() => void request.run()}>
        Send
      </button>
      {request.pending ? (
        <PendingIndicator label="Sending" slowCall={request.slowCallMessage !== null} />
      ) : null}
      {request.data !== null ? <p>Result: {request.data}</p> : null}
    </div>
  );
}

describe("PendingIndicator", () => {
  it("renders a status region with the default label", () => {
    render(<PendingIndicator />);
    const indicator = screen.getByRole("status");
    expect(indicator).toHaveTextContent("Loading…");
    expect(screen.queryByTestId("slow-call-message")).not.toBeInTheDocument();
  });

  it("uses the given label", () => {
    render(<PendingIndicator label="Generating quiz" />);
    expect(screen.getByRole("status")).toHaveTextContent("Generating quiz…");
  });

  it("shows the default slow-call message next to the indicator for a Slow_Call", () => {
    render(<PendingIndicator slowCall />);
    expect(screen.getByTestId("slow-call-message")).toHaveTextContent(SLOW_CALL_MESSAGE);
    expect(SLOW_CALL_MESSAGE).toMatch(/up to a minute/);
  });

  it("shows a custom slow-call message", () => {
    render(<PendingIndicator slowCall slowCallMessage="Hang on." />);
    expect(screen.getByTestId("slow-call-message")).toHaveTextContent("Hang on.");
  });

  it("has no axe violations in plain and slow-call form", async () => {
    const plain = render(<PendingIndicator label="Loading topics" />);
    expect(await axe(plain.container)).toHaveNoViolations();
    plain.unmount();

    const slow = render(<PendingIndicator label="Generating quiz" slowCall />);
    expect(await axe(slow.container)).toHaveNoViolations();
  });
});

describe("Pending_Indicator 200 ms budget (Req 5.1)", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("is visible within 200 ms of sending a request and gone after it succeeds", async () => {
    const user = userEvent.setup();
    const pending = deferred<string>();
    render(<Harness requestKey={uniqueKey()} fn={() => pending.promise} slowCall={false} />);
    expect(screen.queryByRole("status")).not.toBeInTheDocument();

    const start = performance.now();
    await user.click(screen.getByRole("button", { name: "Send" }));
    const indicator = screen.getByRole("status");
    const elapsed = performance.now() - start;

    expect(indicator).toHaveTextContent("Sending…");
    expect(elapsed).toBeLessThan(200);

    await act(async () => {
      pending.resolve("done");
      await pending.promise;
    });
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(screen.getByText("Result: done")).toBeInTheDocument();
  });

  it("appears on the same tick as the send, before any timer fires", () => {
    vi.useFakeTimers();
    const pending = deferred<string>();
    render(<Harness requestKey={uniqueKey()} fn={() => pending.promise} slowCall={false} />);

    const sentAt = Date.now();
    act(() => {
      screen.getByRole("button", { name: "Send" }).click();
    });
    // No timer was advanced: the indicator is already rendered at 0 ms.
    expect(screen.getByRole("status")).toBeInTheDocument();
    expect(Date.now() - sentAt).toBeLessThan(200);
  });

  it("stays visible while the request is pending", () => {
    vi.useFakeTimers();
    const pending = deferred<string>();
    render(<Harness requestKey={uniqueKey()} fn={() => pending.promise} slowCall={false} />);
    act(() => {
      screen.getByRole("button", { name: "Send" }).click();
    });

    act(() => {
      vi.advanceTimersByTime(30_000);
    });
    expect(screen.getByRole("status")).toBeInTheDocument();
  });

  it("shows the Slow_Call message with the indicator immediately for a slow call (Req 5.2)", () => {
    vi.useFakeTimers();
    const pending = deferred<string>();
    render(<Harness requestKey={uniqueKey()} fn={() => pending.promise} slowCall />);
    act(() => {
      screen.getByRole("button", { name: "Send" }).click();
    });

    expect(screen.getByRole("status")).toBeInTheDocument();
    expect(screen.getByTestId("slow-call-message")).toHaveTextContent(/up to a minute/);

    act(() => {
      vi.advanceTimersByTime(60_000);
    });
    expect(screen.getByTestId("slow-call-message")).toBeInTheDocument();
  });
});
