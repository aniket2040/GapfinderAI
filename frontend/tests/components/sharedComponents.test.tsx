/**
 * Rendering and jest-axe tests for the restyled shared components (task 27.4): LevelBadge,
 * Citations, FieldError, PendingIndicator, ManualTopicForm, ErrorBanner and LineChart.
 * Checks the Level text labels, the plain-text rendering of server strings, the linked field
 * errors, the shared style hooks and the removal of obsolete inline styles.
 *
 * Validates: Requirements 17.2, 17.3, 17.7, 18.3, 19.6, 19.7, 19.10
 */
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import type { ScorePoint } from "@gapfinder/api-client";

import { Citations } from "../../src/components/Citations";
import { ErrorBanner } from "../../src/components/ErrorBanner";
import { FieldError, fieldErrorId, fieldErrorProps } from "../../src/components/FieldError";
import { LEVEL_LABELS, LevelBadge, levelLabel, normalizeLevel } from "../../src/components/LevelBadge";
import { LineChart, MIN_POINTS_NOTE } from "../../src/components/LineChart";
import { DUPLICATE_TOPIC_MESSAGE, ManualTopicForm } from "../../src/components/ManualTopicForm";
import { PendingIndicator, SLOW_CALL_MESSAGE } from "../../src/components/PendingIndicator";
import { presentError } from "../../src/errors/presentError";
import { addManual, emptyRegistry, type TopicRegistryState } from "../../src/stores/topicRegistry";

const MARKUP = '<img src=x onerror="alert(1)"> &amp; <b>bold</b>';
const TOPIC_ID = "11111111-1111-4111-8111-111111111111";

function expectNoInlineStyles(container: HTMLElement): void {
  expect(container.querySelectorAll("[style]")).toHaveLength(0);
}

describe("LevelBadge (Req 17.7)", () => {
  it.each([
    ["weak", "Weak"],
    ["medium", "Medium"],
    ["strong", "Strong"],
    ["insufficient_data", "Insufficient data"],
  ] as const)("shows the text label for %s", (level, label) => {
    render(<LevelBadge level={level} />);
    const badge = screen.getByText(label);
    expect(badge).toHaveAttribute("data-level", level);
    expect(badge).toHaveClass("badge", `badge--level-${level}`);
    expect(levelLabel(level)).toBe(label);
  });

  it.each([null, undefined, "", "expert", "WEAK", "<b>weak</b>"])("shows Insufficient data for %j", (level) => {
    expect(normalizeLevel(level)).toBe("insufficient_data");
    render(<LevelBadge level={level} />);
    expect(screen.getByText("Insufficient data")).toHaveAttribute("data-level", "insufficient_data");
  });

  it("uses exactly the four labels required by the requirements", () => {
    expect(Object.values(LEVEL_LABELS)).toEqual(["Weak", "Medium", "Strong", "Insufficient data"]);
  });

  it("carries no inline style and has no axe violations for every level", async () => {
    const { container } = render(
      <ul>
        {["weak", "medium", "strong", "insufficient_data"].map((level) => (
          <li key={level}>
            <LevelBadge level={level} />
          </li>
        ))}
      </ul>,
    );
    expectNoInlineStyles(container);
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe("Citations (Req 18.3)", () => {
  it("renders nothing for a missing or empty list", () => {
    const missing = render(<Citations citations={undefined} />);
    expect(missing.container).toBeEmptyDOMElement();
    missing.unmount();
    const empty = render(<Citations citations={[]} />);
    expect(empty.container).toBeEmptyDOMElement();
  });

  it("renders a labelled sources list with file names and snippets as text", () => {
    render(
      <Citations
        citations={[
          { document_id: "d1", chunk_index: 0, file_name: "notes.pdf", snippet: "Limits approach a value." },
          { document_id: "d2", chunk_index: 3, file_name: null, snippet: null },
        ]}
      />,
    );
    const group = screen.getByRole("group", { name: "Sources" });
    expect(group).toHaveClass("citations");
    expect(screen.queryByRole("region", { name: "Sources" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Sources" })).not.toBeInTheDocument();
    expect(screen.getByText("Sources")).toHaveClass("citations__title");
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
    expect(screen.getByText("notes.pdf")).toHaveClass("citations__file");
    expect(screen.getByText("Limits approach a value.")).toHaveClass("citations__snippet");
    expect(screen.getByText("Unknown source")).toBeInTheDocument();
    expect(screen.getAllByTestId("citation-snippet")).toHaveLength(1);
  });

  it("shows HTML in file names and snippets as literal characters", () => {
    const { container } = render(
      <Citations citations={[{ document_id: "d1", chunk_index: 0, file_name: MARKUP, snippet: MARKUP }]} />,
    );
    expect(container.querySelector("img, b, script")).toBeNull();
    expect(screen.getByTestId("citation-file").textContent).toBe(MARKUP);
    expect(screen.getByTestId("citation-snippet").textContent).toBe(MARKUP);
  });

  it("carries no inline style and has no axe violations", async () => {
    const { container } = render(
      <main>
        <h1>Answer</h1>
        <h2>Feedback</h2>
        <h3>Detail</h3>
        <Citations citations={[{ document_id: "d1", chunk_index: 0, file_name: "a.pdf", snippet: "text" }]} />
      </main>,
    );
    expectNoInlineStyles(container);
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe("FieldError (Req 17.3, 19.7)", () => {
  it("renders nothing without a message", () => {
    const { container, rerender } = render(<FieldError controlId="email" message={null} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<FieldError controlId="email" message="" />);
    expect(container).toBeEmptyDOMElement();
  });

  it("renders the message with the shared field error class and the linked id", () => {
    render(<FieldError controlId="email" message="Enter a valid email." />);
    const error = screen.getByText("Enter a valid email.");
    expect(error).toHaveClass("field__error");
    expect(error).toHaveAttribute("id", fieldErrorId("email"));
  });

  it("builds control attributes that keep an existing hint id", () => {
    expect(fieldErrorProps("email", null)).toEqual({});
    expect(fieldErrorProps("email", null, "hint")).toEqual({ "aria-describedby": "hint" });
    expect(fieldErrorProps("email", "Bad", "hint")).toEqual({
      "aria-invalid": true,
      "aria-describedby": "hint email-error",
    });
  });

  it("links the error to its control so the control is invalid and described by the error", () => {
    render(
      <div className="field">
        <label htmlFor="email" className="field__label">
          Email
        </label>
        <input id="email" className="input" {...fieldErrorProps("email", "Enter a valid email.")} />
        <FieldError controlId="email" message="Enter a valid email." />
      </div>,
    );
    const input = screen.getByRole("textbox", { name: "Email" });
    expect(input).toBeInvalid();
    expect(input).toHaveAccessibleDescription("Enter a valid email.");
  });

  it("shows markup in the message as literal text", () => {
    const { container } = render(<FieldError controlId="f" message={MARKUP} />);
    expect(container.querySelector("img, b")).toBeNull();
    expect(screen.getByTestId("field-error-f").textContent).toBe(MARKUP);
  });

  it("has no axe violations next to an invalid control", async () => {
    const { container } = render(
      <form aria-label="Sign in">
        <div className="field">
          <label htmlFor="pw" className="field__label">
            Password
          </label>
          <input id="pw" type="password" className="input" {...fieldErrorProps("pw", "Required.")} />
          <FieldError controlId="pw" message="Required." />
        </div>
      </form>,
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe("PendingIndicator (Req 5.1, 19.10, 19.11)", () => {
  it("shows a text label in a status region and hides the spinner from assistive technology", () => {
    const { container } = render(<PendingIndicator label="Uploading" />);
    expect(screen.getByRole("status")).toHaveClass("pending-indicator");
    expect(screen.getByText("Uploading…")).toHaveClass("pending-indicator__label");
    const spinner = container.querySelector("svg");
    expect(spinner).toHaveClass("pending-indicator__spinner");
    expect(spinner).toHaveAttribute("aria-hidden", "true");
    expect(spinner).toHaveAttribute("focusable", "false");
  });

  it("shows the slow-call text with its own class", () => {
    render(<PendingIndicator slowCall />);
    expect(screen.getByText(SLOW_CALL_MESSAGE)).toHaveClass("pending-indicator__slow");
  });

  it("states the loading state in text, with no motion required to understand it", () => {
    render(<PendingIndicator label="Generating quiz" slowCall />);
    expect(screen.getByRole("status")).toHaveTextContent(`Generating quiz…${SLOW_CALL_MESSAGE}`);
  });

  it("carries no inline style", () => {
    const { container } = render(<PendingIndicator slowCall />);
    expectNoInlineStyles(container);
  });
});

describe("ManualTopicForm (Req 7.2, 7.3, 17.3, 19.7)", () => {
  function Harness({ initial }: { initial?: TopicRegistryState }) {
    const [registry, setRegistry] = useState<TopicRegistryState>(initial ?? emptyRegistry());
    return <ManualTopicForm registry={registry} onRegistryChange={setRegistry} onCancel={() => undefined} />;
  }

  it("uses labels above the controls and the shared field, input and button classes", () => {
    const { container } = render(<Harness />);
    const idInput = screen.getByLabelText("Topic id");
    const nameInput = screen.getByLabelText("Display name (optional)");
    expect(idInput).toHaveClass("input");
    expect(nameInput).toHaveClass("input");
    expect(screen.getByText("Topic id")).toHaveClass("field__label");
    expect(screen.getByRole("button", { name: "Add topic" })).toHaveClass("btn", "btn--primary");
    expect(screen.getByRole("button", { name: "Cancel" })).toHaveClass("btn", "btn--quiet");
    expect(screen.getByRole("form", { name: "Add topic by id" })).toHaveClass("manual-topic-form");
    // The label comes before its control in reading order.
    const order = Array.from(container.querySelectorAll("label, input")).map((el) => el.tagName);
    expect(order).toEqual(["LABEL", "INPUT", "LABEL", "INPUT"]);
    expectNoInlineStyles(container);
  });

  it("marks an invalid id and links its error text", async () => {
    const user = userEvent.setup();
    const { container } = render(<Harness />);
    await user.type(screen.getByLabelText("Topic id"), "nope");
    await user.click(screen.getByRole("button", { name: "Add topic" }));

    const input = screen.getByLabelText("Topic id");
    expect(input).toBeInvalid();
    expect(input).toHaveAccessibleDescription(screen.getByTestId(`field-error-${input.id}`).textContent ?? "");
    expect(screen.getByTestId(`field-error-${input.id}`)).toHaveClass("field__error");
    expect(await axe(container)).toHaveNoViolations();
  });

  it("shows the duplicate message as a warning notice with a text label", async () => {
    const user = userEvent.setup();
    const added = addManual(emptyRegistry(), TOPIC_ID, "Algebra");
    if (!added.ok) throw new Error("fixture registry rejected the topic");
    const { container } = render(<Harness initial={added.value} />);
    await user.type(screen.getByLabelText("Topic id"), TOPIC_ID);
    await user.click(screen.getByRole("button", { name: "Add topic" }));

    const notice = screen.getByTestId("manual-topic-duplicate");
    expect(notice).toHaveClass("notice", "notice--warning");
    expect(notice).toHaveAttribute("role", "status");
    expect(notice).toHaveTextContent("Warning");
    expect(notice).toHaveTextContent(DUPLICATE_TOPIC_MESSAGE);
    expect(await axe(container)).toHaveNoViolations();
  });

  it("has no axe violations in its initial state", async () => {
    const { container } = render(<Harness />);
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe("ErrorBanner presentation (Req 4.1, 17.4, 19.8, 19.10)", () => {
  it("shows the error label as text inside the shared error notice and carries no inline style", () => {
    const error = presentError({ status: 0, message: "Failed to fetch", code: "NETWORK_ERROR" });
    const { container } = render(<ErrorBanner error={error} onRetry={vi.fn()} />);
    const banner = screen.getByTestId("error-banner");
    expect(banner).toHaveClass("notice", "notice--error", "error-banner");
    expect(screen.getByText("Error")).toHaveClass("notice__label");
    expect(screen.getByRole("button", { name: "Retry" })).toHaveClass("btn", "btn--secondary");
    expectNoInlineStyles(container);
  });
});

describe("LineChart (Req 14.6-14.8, 17.8)", () => {
  const POINTS: ScorePoint[] = [
    { attempt_id: "a1", at: "2024-01-01T10:00:00Z", score_pct: 40, answered: 5 },
    { attempt_id: "a2", at: "2024-01-08T10:00:00Z", score_pct: 65.5, answered: 5 },
    { attempt_id: "a3", at: "2024-01-15T10:00:00Z", score_pct: 80, answered: 5 },
  ];

  it("renders an image-role SVG named by title and description, plus the same data as text", () => {
    render(<LineChart points={POINTS} label="Overall score" referenceValue={70} />);
    // The SVG is labelled by its title and its description, so the summary is part of its name.
    const chart = screen.getByRole("img", { name: /Overall score.*3 attempts.*Latest score 80\.0%.*Target 70\.0%/ });
    expect(chart).toHaveClass("line-chart__svg");
    expect(screen.getByTestId("line-chart")).toHaveClass("line-chart");
    expect(screen.getByRole("list", { name: "Overall score scores by attempt" })).toHaveClass("line-chart__scores");
    expect(screen.getAllByRole("listitem")).toHaveLength(3);
    expect(screen.getAllByTestId("line-chart-point")).toHaveLength(3);
    expect(screen.getByTestId("line-chart-path")).toHaveClass("line-chart__line");
    expect(screen.getByTestId("line-chart-reference")).toHaveTextContent("Target 70.0%");
    expect(screen.queryByText(MIN_POINTS_NOTE)).not.toBeInTheDocument();
  });

  it("styles the chart through classes only and keeps computed geometry as attributes", () => {
    const { container } = render(<LineChart points={POINTS} label="Overall score" referenceValue={70} />);
    expectNoInlineStyles(container);
    for (const shape of Array.from(container.querySelectorAll("path, line, circle, text"))) {
      expect(shape.hasAttribute("stroke")).toBe(false);
      expect(shape.hasAttribute("fill")).toBe(false);
    }
    expect(screen.getByTestId("line-chart-path").getAttribute("d")).toMatch(/^M[\d. ]+(L[\d. ]+)+$/);
    expect(screen.getAllByTestId("line-chart-point")[0]).toHaveClass("line-chart__point");
    expect(container.querySelector(".line-chart__axis")).not.toBeNull();
    expect(container.querySelector(".line-chart__reference")).not.toBeNull();
  });

  it("orders attempts chronologically regardless of input order", () => {
    render(<LineChart points={[...POINTS].reverse()} label="Overall score" />);
    const items = screen.getAllByRole("listitem").map((item) => item.textContent ?? "");
    expect(items.map((text) => text.split(": ")[1])).toEqual(["40.0%", "65.5%", "80.0%"]);
  });

  it("shows the minimum-points note and no line for fewer than two points", () => {
    const { rerender } = render(<LineChart points={[]} label="Overall score" />);
    expect(screen.getByRole("note")).toHaveTextContent(MIN_POINTS_NOTE);
    expect(screen.getByText("Overall score: no attempts yet.", { selector: "p" })).toBeInTheDocument();
    expect(screen.queryAllByRole("listitem")).toHaveLength(0);

    rerender(<LineChart points={POINTS.slice(0, 1)} label="Overall score" />);
    expect(screen.getByRole("note")).toHaveTextContent(MIN_POINTS_NOTE);
    expect(screen.queryByTestId("line-chart-path")).not.toBeInTheDocument();
    expect(screen.getAllByTestId("line-chart-point")).toHaveLength(1);
  });

  it("omits the reference line when no reference value is given", () => {
    render(<LineChart points={POINTS} label="Overall score" />);
    expect(screen.queryByTestId("line-chart-reference")).not.toBeInTheDocument();
  });

  it("has no axe violations with data, with a reference line and when empty", async () => {
    for (const props of [
      { points: POINTS, referenceValue: 70 },
      { points: POINTS },
      { points: POINTS.slice(0, 1) },
      { points: [] as ScorePoint[] },
    ]) {
      const { container, unmount } = render(
        <main>
          <h1>Trend</h1>
          <LineChart label="Overall score" {...props} />
        </main>,
      );
      expect(await axe(container)).toHaveNoViolations();
      unmount();
    }
  });
});
