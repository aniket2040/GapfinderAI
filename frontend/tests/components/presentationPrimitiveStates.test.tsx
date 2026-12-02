/**
 * State-matrix tests for the reusable presentation primitives (task 27.4): every variant, size
 * and optional part of Button, PageHeader, Card, MetricCard, SectionCard, Notice, EmptyState,
 * StatusBadge, ProgressSteps and Skeleton is rendered and scanned with jest-axe. Keyboard tests
 * check that the controls are reachable and operable, which is what the global `:focus-visible`
 * rule (checked in visualSystemStyles.test.ts) styles.
 *
 * Validates: Requirements 17.1, 17.2, 17.9, 18.3, 19.6, 19.8, 19.10
 */
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { createRef } from "react";
import { Link, MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";

import {
  Button,
  buttonClassName,
  type ButtonSize,
  type ButtonVariant,
} from "../../src/components/Button";
import { Card, MetricCard, SectionCard, type HeadingLevel } from "../../src/components/Card";
import { EmptyState } from "../../src/components/EmptyState";
import { NOTICE_LABELS, Notice, type NoticeVariant } from "../../src/components/Notice";
import { PageHeader } from "../../src/components/PageHeader";
import {
  ProgressSteps,
  STUDY_JOURNEY_STEPS,
  type ProgressStep,
} from "../../src/components/ProgressSteps";
import { Skeleton, type SkeletonVariant } from "../../src/components/Skeleton";
import {
  STATUS_LABELS,
  StatusBadge,
  normalizeStatus,
  type StatusKey,
} from "../../src/components/StatusBadge";
import { cx } from "../../src/components/classNames";

const MARKUP = '<img src=x onerror="alert(1)"> &amp; <b>bold</b>';
const VARIANTS: ButtonVariant[] = ["primary", "secondary", "quiet", "destructive"];
const SIZES: ButtonSize[] = ["default", "compact"];
const NOTICE_VARIANTS: NoticeVariant[] = ["neutral", "success", "warning", "error"];
const STATUS_KEYS: StatusKey[] = ["processing", "completed", "failed", "unavailable"];

describe("cx", () => {
  it("joins truthy parts and skips falsy ones", () => {
    expect(cx("a", false, null, undefined, "", "b")).toBe("a b");
    expect(cx()).toBe("");
  });
});

describe("Button", () => {
  it.each(VARIANTS.flatMap((variant) => SIZES.map((size) => [variant, size] as const)))(
    "builds the %s / %s classes",
    (variant, size) => {
      const className = buttonClassName({ variant, size });
      expect(className.split(" ")).toContain("btn");
      expect(className.split(" ")).toContain(`btn--${variant}`);
      // Only the compact size drops out of the default 44px target class set (Req 19.6).
      expect(className.includes("btn--compact")).toBe(size === "compact");
      expect(className.includes("btn--block")).toBe(false);
    },
  );

  it("defaults to the primary variant and appends a custom class last", () => {
    expect(buttonClassName()).toBe("btn btn--primary");
    expect(buttonClassName({ block: true, className: "extra" })).toBe("btn btn--primary btn--block extra");
  });

  it("renders every variant as a named button that defaults to type=button", () => {
    render(
      <div>
        {VARIANTS.map((variant) => (
          <Button key={variant} variant={variant}>
            {`Action ${variant}`}
          </Button>
        ))}
      </div>,
    );
    for (const variant of VARIANTS) {
      const button = screen.getByRole("button", { name: `Action ${variant}` });
      expect(button).toHaveClass("btn", `btn--${variant}`);
      expect(button).toHaveAttribute("type", "button");
    }
  });

  it("passes type=submit, ref, disabled and extra attributes to the button", () => {
    const ref = createRef<HTMLButtonElement>();
    render(
      <Button ref={ref} type="submit" block size="compact" disabled aria-describedby="hint" className="extra">
        Save
      </Button>,
    );
    const button = screen.getByRole("button", { name: "Save" });
    expect(ref.current).toBe(button);
    expect(button).toHaveAttribute("type", "submit");
    expect(button).toBeDisabled();
    expect(button).toHaveAttribute("aria-describedby", "hint");
    expect(button).toHaveClass("btn", "btn--primary", "btn--compact", "btn--block", "extra");
  });

  it("is reachable with Tab, operable with Enter and Space, and skipped when disabled", async () => {
    const user = userEvent.setup();
    const onFirst = vi.fn();
    const onThird = vi.fn();
    render(
      <div>
        <Button onClick={onFirst}>First</Button>
        <Button disabled>Second</Button>
        <Button variant="destructive" onClick={onThird}>
          Third
        </Button>
      </div>,
    );

    await user.tab();
    expect(screen.getByRole("button", { name: "First" })).toHaveFocus();
    await user.keyboard("{Enter}");
    await user.keyboard(" ");
    expect(onFirst).toHaveBeenCalledTimes(2);

    await user.tab();
    expect(screen.getByRole("button", { name: "Third" })).toHaveFocus();
    await user.keyboard("{Enter}");
    expect(onThird).toHaveBeenCalledTimes(1);

    await user.tab({ shift: true });
    expect(screen.getByRole("button", { name: "First" })).toHaveFocus();
  });

  it("styles a router Link like a button and keeps it keyboard reachable", async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter>
        {VARIANTS.map((variant) => (
          <Link key={variant} to={`/${variant}`} className={buttonClassName({ variant })}>
            {`Go ${variant}`}
          </Link>
        ))}
      </MemoryRouter>,
    );
    await user.tab();
    expect(screen.getByRole("link", { name: "Go primary" })).toHaveFocus();
    await user.tab();
    expect(screen.getByRole("link", { name: "Go secondary" })).toHaveFocus();
    expect(screen.getByRole("link", { name: "Go destructive" })).toHaveClass("btn", "btn--destructive");
  });

  it("has no axe violations for every variant, size, block and disabled state", async () => {
    const { container } = render(
      <MemoryRouter>
        <main>
          <h1>Buttons</h1>
          {VARIANTS.flatMap((variant) =>
            SIZES.map((size) => (
              <Button key={`${variant}-${size}`} variant={variant} size={size}>
                {`${variant} ${size}`}
              </Button>
            )),
          )}
          <Button block>Block</Button>
          <Button disabled>Disabled</Button>
          <Link to="/x" className={buttonClassName({ variant: "secondary" })}>
            Link button
          </Link>
        </main>
      </MemoryRouter>,
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe("PageHeader", () => {
  it("renders only the h1 when no optional part is given", () => {
    const { container } = render(<PageHeader title="Dashboard" />);
    expect(screen.getByRole("heading", { level: 1, name: "Dashboard" })).toBeInTheDocument();
    expect(container.querySelector(".page-header__eyebrow")).toBeNull();
    expect(container.querySelector(".page-header__description")).toBeNull();
    expect(container.querySelector(".page-header__actions")).toBeNull();
  });

  it("renders eyebrow, description and actions when given", () => {
    render(
      <PageHeader
        eyebrow="Materials"
        title="Upload material"
        description="Add a file."
        actions={<Button>Upload</Button>}
      />,
    );
    expect(screen.getByText("Materials")).toHaveClass("page-header__eyebrow");
    expect(screen.getByText("Add a file.")).toHaveClass("page-header__description");
    expect(screen.getByRole("button", { name: "Upload" }).parentElement).toHaveClass(
      "action-cluster",
      "page-header__actions",
    );
  });

  it("forwards title props for focus management and merges the class name", () => {
    render(<PageHeader title="Gaps" titleProps={{ id: "main-heading", tabIndex: -1, className: "extra" }} />);
    const heading = screen.getByRole("heading", { level: 1, name: "Gaps" });
    expect(heading).toHaveAttribute("id", "main-heading");
    expect(heading).toHaveAttribute("tabindex", "-1");
    expect(heading).toHaveClass("page-header__title", "extra");
    heading.focus();
    expect(heading).toHaveFocus();
  });

  it("has no axe violations in minimal and full form", async () => {
    const minimal = render(
      <main>
        <PageHeader title="Minimal" />
      </main>,
    );
    expect(await axe(minimal.container)).toHaveNoViolations();
    minimal.unmount();

    const full = render(
      <main>
        <PageHeader eyebrow="Eyebrow" title="Full" description="Described." actions={<Button>Act</Button>} />
      </main>,
    );
    expect(await axe(full.container)).toHaveNoViolations();
  });
});

describe("Card, MetricCard and SectionCard", () => {
  it.each(["div", "section", "article", "figure"] as const)("renders Card as %s with flush and custom classes", (tag) => {
    const { container } = render(
      <Card as={tag} flush className="extra" data-testid="card">
        Body
      </Card>,
    );
    const card = screen.getByTestId("card");
    expect(card.tagName.toLowerCase()).toBe(tag);
    expect(card).toHaveClass("card", "card--flush", "extra");
    expect(container).toHaveTextContent("Body");
  });

  it("renders Card as a list item and without the flush class by default", () => {
    render(
      <ul>
        <Card as="li" data-testid="card">
          Item
        </Card>
      </ul>,
    );
    expect(screen.getByTestId("card").tagName).toBe("LI");
    expect(screen.getByTestId("card")).not.toHaveClass("card--flush");
  });

  it("renders MetricCard with and without a hint", () => {
    const { rerender, container } = render(<MetricCard label="Quizzes" value="4" hint="Last 30 days" />);
    expect(screen.getByText("Quizzes")).toHaveClass("metric-card__label");
    expect(screen.getByText("4")).toHaveClass("metric-card__value");
    expect(screen.getByText("Last 30 days")).toHaveClass("metric-card__hint");
    expect(container.firstElementChild).toHaveClass("card", "metric-card");

    rerender(<MetricCard label="Quizzes" value={0} />);
    expect(screen.getByText("0")).toHaveClass("metric-card__value");
    expect(container.querySelector(".metric-card__hint")).toBeNull();
  });

  it.each([2, 3, 4, 5, 6] as HeadingLevel[])("renders SectionCard with a level %i heading", (level) => {
    render(
      <SectionCard title="History" headingLevel={level} headingId="history">
        Content
      </SectionCard>,
    );
    const heading = screen.getByRole("heading", { level, name: "History" });
    expect(heading).toHaveAttribute("id", "history");
    expect(screen.getByRole("region", { name: "History" })).toHaveTextContent("Content");
  });

  it("defaults to a level 2 heading and omits optional parts", () => {
    const { container } = render(<SectionCard title="Plain">Content</SectionCard>);
    expect(screen.getByRole("heading", { level: 2, name: "Plain" })).toBeInTheDocument();
    expect(container.querySelector(".section-card__description")).toBeNull();
    expect(container.querySelector(".action-cluster")).toBeNull();
    // Without a heading id the section is not labelled, so it is not exposed as a region.
    expect(screen.queryByRole("region")).not.toBeInTheDocument();
  });

  it("renders the description and actions of a SectionCard", () => {
    render(
      <SectionCard
        title="Attempts"
        headingId="attempts"
        description="Your recent attempts."
        actions={<Button variant="secondary">Export</Button>}
      >
        <p>Rows</p>
      </SectionCard>,
    );
    expect(screen.getByText("Your recent attempts.")).toHaveClass("section-card__description");
    const region = screen.getByRole("region", { name: "Attempts" });
    expect(within(region).getByRole("button", { name: "Export" }).parentElement).toHaveClass("action-cluster");
  });

  it("has no axe violations for every surface and a nested heading outline", async () => {
    const { container } = render(
      <main>
        <h1>Surfaces</h1>
        <div className="grid grid--metrics">
          <MetricCard label="Quizzes" value="4" hint="Last 30 days" />
          <MetricCard label="Average" value="72%" />
          <Card flush>Flush</Card>
          <Card as="article">Article</Card>
        </div>
        <SectionCard title="Outer" headingId="outer" description="Outer description.">
          <SectionCard title="Inner" headingLevel={3} headingId="inner" actions={<Button>Go</Button>}>
            Inner content
          </SectionCard>
        </SectionCard>
        <ul>
          <Card as="li">List card</Card>
        </ul>
      </main>,
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe("Notice", () => {
  it.each(NOTICE_VARIANTS)("shows the %s variant with a text label", (variant) => {
    render(<Notice variant={variant}>Message body</Notice>);
    const label = screen.getByText(NOTICE_LABELS[variant]);
    expect(label).toHaveClass("notice__label");
    const notice = label.closest(".notice");
    expect(notice).toHaveClass(`notice--${variant}`);
    expect(notice).toHaveAttribute("data-variant", variant);
    expect(notice).toHaveTextContent("Message body");
  });

  it("uses the neutral variant by default and fixed English labels", () => {
    render(<Notice>Plain note</Notice>);
    expect(screen.getByText("Note")).toBeInTheDocument();
    expect(NOTICE_LABELS).toEqual({ neutral: "Note", success: "Success", warning: "Warning", error: "Error" });
  });

  it("supports a custom label, a title, an action and a role passed by the caller", () => {
    render(
      <Notice variant="success" label="Saved" title="Profile updated" action={<Button>Undo</Button>} role="status">
        Changes are live.
      </Notice>,
    );
    expect(screen.getByRole("status")).toHaveTextContent("Saved");
    expect(screen.queryByText("Success")).not.toBeInTheDocument();
    expect(screen.getByText("Profile updated")).toHaveClass("notice__title");
    expect(screen.getByRole("button", { name: "Undo" }).parentElement).toHaveClass("notice__action");
  });

  it("adds no live-region role by itself and omits an empty body and action", () => {
    const { container } = render(<Notice variant="error" title="Failed" />);
    expect(container.querySelector("[role]")).toBeNull();
    expect(container.querySelector(".notice__body")).toBeNull();
    expect(container.querySelector(".notice__action")).toBeNull();
  });

  it("has no axe violations for every variant and optional part", async () => {
    const { container } = render(
      <main>
        <h1>Notices</h1>
        {NOTICE_VARIANTS.map((variant) => (
          <Notice key={variant} variant={variant} title={`${variant} title`} action={<Button>Resolve</Button>}>
            Body for {variant}
          </Notice>
        ))}
        <Notice variant="warning" role="status">
          Live
        </Notice>
        <Notice variant="error" role="alert">
          Alert
        </Notice>
      </main>,
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe("EmptyState", () => {
  it("renders the title as a level 2 heading by default", () => {
    const { container } = render(<EmptyState title="No quizzes yet" />);
    expect(screen.getByRole("heading", { level: 2, name: "No quizzes yet" })).toHaveClass("empty-state__title");
    expect(container.querySelector(".empty-state__description")).toBeNull();
    expect(container.querySelector(".action-cluster")).toBeNull();
  });

  it("renders the description, a primary action and a secondary action in order", () => {
    render(
      <EmptyState
        title="No materials"
        headingLevel={3}
        description="Upload a file to begin."
        primaryAction={<Button>Upload material</Button>}
        secondaryAction={<Button variant="quiet">Learn more</Button>}
      />,
    );
    expect(screen.getByRole("heading", { level: 3, name: "No materials" })).toBeInTheDocument();
    expect(screen.getByText("Upload a file to begin.")).toHaveClass("empty-state__description");
    const buttons = screen.getAllByRole("button");
    expect(buttons.map((button) => button.textContent)).toEqual(["Upload material", "Learn more"]);
    expect(buttons[0]?.parentElement).toHaveClass("action-cluster", "action-cluster--center");
  });

  it("renders a secondary action on its own", () => {
    render(<EmptyState title="Nothing" secondaryAction={<Button variant="quiet">Back</Button>} />);
    expect(screen.getByRole("button", { name: "Back" })).toBeInTheDocument();
  });

  it("has no axe violations with and without actions", async () => {
    const { container } = render(
      <main>
        <h1>Empty</h1>
        <EmptyState title="Bare" />
        <EmptyState
          title="Full"
          description="Do something."
          primaryAction={<Button>Primary</Button>}
          secondaryAction={<Button variant="secondary">Secondary</Button>}
        />
      </main>,
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe("StatusBadge", () => {
  it.each(STATUS_KEYS)("shows the text label for %s", (status) => {
    render(<StatusBadge status={status} />);
    const badge = screen.getByText(STATUS_LABELS[status]);
    expect(badge).toHaveClass("badge", `badge--${status}`);
    expect(badge).toHaveAttribute("data-status", status);
  });

  it("uses the exact labels Processing, Completed, Failed and Unavailable", () => {
    expect(STATUS_LABELS).toEqual({
      processing: "Processing",
      completed: "Completed",
      failed: "Failed",
      unavailable: "Unavailable",
    });
  });

  it.each([null, undefined, "", "queued", "COMPLETED", "<b>failed</b>"])("maps %j to Unavailable", (status) => {
    expect(normalizeStatus(status)).toBe("unavailable");
    render(<StatusBadge status={status} />);
    expect(screen.getByText("Unavailable")).toHaveAttribute("data-status", "unavailable");
  });

  it("overrides the label as plain text and merges class names and attributes", () => {
    render(<StatusBadge status="failed" label={MARKUP} className="extra" title="Reason" />);
    const badge = screen.getByText(MARKUP);
    expect(badge).toHaveClass("badge", "badge--failed", "extra");
    expect(badge).toHaveAttribute("title", "Reason");
    expect(badge.childNodes).toHaveLength(1);
    expect(badge.querySelector("img, b")).toBeNull();
  });

  it("has no axe violations for every status", async () => {
    const { container } = render(
      <ul>
        {STATUS_KEYS.map((status) => (
          <li key={status}>
            <StatusBadge status={status} />
          </li>
        ))}
        <li>
          <StatusBadge status="completed" label="Ready" />
        </li>
      </ul>,
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe("ProgressSteps", () => {
  function states(): Array<string | null> {
    return screen.getAllByRole("listitem").map((item) => item.getAttribute("data-state"));
  }

  it("shows the study journey wording", () => {
    render(<ProgressSteps aria-label="Study steps" />);
    expect(STUDY_JOURNEY_STEPS.map((step) => step.label)).toEqual([
      "Upload material",
      "Generate quiz",
      "Review gaps",
    ]);
    const list = screen.getByRole("list", { name: "Study steps" });
    expect(list.tagName).toBe("OL");
    expect(list).toHaveClass("progress-steps");
  });

  it.each([
    ["upload", ["current", "upcoming", "upcoming"]],
    ["quiz", ["complete", "current", "upcoming"]],
    ["gaps", ["complete", "complete", "current"]],
    [null, ["complete", "complete", "complete"]],
    [undefined, ["upcoming", "upcoming", "upcoming"]],
    ["unknown-step", ["upcoming", "upcoming", "upcoming"]],
  ] as const)("derives the states for current=%j", (current, expected) => {
    render(<ProgressSteps current={current} />);
    expect(states()).toEqual(expected);
  });

  it("names each state in text and marks only the current step with aria-current", () => {
    render(<ProgressSteps current="quiz" />);
    const [first, second, third] = screen.getAllByRole("listitem");
    expect(first).toHaveTextContent("Upload material (Completed)");
    expect(second).toHaveTextContent("Generate quiz (Current step)");
    expect(third).toHaveTextContent("Review gaps (Not started)");
    expect(first).not.toHaveAttribute("aria-current");
    expect(second).toHaveAttribute("aria-current", "step");
    expect(third).not.toHaveAttribute("aria-current");
    expect(second).toHaveClass("progress-steps__item", "progress-steps__item--current");
  });

  it("hides the numeric marker from assistive technology and keeps the state text readable", () => {
    const { container } = render(<ProgressSteps current="gaps" />);
    const markers = container.querySelectorAll(".progress-steps__marker");
    expect(markers).toHaveLength(3);
    for (const marker of Array.from(markers)) expect(marker).toHaveAttribute("aria-hidden", "true");
    expect(container.querySelectorAll(".visually-hidden")).toHaveLength(3);
  });

  it("supports custom steps with descriptions and explicit states", () => {
    const steps: ProgressStep[] = [
      { id: "a", label: "Alpha", description: "First thing.", state: "complete" },
      { id: "b", label: "Beta" },
      { id: "c", label: "Gamma", state: "current" },
    ];
    render(<ProgressSteps steps={steps} current="b" />);
    expect(states()).toEqual(["complete", "current", "current"]);
    expect(screen.getByText("First thing.")).toHaveClass("progress-steps__description");
  });

  it("renders no items for an empty step list", () => {
    render(<ProgressSteps steps={[]} aria-label="None" />);
    expect(screen.queryAllByRole("listitem")).toHaveLength(0);
  });

  it("has no axe violations for every progress position", async () => {
    for (const current of ["upload", "quiz", "gaps", null, undefined]) {
      const { container, unmount } = render(
        <main>
          <h1>Progress</h1>
          <ProgressSteps current={current} aria-label="Study steps" />
        </main>,
      );
      expect(await axe(container)).toHaveNoViolations();
      unmount();
    }
  });
});

describe("Skeleton", () => {
  it.each(["line", "title", "block", "circle"] as SkeletonVariant[])("renders the %s variant hidden from assistive technology", (variant) => {
    render(<Skeleton variant={variant} />);
    const skeleton = screen.getByTestId("skeleton");
    expect(skeleton).toHaveClass("skeleton", `skeleton--${variant}`);
    expect(skeleton).toHaveAttribute("aria-hidden", "true");
    expect(skeleton).toBeEmptyDOMElement();
  });

  it("defaults to a single line and stacks several lines", () => {
    const { rerender, container } = render(<Skeleton />);
    expect(screen.getByTestId("skeleton")).toHaveClass("skeleton--line");

    rerender(<Skeleton lines={3} className="extra" />);
    const group = screen.getByTestId("skeleton");
    expect(group).toHaveClass("skeleton-lines", "extra");
    expect(group).toHaveAttribute("aria-hidden", "true");
    expect(container.querySelectorAll(".skeleton--line")).toHaveLength(3);
  });

  it("ignores lines for non-line variants", () => {
    const { container } = render(<Skeleton variant="block" lines={4} />);
    expect(container.querySelectorAll(".skeleton")).toHaveLength(1);
  });

  it("adds no text for assistive technology, so a PendingIndicator-style status stays the only announcement", () => {
    render(
      <div>
        <div role="status">Loading topics…</div>
        <Skeleton variant="title" />
        <Skeleton lines={2} />
      </div>,
    );
    expect(screen.getAllByRole("status")).toHaveLength(1);
    for (const skeleton of screen.getAllByTestId("skeleton")) expect(skeleton).toHaveTextContent("");
  });

  it("has no axe violations for every variant", async () => {
    const { container } = render(
      <div>
        <Skeleton variant="title" />
        <Skeleton lines={3} />
        <Skeleton variant="block" />
        <Skeleton variant="circle" />
      </div>,
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});

describe("plain-text rendering of server-provided strings (Req 18.3)", () => {
  it("shows markup in every text slot as literal characters", () => {
    const steps: ProgressStep[] = [{ id: "x", label: MARKUP, description: MARKUP }];
    const { container } = render(
      <MemoryRouter>
        <PageHeader eyebrow={MARKUP} title={MARKUP} description={MARKUP} actions={<Button>{MARKUP}</Button>} />
        <MetricCard label={MARKUP} value={MARKUP} hint={MARKUP} />
        <SectionCard title={MARKUP} description={MARKUP}>
          {MARKUP}
        </SectionCard>
        <Notice variant="warning" title={MARKUP} label={MARKUP}>
          {MARKUP}
        </Notice>
        <EmptyState title={MARKUP} description={MARKUP} />
        <StatusBadge status="completed" label={MARKUP} />
        <ProgressSteps steps={steps} current="x" />
      </MemoryRouter>,
    );
    expect(container.querySelector("img, b, script")).toBeNull();
    expect(container.querySelectorAll("[onerror]")).toHaveLength(0);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    expect((window as any).__pwned).toBeUndefined();
    expect(screen.getAllByText(MARKUP, { exact: false }).length).toBeGreaterThanOrEqual(13);
  });
});
