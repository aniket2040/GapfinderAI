/**
 * Smoke tests for the reusable presentation primitives (task 27.2). The full state matrix and
 * stylesheet checks belong to task 27.4.
 *
 * Validates: Requirements 18.3, 19.6, 19.8, 19.10
 */
import { render, screen } from "@testing-library/react";
import { axe } from "jest-axe";
import { MemoryRouter, Link } from "react-router-dom";
import { describe, expect, it } from "vitest";

import { Button, buttonClassName } from "../../src/components/Button";
import { Card, MetricCard, SectionCard } from "../../src/components/Card";
import { EmptyState } from "../../src/components/EmptyState";
import { Notice } from "../../src/components/Notice";
import { PageHeader } from "../../src/components/PageHeader";
import { ProgressSteps } from "../../src/components/ProgressSteps";
import { Skeleton } from "../../src/components/Skeleton";
import { StatusBadge } from "../../src/components/StatusBadge";

const MARKUP = '<img src=x onerror="alert(1)"> &amp; <b>bold</b>';

describe("presentation primitives", () => {
  it("builds button classes usable on a button and a Link", () => {
    expect(buttonClassName({ variant: "destructive", block: true })).toBe("btn btn--destructive btn--block");
    render(
      <MemoryRouter>
        <Link to="/materials" className={buttonClassName({ variant: "secondary" })}>
          Materials
        </Link>
        <Button variant="quiet">Cancel</Button>
      </MemoryRouter>,
    );
    expect(screen.getByRole("link", { name: "Materials" })).toHaveClass("btn", "btn--secondary");
    expect(screen.getByRole("button", { name: "Cancel" })).toHaveAttribute("type", "button");
  });

  it("renders server-provided strings as literal text", () => {
    const { container } = render(
      <div>
        <PageHeader title={MARKUP} description={MARKUP} />
        <MetricCard label={MARKUP} value={MARKUP} />
        <SectionCard title={MARKUP}>{MARKUP}</SectionCard>
        <Notice variant="warning" title={MARKUP}>
          {MARKUP}
        </Notice>
        <EmptyState title={MARKUP} description={MARKUP} />
        <StatusBadge status="completed" label={MARKUP} />
      </div>,
    );
    expect(container.querySelector("img, b")).toBeNull();
    expect(screen.getAllByText(MARKUP).length).toBeGreaterThanOrEqual(6);
  });

  it("labels notices and badges with text", () => {
    render(
      <div>
        <Notice variant="success">Saved</Notice>
        <Notice variant="error">Failed to save</Notice>
        <StatusBadge status="processing" />
        <StatusBadge status="mystery" />
      </div>,
    );
    expect(screen.getByText("Success")).toBeInTheDocument();
    expect(screen.getByText("Error")).toBeInTheDocument();
    expect(screen.getByText("Processing")).toBeInTheDocument();
    expect(screen.getByText("Unavailable")).toHaveAttribute("data-status", "unavailable");
  });

  it("marks the current step and hides skeletons from assistive technology", () => {
    render(
      <div>
        <ProgressSteps current="quiz" aria-label="Study steps" />
        <Skeleton variant="line" lines={3} />
      </div>,
    );
    const items = screen.getAllByRole("listitem");
    expect(items.map((item) => item.getAttribute("data-state"))).toEqual(["complete", "current", "upcoming"]);
    expect(items[1]).toHaveAttribute("aria-current", "step");
    expect(items[1]).toHaveTextContent("Generate quiz (Current step)");
    expect(screen.getByTestId("skeleton")).toHaveAttribute("aria-hidden", "true");
  });

  it("has no axe violations", async () => {
    const { container } = render(
      <MemoryRouter>
        <main>
          <PageHeader eyebrow="Materials" title="Upload material" description="Add a file." actions={<Button>Upload</Button>} />
          <div className="grid grid--metrics">
            <MetricCard label="Quizzes" value="4" hint="Last 30 days" />
            <Card>Plain card</Card>
          </div>
          <SectionCard title="History" headingLevel={2} headingId="history">
            <Notice variant="warning" title="Slow">
              Processing can take a while.
            </Notice>
            <StatusBadge status="failed" />
          </SectionCard>
          <EmptyState title="No quizzes yet" description="Generate one." primaryAction={<Button>Generate</Button>} />
          <ProgressSteps current="upload" aria-label="Study steps" />
          <Skeleton variant="block" />
        </main>
      </MemoryRouter>,
    );
    expect(await axe(container)).toHaveNoViolations();
  });
});
