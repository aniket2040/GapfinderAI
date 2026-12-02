/**
 * Progress steps (design: Reusable presentation components): an ordered list for the study
 * workflow Upload material, Generate quiz, Review gaps. Each step shows its state as text
 * (visually hidden "Completed" / "Current step" / "Not started"), and the current step carries
 * `aria-current="step"`, so progress never depends on color alone (Req 19.10).
 *
 * This is presentation only. The caller derives the current step from data it has already loaded.
 */
import type { HTMLAttributes, ReactNode } from "react";
import { cx } from "../classNames";

export type StepState = "complete" | "current" | "upcoming";

export interface ProgressStep {
  id: string;
  label: ReactNode;
  /** One short sentence about the step. */
  description?: ReactNode;
  /** Explicit state. When omitted it is derived from `current`. */
  state?: StepState;
}

/** Shared wording for the study journey, so every screen uses identical copy. */
export const STUDY_JOURNEY_STEPS: ReadonlyArray<ProgressStep> = [
  { id: "upload", label: "Upload material" },
  { id: "quiz", label: "Generate quiz" },
  { id: "gaps", label: "Review gaps" },
];

const STATE_TEXT: Readonly<Record<StepState, string>> = {
  complete: "Completed",
  current: "Current step",
  upcoming: "Not started",
};

export interface ProgressStepsProps extends HTMLAttributes<HTMLOListElement> {
  /** Defaults to the study journey. */
  steps?: ReadonlyArray<ProgressStep>;
  /**
   * Id of the current step. Earlier steps are shown as completed, later ones as not started.
   * Pass `null` when every step is complete, or leave it out when no step has started.
   */
  current?: string | null;
}

function resolveStates(steps: ReadonlyArray<ProgressStep>, current: string | null | undefined): StepState[] {
  const currentIndex = current === null ? steps.length : steps.findIndex((step) => step.id === current);
  return steps.map((step, index) => {
    if (step.state) return step.state;
    if (current === undefined || currentIndex < 0) return "upcoming";
    if (index < currentIndex) return "complete";
    return index === currentIndex ? "current" : "upcoming";
  });
}

export function ProgressSteps({ steps = STUDY_JOURNEY_STEPS, current, className, ...rest }: ProgressStepsProps) {
  const states = resolveStates(steps, current);
  return (
    <ol className={cx("progress-steps", className)} {...rest}>
      {steps.map((step, index) => {
        const state = states[index] ?? "upcoming";
        return (
          <li
            key={step.id}
            className={cx("progress-steps__item", `progress-steps__item--${state}`)}
            data-state={state}
            aria-current={state === "current" ? "step" : undefined}
          >
            <span className="progress-steps__marker" aria-hidden="true">
              {state === "complete" ? "✓" : index + 1}
            </span>
            <span className="progress-steps__text">
              <span className="progress-steps__label">{step.label}</span>
              <span className="visually-hidden"> ({STATE_TEXT[state]})</span>
              {step.description ? <span className="progress-steps__description">{step.description}</span> : null}
            </span>
          </li>
        );
      })}
    </ol>
  );
}
