/**
 * Plan_View form validators (Req 12.2, 12.10, 12.12).
 * Pure logic: no React or SDK imports.
 */

import { parseWholeNumber } from "./wholeNumber";

export const MIN_TOTAL_MINUTES = 1;
export const MAX_TOTAL_MINUTES = 100_000;
export const MIN_DAILY_MINUTES = 1;
export const MAX_DAILY_MINUTES = 1440;
export const MIN_REMAINING_MINUTES = 0;
export const MAX_REMAINING_MINUTES = 100_000;
export const MIN_ACTUAL_MINUTES = 0;
export const MAX_ACTUAL_MINUTES = 1440;
export const MAX_COMPLETION_NOTES_LENGTH = 2000;

type RawNumber = string | number | null | undefined;
/** Calendar date as "YYYY-MM-DD"; empty, null or undefined means not set. */
type RawDate = string | null | undefined;

export interface PlanFormValues {
  totalMinutes: RawNumber;
  examDate?: RawDate;
  startDate?: RawDate;
  dailyMinutes?: RawNumber;
}

export interface ReplanFormValues {
  /** Optional. When empty the backend uses the budget minus completed minutes. */
  remainingMinutes?: RawNumber;
  examDate?: RawDate;
  startDate?: RawDate;
  dailyMinutes?: RawNumber;
}

export interface PlanFormErrors {
  totalMinutes?: string;
  remainingMinutes?: string;
  dailyMinutes?: string;
  examDate?: string;
}

export interface PlanFormResult {
  valid: boolean;
  errors: PlanFormErrors;
}

function rangeMessage(min: number, max: number): string {
  return `Enter a whole number from ${min} to ${max}`;
}

/** Returns an error message, or undefined when the value is valid (or optional and empty). */
function checkNumber(raw: RawNumber, min: number, max: number, required: boolean): string | undefined {
  const parsed = parseWholeNumber(raw);
  if (parsed.kind === "empty") {
    return required ? rangeMessage(min, max) : undefined;
  }
  if (parsed.kind === "invalid" || parsed.value < min || parsed.value > max) {
    return rangeMessage(min, max);
  }
  return undefined;
}

function checkDateOrder(examDate: RawDate, startDate: RawDate): string | undefined {
  const exam = (examDate ?? "").trim();
  const start = (startDate ?? "").trim();
  if (exam !== "" && start !== "" && exam < start) {
    return "Exam date cannot be earlier than the start date";
  }
  return undefined;
}

function finish(errors: PlanFormErrors): PlanFormResult {
  for (const key of Object.keys(errors) as (keyof PlanFormErrors)[]) {
    if (errors[key] === undefined) delete errors[key];
  }
  return { valid: Object.keys(errors).length === 0, errors };
}

/** Plan generation form: required total minutes, optional daily minutes, exam date not before start date. */
export function validatePlanForm(values: PlanFormValues): PlanFormResult {
  return finish({
    totalMinutes: checkNumber(values.totalMinutes, MIN_TOTAL_MINUTES, MAX_TOTAL_MINUTES, true),
    dailyMinutes: checkNumber(values.dailyMinutes, MIN_DAILY_MINUTES, MAX_DAILY_MINUTES, false),
    examDate: checkDateOrder(values.examDate, values.startDate),
  });
}

/** Re-plan form: optional remaining minutes (0 to 100000), other shared fields follow the plan form rules. */
export function validateReplanForm(values: ReplanFormValues): PlanFormResult {
  return finish({
    remainingMinutes: checkNumber(
      values.remainingMinutes,
      MIN_REMAINING_MINUTES,
      MAX_REMAINING_MINUTES,
      false,
    ),
    dailyMinutes: checkNumber(values.dailyMinutes, MIN_DAILY_MINUTES, MAX_DAILY_MINUTES, false),
    examDate: checkDateOrder(values.examDate, values.startDate),
  });
}

export interface ActivityCompletionValues {
  actualMinutes?: RawNumber;
  notes?: string | null;
}

export interface ActivityCompletionErrors {
  actualMinutes?: string;
  notes?: string;
}

export interface ActivityCompletionResult {
  valid: boolean;
  errors: ActivityCompletionErrors;
}

/** Activity completion form: optional actual minutes (0 to 1440) and notes (at most 2000 characters). */
export function validateActivityCompletion(
  values: ActivityCompletionValues,
): ActivityCompletionResult {
  const errors: ActivityCompletionErrors = {};
  const minutes = checkNumber(values.actualMinutes, MIN_ACTUAL_MINUTES, MAX_ACTUAL_MINUTES, false);
  if (minutes !== undefined) errors.actualMinutes = minutes;
  if ((values.notes ?? "").length > MAX_COMPLETION_NOTES_LENGTH) {
    errors.notes = `Notes can be at most ${MAX_COMPLETION_NOTES_LENGTH} characters`;
  }
  return { valid: Object.keys(errors).length === 0, errors };
}
