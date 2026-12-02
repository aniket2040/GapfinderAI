/**
 * Shared fields of the plan form and the re-plan form (Req 12.1, 12.12): a minutes field,
 * an exam date, a start date and a daily minutes field, each with its field error.
 */
import { FieldError, fieldErrorProps } from "../../components/FieldError";

export interface PlanFieldValues {
  minutes: string;
  examDate: string;
  startDate: string;
  dailyMinutes: string;
}

export interface PlanFieldErrors {
  minutes?: string;
  examDate?: string;
  startDate?: string;
  dailyMinutes?: string;
}

export interface PlanFormFieldsProps {
  /** Prefix that keeps control ids unique when two forms are on one screen. */
  idPrefix: string;
  values: PlanFieldValues;
  errors: PlanFieldErrors;
  minutesLabel: string;
  onChange: (next: PlanFieldValues) => void;
  disabled?: boolean;
}

export function PlanFormFields({ idPrefix, values, errors, minutesLabel, onChange, disabled }: PlanFormFieldsProps) {
  const minutesId = `${idPrefix}-minutes`;
  const examId = `${idPrefix}-exam-date`;
  const startId = `${idPrefix}-start-date`;
  const dailyId = `${idPrefix}-daily-minutes`;
  const set = (patch: Partial<PlanFieldValues>) => onChange({ ...values, ...patch });

  return (
    <div className="plan-form-fields">
      <div className="field">
        <label className="field__label" htmlFor={minutesId}>{minutesLabel}</label>
        <input className="input"
          id={minutesId}
          type="text"
          inputMode="numeric"
          autoComplete="off"
          value={values.minutes}
          disabled={disabled}
          onChange={(e) => set({ minutes: e.target.value })}
          {...fieldErrorProps(minutesId, errors.minutes)}
        />
        <FieldError controlId={minutesId} message={errors.minutes} />
      </div>
      <div className="field">
        <label className="field__label" htmlFor={examId}>Exam date (optional)</label>
        <span className="field__description">Leave blank when there is no fixed exam date.</span>
        <input className="input"
          id={examId}
          type="date"
          value={values.examDate}
          disabled={disabled}
          onChange={(e) => set({ examDate: e.target.value })}
          {...fieldErrorProps(examId, errors.examDate)}
        />
        <FieldError controlId={examId} message={errors.examDate} />
      </div>
      <div className="field">
        <label className="field__label" htmlFor={startId}>Start date (optional, today when empty)</label>
        <span className="field__description">The plan starts today when this is blank.</span>
        <input className="input"
          id={startId}
          type="date"
          value={values.startDate}
          disabled={disabled}
          onChange={(e) => set({ startDate: e.target.value })}
          {...fieldErrorProps(startId, errors.startDate)}
        />
        <FieldError controlId={startId} message={errors.startDate} />
      </div>
      <div className="field">
        <label className="field__label" htmlFor={dailyId}>Daily minutes (optional, 1 to 1440)</label>
        <span className="field__description">Use this to spread your available time across each day.</span>
        <input className="input"
          id={dailyId}
          type="text"
          inputMode="numeric"
          autoComplete="off"
          value={values.dailyMinutes}
          disabled={disabled}
          onChange={(e) => set({ dailyMinutes: e.target.value })}
          {...fieldErrorProps(dailyId, errors.dailyMinutes)}
        />
        <FieldError controlId={dailyId} message={errors.dailyMinutes} />
      </div>
    </div>
  );
}

/** Maps 422 field errors (keyed by the last path segment) to the plan form fields. */
export function serverPlanFieldErrors(fieldErrors: Record<string, string>): PlanFieldErrors {
  return {
    minutes: fieldErrors.time_available,
    examDate: fieldErrors.exam_date,
    startDate: fieldErrors.start_date,
    dailyMinutes: fieldErrors.daily_minutes,
  };
}

export const PLAN_REQUEST_FIELDS = ["time_available", "exam_date", "start_date", "daily_minutes"];
