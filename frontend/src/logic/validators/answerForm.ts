/**
 * Quiz_Player answer input validator (Req 9.16).
 * Pure logic: no React or SDK imports.
 */

export const MAX_SHORT_ANSWER_LENGTH = 5000;

export type AnswerQuestionType = "multiple_choice" | "true_false" | "short_answer";

export interface AnswerInput {
  questionType: AnswerQuestionType;
  /** Selected option key (multiple_choice) or "true"/"false" (true_false); null when none selected. */
  choice?: string | null;
  /** Entered text for short_answer questions. */
  text?: string | null;
}

export type AnswerValidationResult = { ok: true } | { ok: false; message: string };

/**
 * multiple_choice and true_false need a selected choice. short_answer needs text
 * that is non-empty and at most 5000 characters after trimming.
 */
export function validateAnswer(input: AnswerInput): AnswerValidationResult {
  if (input.questionType === "short_answer") {
    const trimmed = (input.text ?? "").trim();
    if (trimmed.length === 0) {
      return { ok: false, message: "Enter an answer before submitting" };
    }
    if (trimmed.length > MAX_SHORT_ANSWER_LENGTH) {
      return {
        ok: false,
        message: `Answers can be at most ${MAX_SHORT_ANSWER_LENGTH} characters`,
      };
    }
    return { ok: true };
  }
  if (input.choice === null || input.choice === undefined || input.choice === "") {
    return { ok: false, message: "Select an answer before submitting" };
  }
  return { ok: true };
}
