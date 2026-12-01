/**
 * Quiz_Builder form validator (Req 8.3, 8.9).
 * Pure logic: no React or SDK imports.
 */

import { parseWholeNumber } from "./wholeNumber";

export const MIN_QUIZ_TOPICS = 1;
export const MAX_QUIZ_TOPICS = 50;
export const MIN_QUESTION_COUNT = 1;
export const MAX_QUESTION_COUNT = 100;
export const MAX_QUIZ_TITLE_LENGTH = 255;
export const SHARE_TOTAL = 100;

export interface DifficultyShares {
  easy: number;
  medium: number;
  hard: number;
}

export interface QuestionTypeShares {
  multiple_choice: number;
  short_answer: number;
  true_false: number;
}

export interface QuizFormValues {
  /** Number of distinct topics currently selected. */
  topicCount: number;
  /** Raw question count as typed (empty, non-numeric and decimals are rejected). */
  questionCount: string | number | null | undefined;
  title: string;
  difficultyShares: DifficultyShares;
  typeShares: QuestionTypeShares;
}

export interface QuizFormErrors {
  topics?: string;
  questionCount?: string;
  title?: string;
  /** Present when the difficulty shares do not sum to 100. */
  difficultyShares?: string;
  /** Present when the question type shares do not sum to 100. */
  typeShares?: string;
}

export interface QuizFormResult {
  valid: boolean;
  errors: QuizFormErrors;
}

export function sumShares(shares: Record<string, number>): number {
  return Object.values(shares).reduce((total, share) => total + share, 0);
}

/** Validates every rule of the quiz form and reports one error per failing control. */
export function validateQuizForm(values: QuizFormValues): QuizFormResult {
  const errors: QuizFormErrors = {};

  if (
    !Number.isInteger(values.topicCount) ||
    values.topicCount < MIN_QUIZ_TOPICS ||
    values.topicCount > MAX_QUIZ_TOPICS
  ) {
    errors.topics = `Select between ${MIN_QUIZ_TOPICS} and ${MAX_QUIZ_TOPICS} topics`;
  }

  const count = parseWholeNumber(values.questionCount);
  if (count.kind !== "ok" || count.value < MIN_QUESTION_COUNT || count.value > MAX_QUESTION_COUNT) {
    errors.questionCount = `Enter a whole number from ${MIN_QUESTION_COUNT} to ${MAX_QUESTION_COUNT}`;
  }

  if (values.title.length > MAX_QUIZ_TITLE_LENGTH) {
    errors.title = `Title can be at most ${MAX_QUIZ_TITLE_LENGTH} characters`;
  }

  const difficultySum = sumShares({ ...values.difficultyShares });
  if (difficultySum !== SHARE_TOTAL) {
    errors.difficultyShares = `Difficulty shares add up to ${difficultySum}%, they must add up to ${SHARE_TOTAL}%`;
  }

  const typeSum = sumShares({ ...values.typeShares });
  if (typeSum !== SHARE_TOTAL) {
    errors.typeShares = `Question type shares add up to ${typeSum}%, they must add up to ${SHARE_TOTAL}%`;
  }

  return { valid: Object.keys(errors).length === 0, errors };
}
