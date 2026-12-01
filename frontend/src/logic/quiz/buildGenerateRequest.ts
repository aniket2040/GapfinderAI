/** Quiz generation request construction (Requirement 8.10). Pure. */

/** Whole-number percentages 0-100, as entered in the Quiz_Builder. */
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

/** Valid Quiz_Builder form values. */
export interface QuizFormValues {
  topicIds: readonly string[];
  questionCount: number;
  title: string;
  difficultyShares: DifficultyShares;
  questionTypeShares: QuestionTypeShares;
  proportionalCoverage: boolean;
  excludeSeenQuestions: boolean;
}

/** Structurally compatible with `QuizGenerateRequest` from the SDK. */
export interface GenerateRequestBody {
  topic_ids: string[];
  question_count: number;
  difficulty_distribution: { easy: number; medium: number; hard: number };
  question_type_distribution: { multiple_choice: number; short_answer: number; true_false: number };
  proportional_coverage: boolean;
  exclude_seen_questions: boolean;
  title?: string;
}

export const DEFAULT_DIFFICULTY_SHARES: DifficultyShares = { easy: 0, medium: 100, hard: 0 };
export const DEFAULT_QUESTION_TYPE_SHARES: QuestionTypeShares = {
  multiple_choice: 60,
  short_answer: 30,
  true_false: 10,
};

/**
 * Builds the generation request: topic ids and count unchanged, each share
 * divided by 100, both toggles, and the trimmed title only when it is not
 * empty after trimming.
 */
export function buildGenerateRequest(form: QuizFormValues): GenerateRequestBody {
  const { difficultyShares: d, questionTypeShares: t } = form;
  const body: GenerateRequestBody = {
    topic_ids: [...form.topicIds],
    question_count: form.questionCount,
    difficulty_distribution: { easy: d.easy / 100, medium: d.medium / 100, hard: d.hard / 100 },
    question_type_distribution: {
      multiple_choice: t.multiple_choice / 100,
      short_answer: t.short_answer / 100,
      true_false: t.true_false / 100,
    },
    proportional_coverage: form.proportionalCoverage,
    exclude_seen_questions: form.excludeSeenQuestions,
  };
  const title = form.title.trim();
  if (title !== "") body.title = title;
  return body;
}
