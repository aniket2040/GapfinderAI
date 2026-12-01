/** Answer value construction per question type (Requirement 9.4). Pure. */

export type AnswerQuestionType = "multiple_choice" | "short_answer" | "true_false";

export type AnswerInput =
  | { type: "multiple_choice"; selectedKey: string }
  | { type: "true_false"; choice: boolean | "true" | "false" }
  | { type: "short_answer"; text: string };

/**
 * Builds the `answer` string sent to the server:
 * the selected option key, "true"/"false", or the entered text unchanged.
 */
export function buildAnswerValue(input: AnswerInput): string {
  switch (input.type) {
    case "multiple_choice":
      return input.selectedKey;
    case "true_false":
      return input.choice === true || input.choice === "true" ? "true" : "false";
    case "short_answer":
      return input.text;
  }
}
