/**
 * User-facing error texts: the domain code-to-message table (Req 4.1) and the fixed
 * texts for status-specific rules (Req 3.7, 4.3, 4.5, 4.6, 4.9, 5.6).
 * Plain data and string builders only, no React and no I/O.
 */

/** Domain codes the backend returns (docs/FRONTEND_INTEGRATION.md, "Domain codes by area"). */
export const ERROR_CODE_MESSAGES: Readonly<Record<string, string>> = {
  // Materials
  UNSUPPORTED_FORMAT: "Supported formats: PDF, TXT, DOCX.",
  UNSUPPORTED_MIME_TYPE: "Supported formats: PDF, TXT, DOCX.",
  FILE_TOO_LARGE: "The file is too large. Files can be at most 50 MB.",
  INVALID_METADATA: "The upload details are not valid. Check the document type and try again.",
  STORAGE_UNAVAILABLE: "File storage is temporarily unavailable. Please try again later.",
  DOCUMENT_NOT_SAVED: "The file could not be saved. Please try again.",
  PROCESSING_UNAVAILABLE: "The file was saved but could not be queued for processing.",
  // Quizzes
  INSUFFICIENT_CONTENT: "The selected topics do not have enough processed material to build a quiz.",
  INVALID_QUIZ_CONFIGURATION: "The quiz settings are not valid. Check the form and try again.",
  TOPICS_NOT_FOUND: "One or more selected topics do not exist for your account.",
  QUIZ_GENERATION_UNAVAILABLE: "Quiz generation is temporarily unavailable. Please try again.",
  // Attempts
  QUIZ_NOT_FOUND: "This quiz was not found.",
  ATTEMPT_NOT_FOUND: "This attempt was not found.",
  QUESTION_NOT_IN_QUIZ: "This question does not belong to the quiz.",
  QUIZ_EMPTY: "This quiz has no questions.",
  ATTEMPT_EXPIRED: "This attempt has ended because its time ran out.",
  ATTEMPT_NOT_IN_PROGRESS: "This attempt has ended and no longer accepts answers.",
  ANSWER_ALREADY_EVALUATED: "This question has already been answered.",
  INVALID_ANSWER_FORMAT: "The answer is not in a valid format for this question.",
  ATTEMPT_UNAVAILABLE: "Quiz attempts are temporarily unavailable. Please try again.",
  // Gaps
  INVALID_GAP_REQUEST: "The gap report filters are not valid. Check them and try again.",
  GAP_ANALYSIS_UNAVAILABLE: "Gap analysis is temporarily unavailable. Please try again.",
  // Plans
  PLAN_NOT_FOUND: "This revision plan was not found.",
  GAP_REPORT_NOT_FOUND: "There is no gap report to build a plan from yet. Run a gap analysis first.",
  ACTIVITY_NOT_FOUND: "This plan activity was not found.",
  INVALID_PLAN_REQUEST: "The plan request is not valid. Reload the plan and try again.",
  PLAN_SERVICE_UNAVAILABLE: "Revision plans are temporarily unavailable. Please try again.",
  // Assistant
  ASSISTANT_NOT_FOUND: "This assistant session or topic was not found.",
  SESSION_ENDED: "This assistant session has ended. Start a new session to continue.",
  INVALID_ASSISTANT_REQUEST: "The assistant request is not valid. Check your question and try again.",
  ASSISTANT_UNAVAILABLE: "The assistant is temporarily unavailable. Please try again.",
  // Dashboard
  INVALID_DASHBOARD_REQUEST: "The dashboard filters are not valid. Check them and try again.",
  DASHBOARD_UNAVAILABLE: "The dashboard is temporarily unavailable. Please try again.",
  // Teacher
  CLASS_NOT_FOUND: "This class was not found.",
  CLASS_NAME_TAKEN: "You already have a class with this name.",
  INVALID_CLASS_REQUEST: "The class request is not valid. Check the form and try again.",
  CLASS_UNAVAILABLE: "Class management is temporarily unavailable. Please try again.",
  // Tasks
  TASK_NOT_FOUND: "This task was not found.",
  TASK_SERVICE_UNAVAILABLE: "Task tracking is temporarily unavailable. Please try again.",
};

/**
 * Returns the table message for a domain code, or `undefined` when the code is not
 * in the table. Only own keys count, so codes such as `constructor` do not match.
 */
export function lookupCodeMessage(code: string): string | undefined {
  return Object.prototype.hasOwnProperty.call(ERROR_CODE_MESSAGES, code)
    ? ERROR_CODE_MESSAGES[code]
    : undefined;
}

/** Req 3.7. */
export const MSG_FORBIDDEN = "You do not have permission for this action";
/** Req 4.6. */
export const MSG_NETWORK = "Cannot reach the GapFinder server";
/** Req 4.5. */
export const MSG_SERVICE_UNAVAILABLE = "Service temporarily unavailable. Please try again.";
/** Req 5.6. */
export const MSG_TIMEOUT =
  "The operation took too long and may still finish on the server. You can try again.";
/** Req 4.2: summary shown with distributed 422 field errors. */
export const MSG_FIELD_ERRORS = "Some values were not accepted. Check the form and try again.";
/** Req 4.9 for failures that carry no HTTP status at all. */
export const MSG_UNKNOWN_FAILURE = "The request failed unexpectedly.";

/** Req 4.3. */
export function rateLimitMessage(seconds: number): string {
  return `Too many requests. Try again in ${seconds} seconds.`;
}

/** Req 4.9: generic failure text with the HTTP status number. */
export function genericFailureMessage(status: number): string {
  return `The request failed (HTTP ${status}).`;
}
