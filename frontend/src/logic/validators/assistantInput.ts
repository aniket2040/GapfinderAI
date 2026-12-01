/**
 * Assistant_Chat question input rule (Req 13.5).
 * Pure logic: no React or SDK imports.
 */

export const MAX_QUESTION_LENGTH = 2000;

/** Remaining characters: 2000 minus the question length (negative when over the limit). */
export function remainingCharacters(question: string): number {
  return MAX_QUESTION_LENGTH - question.length;
}

/** Sending is allowed only when the question is at most 2000 characters and not whitespace-only. */
export function canSendQuestion(question: string): boolean {
  return question.length <= MAX_QUESTION_LENGTH && question.trim().length > 0;
}

export interface AssistantInputState {
  remaining: number;
  sendDisabled: boolean;
}

export function assistantInputState(question: string): AssistantInputState {
  return { remaining: remainingCharacters(question), sendDisabled: !canSendQuestion(question) };
}
