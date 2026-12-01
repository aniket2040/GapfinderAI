/** Next-unanswered-question selection (Requirements 9.1, 9.2, 9.6, 9.11). Pure. */

/**
 * Returns the first question, in quiz order, whose id is not in `answeredIds`,
 * or `null` when every question has been answered (or there are no questions).
 * Ids are compared exactly.
 */
export function nextUnansweredQuestion<Q extends { id: string }>(
  questions: readonly Q[],
  answeredIds: Iterable<string>,
): Q | null {
  const answered = new Set(answeredIds);
  for (const question of questions) {
    if (!answered.has(question.id)) return question;
  }
  return null;
}
