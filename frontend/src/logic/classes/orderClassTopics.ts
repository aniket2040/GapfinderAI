/** Class topic ordering for Class_Analytics_View (Requirement 16.2). Pure. */

export interface OrderableClassTopic {
  suppressed: boolean;
  mean_score_pct?: number | null;
}

function hasMean(topic: OrderableClassTopic): boolean {
  return typeof topic.mean_score_pct === "number" && Number.isFinite(topic.mean_score_pct);
}

/**
 * Orders class topics by mean score percentage ascending, with every
 * suppressed topic after every non-suppressed one. Non-suppressed topics
 * without a mean come after those with one. The sort is stable and returns a
 * permutation of the input without mutating it.
 */
export function orderClassTopics<T extends OrderableClassTopic>(topics: readonly T[]): T[] {
  const rank = (t: T): number => (t.suppressed ? 2 : hasMean(t) ? 0 : 1);
  return topics
    .map((topic, index) => ({ topic, index }))
    .sort((a, b) => {
      const ra = rank(a.topic);
      const rb = rank(b.topic);
      if (ra !== rb) return ra - rb;
      if (ra === 0) {
        const diff = (a.topic.mean_score_pct as number) - (b.topic.mean_score_pct as number);
        if (diff !== 0) return diff;
      }
      return a.index - b.index;
    })
    .map((entry) => entry.topic);
}
