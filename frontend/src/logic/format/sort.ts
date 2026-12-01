/**
 * Shared case-insensitive alphabetical sorting (Requirements 7.10, 15.1, 15.9).
 * Sorting never mutates its input, returns a permutation of it, and is stable:
 * items whose keys are equal ignoring case keep their input order.
 */

/** Case-insensitive code-unit comparison. A total preorder, independent of locale. */
export function compareCaseInsensitive(a: string, b: string): number {
  const la = a.toLowerCase();
  const lb = b.toLowerCase();
  if (la < lb) return -1;
  if (la > lb) return 1;
  return 0;
}

/** Returns a new array sorted case-insensitively by the string returned from `getKey`. */
export function sortByKeyCaseInsensitive<T>(items: readonly T[], getKey: (item: T) => string): T[] {
  return items
    .map((item, index) => ({ item, index, key: getKey(item) }))
    .sort((x, y) => compareCaseInsensitive(x.key, y.key) || x.index - y.index)
    .map((entry) => entry.item);
}

/** Minimal shape of a topic listing entry (Topic_Registry entries satisfy it). */
export interface LabelledTopic {
  id: string;
  name?: string | null;
}

/** Display label of a topic: its name, or its id when the name is absent or blank. */
export function topicLabel(topic: LabelledTopic): string {
  const name = topic.name;
  return typeof name === "string" && name.trim() !== "" ? name : topic.id;
}

/** Topic listing order for the Quiz_Builder and Filter_Panel (Requirement 7.10). */
export function sortTopicsByLabel<T extends LabelledTopic>(topics: readonly T[]): T[] {
  return sortByKeyCaseInsensitive(topics, topicLabel);
}
