/**
 * Manual topic form validator (Req 7.3) and UUID shape check.
 * Pure logic: no React or SDK imports.
 */

export const MAX_TOPIC_NAME_LENGTH = 255;

const UUID_PATTERN = /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/;

/** True when the string is exactly the 8-4-4-4-12 hexadecimal UUID form (no trimming). */
export function isUuidShape(value: string): boolean {
  return UUID_PATTERN.test(value);
}

export interface ManualTopicErrors {
  topicId?: string;
  name?: string;
}

export type ManualTopicResult =
  | { ok: true; topicId: string; name: string }
  | { ok: false; errors: ManualTopicErrors };

/**
 * Trims both values, then requires the id to be a UUID and the name to be at
 * most 255 characters. On success the trimmed values are returned.
 */
export function validateManualTopic(topicId: string, name: string): ManualTopicResult {
  const id = topicId.trim();
  const displayName = name.trim();
  const errors: ManualTopicErrors = {};
  if (!isUuidShape(id)) {
    errors.topicId = "Enter a topic id in the form xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx";
  }
  if (displayName.length > MAX_TOPIC_NAME_LENGTH) {
    errors.name = `Display name can be at most ${MAX_TOPIC_NAME_LENGTH} characters`;
  }
  if (errors.topicId !== undefined || errors.name !== undefined) {
    return { ok: false, errors };
  }
  return { ok: true, topicId: id, name: displayName };
}
