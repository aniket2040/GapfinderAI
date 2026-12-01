/**
 * Topic_Registry update from a plan or gap analysis response (Req 7.1) for screens that do
 * not keep the registry in their own state. Reads the stored registry of the user, adds or
 * renames the topics found in `response`, and writes it back. Never throws.
 */
import { loadTopicRegistry, saveTopicRegistry, upsertAllFromResponse } from "../../stores/topicRegistry";

export function learnTopicsInStorage(userId: string, response: unknown): void {
  if (userId === "") return;
  try {
    saveTopicRegistry(userId, upsertAllFromResponse(loadTopicRegistry(userId), response));
  } catch {
    // The registry is a convenience; a storage failure must not break the screen.
  }
}
