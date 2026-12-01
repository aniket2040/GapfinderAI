/**
 * "Not found" screen for a resource addressed by id in the screen address (Req 4.7).
 * Shown in place of the screen content, with a link to the list screen of that resource type.
 */
import { Link } from "react-router-dom";

export type NotFoundResourceType = "quiz" | "attempt" | "plan" | "assistantSession" | "class";

interface ResourceInfo {
  /** Singular noun used in the message. */
  label: string;
  /** Default list screen address for the resource type. */
  listPath: string;
  /** Text of the link to the list screen. */
  listLabel: string;
}

export const NOT_FOUND_RESOURCES: Readonly<Record<NotFoundResourceType, ResourceInfo>> = {
  quiz: { label: "quiz", listPath: "/quizzes", listLabel: "Back to quizzes" },
  // Attempts have no list screen of their own; they are listed with their quizzes.
  attempt: { label: "attempt", listPath: "/quizzes", listLabel: "Back to quizzes" },
  plan: { label: "revision plan", listPath: "/plans", listLabel: "Back to revision plans" },
  assistantSession: { label: "assistant session", listPath: "/assistant", listLabel: "Back to assistant sessions" },
  class: { label: "class", listPath: "/classes", listLabel: "Back to classes" },
};

export interface NotFoundScreenProps {
  resourceType: NotFoundResourceType;
  /** Overrides the default list screen address, for example when the router uses a prefix. */
  listPath?: string;
}

export function NotFoundScreen({ resourceType, listPath }: NotFoundScreenProps) {
  const info = NOT_FOUND_RESOURCES[resourceType];
  return (
    <section data-testid="not-found-screen" data-resource-type={resourceType}>
      <h1 tabIndex={-1}>Not found</h1>
      <p>
        This {info.label} was not found. It may have been removed, or the address may be wrong.
      </p>
      <p>
        <Link to={listPath ?? info.listPath}>{info.listLabel}</Link>
      </p>
    </section>
  );
}
