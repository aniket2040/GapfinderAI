/**
 * Manual topic form of the Topic_Registry (Req 7.2, 7.3, 7.8).
 *
 * Controlled by the registry state: on a valid, non-duplicate submit the form calls
 * `onRegistryChange` with the new state and resets its fields. A failing field gets a
 * field error and the entered values stay in the form. A duplicate id leaves the
 * registry unchanged and shows a message.
 */
import { useId, useState, type FormEvent } from "react";

import { validateManualTopic, type ManualTopicErrors } from "../../logic/validators/topicId";
import { addManual, type TopicRegistryState } from "../../stores/topicRegistry";
import { FieldError, fieldErrorProps } from "../FieldError";

export const DUPLICATE_TOPIC_MESSAGE = "That topic is already in the registry.";

export interface ManualTopicFormProps {
  registry: TopicRegistryState;
  /** Called with the new registry state after a topic was added. */
  onRegistryChange: (next: TopicRegistryState) => void;
  /** Called with the added topic id after a successful add. */
  onAdded?: (topicId: string) => void;
  /** When given, a cancel control closes the form. */
  onCancel?: () => void;
}

export function ManualTopicForm({ registry, onRegistryChange, onAdded, onCancel }: ManualTopicFormProps) {
  const baseId = useId();
  const idControl = `${baseId}-topic-id`;
  const nameControl = `${baseId}-topic-name`;
  const [topicId, setTopicId] = useState("");
  const [name, setName] = useState("");
  const [errors, setErrors] = useState<ManualTopicErrors>({});
  const [duplicate, setDuplicate] = useState(false);

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    setDuplicate(false);
    const result = validateManualTopic(topicId, name);
    if (!result.ok) {
      setErrors(result.errors);
      return;
    }
    setErrors({});
    const added = addManual(registry, result.topicId, result.name);
    if (!added.ok) {
      setDuplicate(true);
      return;
    }
    onRegistryChange(added.value);
    onAdded?.(result.topicId);
    setTopicId("");
    setName("");
  }

  return (
    <form onSubmit={handleSubmit} noValidate aria-label="Add topic by id" data-testid="manual-topic-form">
      <div>
        <label htmlFor={idControl}>Topic id</label>
        <input
          id={idControl}
          type="text"
          value={topicId}
          autoComplete="off"
          onChange={(e) => setTopicId(e.target.value)}
          {...fieldErrorProps(idControl, errors.topicId)}
        />
        <FieldError controlId={idControl} message={errors.topicId} />
      </div>
      <div>
        <label htmlFor={nameControl}>Display name (optional)</label>
        <input
          id={nameControl}
          type="text"
          value={name}
          autoComplete="off"
          onChange={(e) => setName(e.target.value)}
          {...fieldErrorProps(nameControl, errors.name)}
        />
        <FieldError controlId={nameControl} message={errors.name} />
      </div>
      {duplicate ? (
        <p role="status" data-testid="manual-topic-duplicate">
          {DUPLICATE_TOPIC_MESSAGE}
        </p>
      ) : null}
      <button type="submit">Add topic</button>
      {onCancel ? (
        <button type="button" onClick={onCancel}>
          Cancel
        </button>
      ) : null}
    </form>
  );
}
