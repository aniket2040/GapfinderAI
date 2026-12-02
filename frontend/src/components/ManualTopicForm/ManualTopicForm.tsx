/**
 * Manual topic form of the Topic_Registry (Req 7.2, 7.3, 7.8).
 *
 * Controlled by the registry state: on a valid, non-duplicate submit the form calls
 * `onRegistryChange` with the new state and resets its fields. A failing field gets a
 * field error and the entered values stay in the form. A duplicate id leaves the
 * registry unchanged and shows a message.
 *
 * Presentation uses the shared field, notice and button classes (Req 19.7).
 */
import { useId, useState, type FormEvent } from "react";

import { validateManualTopic, type ManualTopicErrors } from "../../logic/validators/topicId";
import { addManual, type TopicRegistryState } from "../../stores/topicRegistry";
import { buttonClassName } from "../Button";
import { FieldError, fieldErrorProps } from "../FieldError";
import { Notice } from "../Notice";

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
    <form
      onSubmit={handleSubmit}
      noValidate
      aria-label="Add topic by id"
      data-testid="manual-topic-form"
      className="manual-topic-form"
    >
      <div className="field">
        <label htmlFor={idControl} className="field__label">
          Topic id
        </label>
        <input
          id={idControl}
          type="text"
          className="input"
          value={topicId}
          autoComplete="off"
          onChange={(e) => setTopicId(e.target.value)}
          {...fieldErrorProps(idControl, errors.topicId)}
        />
        <FieldError controlId={idControl} message={errors.topicId} />
      </div>
      <div className="field">
        <label htmlFor={nameControl} className="field__label">
          Display name (optional)
        </label>
        <input
          id={nameControl}
          type="text"
          className="input"
          value={name}
          autoComplete="off"
          onChange={(e) => setName(e.target.value)}
          {...fieldErrorProps(nameControl, errors.name)}
        />
        <FieldError controlId={nameControl} message={errors.name} />
      </div>
      {duplicate ? (
        <Notice variant="warning" role="status" data-testid="manual-topic-duplicate">
          {DUPLICATE_TOPIC_MESSAGE}
        </Notice>
      ) : null}
      <div className="action-cluster">
        <button type="submit" className={buttonClassName({ variant: "primary" })}>
          Add topic
        </button>
        {onCancel ? (
          <button type="button" className={buttonClassName({ variant: "quiet" })} onClick={onCancel}>
            Cancel
          </button>
        ) : null}
      </div>
    </form>
  );
}
