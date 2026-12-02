/**
 * Filter_Panel (Req 7.3, 7.4, 7.7, 11.1-11.9).
 *
 * Controlled by the Topic_Registry state (`registry`, `onRegistryChange`) and emits
 * `onApply` / `onClear`. The screen address is the source of truth for the applied
 * filters: the panel initializes its controls from the address through the filter
 * codec, writes the applied values back on apply and removes them on clear. Screens
 * read the same values for their first data load with `useAddressFilters`.
 *
 * Local rules:
 *  - at most 50 topics: a 51st selection is blocked with a message (Req 11.2);
 *  - start later than end shows a field error on the end date and disables apply, so
 *    the previously applied filter stays in effect (Req 11.3);
 *  - decode drops invalid address values and the panel shows a notice (Req 11.9).
 *
 * Presentation uses the shared field, choice, toolbar and button classes (Req 19.7);
 * the visual layout lives in components.css.
 */
import { useEffect, useId, useState } from "react";
import { useSearchParams } from "react-router-dom";

import {
  addTopic,
  EMPTY_SELECTION,
  encode,
  isSelectionValid,
  isValidCalendarDate,
  removeTopic,
  selectionsEqual,
  validateDateRange,
  type FilterSelection,
} from "../../logic/filters/filterCodec";
import { sortTopicsByLabel, topicLabel } from "../../logic/format/sort";
import { listSorted, registryKey, remove, type TopicEntry, type TopicRegistryState } from "../../stores/topicRegistry";
import { buttonClassName } from "../Button";
import { FieldError, fieldErrorProps } from "../FieldError";
import { ManualTopicForm } from "../ManualTopicForm";
import { Notice } from "../Notice";
import { useAddressFilters, withoutFilterKeys } from "./useAddressFilters";

export const EMPTY_REGISTRY_MESSAGE =
  "Topics appear after your materials finish processing.";
export const COMPLETED_ONLY_NOTE =
  "The server does not yet produce completed attempts, so turning this on can return no data.";
export const DROPPED_FILTERS_NOTICE = "Some address filters were ignored.";

export interface FilterPanelProps {
  registry: TopicRegistryState;
  onRegistryChange: (next: TopicRegistryState) => void;
  /** Called with the applied selection after the address was updated. */
  onApply: (selection: FilterSelection) => void;
  /** Called after the filters were reset and removed from the address. */
  onClear: () => void;
  /** Hides the topic selection for screens that do not filter by topic. */
  hideTopicSelection?: boolean;
}

export function FilterPanel({
  registry,
  onRegistryChange,
  onApply,
  onClear,
  hideTopicSelection = false,
}: FilterPanelProps) {
  const baseId = useId();
  const sinceId = `${baseId}-since`;
  const untilId = `${baseId}-until`;
  const completedId = `${baseId}-completed`;
  const noteId = `${baseId}-completed-note`;

  const [, setSearchParams] = useSearchParams();
  const { selection: addressSelection, droppedKeys } = useAddressFilters();

  const [draft, setDraft] = useState<FilterSelection>(addressSelection);
  const [capMessage, setCapMessage] = useState<string | null>(null);
  const [showManualForm, setShowManualForm] = useState(false);

  // Re-initialize the controls when the address changes from outside (back, forward, link).
  useEffect(() => {
    setDraft((current) => (selectionsEqual(current, addressSelection) ? current : addressSelection));
    setCapMessage(null);
    // `addressSelection` is memoized on the address text, so it changes only with the address.
  }, [addressSelection]);

  const endDateError = validateDateRange(draft.since, draft.until);
  const canApply = endDateError === null && isSelectionValid(draft);

  // Registry entries plus selected ids the registry does not know, labelled by id (Req 11.8).
  const known = new Set(Array.from(registry.entries.keys()));
  const unknownSelected: TopicEntry[] = draft.topicIds
    .filter((id) => !known.has(registryKey(id)))
    .map((id) => ({ id, name: null, source: "response" as const }));
  const topicRows = sortTopicsByLabel([...listSorted(registry), ...unknownSelected]);
  const selectedKeys = new Set(draft.topicIds.map(registryKey));

  function toggleTopic(id: string, checked: boolean): void {
    if (!checked) {
      setDraft((current) => removeTopic(current, id));
      setCapMessage(null);
      return;
    }
    const result = addTopic(draft, id);
    if (!result.ok) {
      setCapMessage(result.message);
      return;
    }
    setCapMessage(null);
    setDraft(result.selection);
  }

  function removeFromRegistry(id: string): void {
    onRegistryChange(remove(registry, id));
    setDraft((current) => removeTopic(current, id));
    setCapMessage(null);
  }

  function setDate(field: "since" | "until", value: string): void {
    const date = value !== "" && isValidCalendarDate(value) ? value : null;
    setDraft((current) => ({ ...current, [field]: date }));
  }

  function handleApply(): void {
    if (!canApply) return;
    const applied: FilterSelection = { ...draft, topicIds: [...draft.topicIds] };
    setSearchParams((previous) => {
      const next = withoutFilterKeys(previous);
      for (const [key, value] of Object.entries(encode(applied))) next.set(key, value);
      return next;
    });
    onApply(applied);
  }

  function handleClear(): void {
    setDraft(EMPTY_SELECTION);
    setCapMessage(null);
    setSearchParams((previous) => withoutFilterKeys(previous));
    onClear();
  }

  return (
    <section aria-label="Filters" data-testid="filter-panel" className="card filter-panel">
      {droppedKeys.length > 0 ? (
        <Notice variant="warning" role="status" data-testid="filter-dropped-notice">
          {DROPPED_FILTERS_NOTICE}
        </Notice>
      ) : null}

      {hideTopicSelection ? null : (
        <fieldset data-testid="filter-topics" className="fieldset filter-panel__topics">
          <legend className="fieldset__legend">Topics</legend>
          {topicRows.length === 0 ? (
            <p data-testid="filter-empty-registry" className="field__description">
              {EMPTY_REGISTRY_MESSAGE}
            </p>
          ) : (
            <ul className="filter-panel__topic-list">
              {topicRows.map((entry) => {
                const controlId = `${baseId}-topic-${registryKey(entry.id)}`;
                return (
                  <li key={registryKey(entry.id)} className="choice filter-panel__topic">
                    <input
                      id={controlId}
                      type="checkbox"
                      checked={selectedKeys.has(registryKey(entry.id))}
                      onChange={(e) => toggleTopic(entry.id, e.target.checked)}
                    />
                    <label htmlFor={controlId} className="filter-panel__topic-label">
                      {topicLabel(entry)}
                    </label>
                    {entry.source === "manual" ? (
                      <button
                        type="button"
                        className={buttonClassName({ variant: "quiet" })}
                        onClick={() => removeFromRegistry(entry.id)}
                      >
                        {`Remove ${topicLabel(entry)}`}
                      </button>
                    ) : null}
                  </li>
                );
              })}
            </ul>
          )}
          {capMessage !== null ? (
            <p role="alert" data-testid="filter-cap-message" className="field__error">
              {capMessage}
            </p>
          ) : null}
          {showManualForm ? (
            <ManualTopicForm
              registry={registry}
              onRegistryChange={onRegistryChange}
              onAdded={() => setShowManualForm(false)}
              onCancel={() => setShowManualForm(false)}
            />
          ) : (
            <div className="action-cluster">
              <button
                type="button"
                className={buttonClassName({ variant: "secondary" })}
                onClick={() => setShowManualForm(true)}
              >
                Add topic by id
              </button>
            </div>
          )}
        </fieldset>
      )}

      <div className="filter-panel__dates">
        <div className="field">
          <label htmlFor={sinceId} className="field__label">
            Start date
          </label>
          <input
            id={sinceId}
            type="date"
            className="input"
            value={draft.since ?? ""}
            onChange={(e) => setDate("since", e.target.value)}
          />
        </div>
        <div className="field">
          <label htmlFor={untilId} className="field__label">
            End date
          </label>
          <input
            id={untilId}
            type="date"
            className="input"
            value={draft.until ?? ""}
            onChange={(e) => setDate("until", e.target.value)}
            {...fieldErrorProps(untilId, endDateError)}
          />
          <FieldError controlId={untilId} message={endDateError} />
        </div>
      </div>
      <div className="field">
        <div className="choice">
          <input
            id={completedId}
            type="checkbox"
            checked={draft.completedOnly}
            aria-describedby={noteId}
            onChange={(e) => setDraft((current) => ({ ...current, completedOnly: e.target.checked }))}
          />
          <label htmlFor={completedId} className="filter-panel__topic-label">
            Completed attempts only
          </label>
        </div>
        <p id={noteId} data-testid="filter-completed-note" className="field__description">
          {COMPLETED_ONLY_NOTE}
        </p>
      </div>

      <div className="action-cluster">
        <button
          type="button"
          className={buttonClassName({ variant: "primary" })}
          onClick={handleApply}
          disabled={!canApply}
        >
          Apply filters
        </button>
        <button type="button" className={buttonClassName({ variant: "secondary" })} onClick={handleClear}>
          Clear filters
        </button>
      </div>
    </section>
  );
}
