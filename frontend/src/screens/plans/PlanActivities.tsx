/**
 * Plan activities grouped by scheduled date (Req 12.7) with the completion controls
 * (Req 12.9, 12.10, 12.11, 12.15).
 *
 * Groups come from `groupActivities`: ascending dates, then one "Unscheduled" group. Each
 * activity shows topic name, type, title, description, estimated minutes, status and Citations.
 * Completion controls render only when `canComplete` is true (the plan is `active`) and only
 * for activities that are not completed yet.
 */
import { useId, type FormEvent } from "react";
import type { Activity, CitationPreview } from "@gapfinder/api-client";

import { Button } from "../../components/Button/Button";
import { Citations } from "../../components/Citations";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
import { formatLocalDate } from "../../logic/format/dates";
import { groupActivities } from "../../logic/plans/groupActivities";
import { MAX_COMPLETION_NOTES_LENGTH, type ActivityCompletionErrors } from "../../logic/validators/planForm";

export interface CompletionDraft {
  activityId: string;
  minutes: string;
  notes: string;
  errors: ActivityCompletionErrors;
}

export interface PlanActivitiesProps {
  activities: readonly Activity[];
  /** True while the plan is `active`. Otherwise no completion control is shown (Req 12.15). */
  canComplete: boolean;
  /** True while a plan request is in flight; disables the completion controls. */
  locked: boolean;
  draft: CompletionDraft | null;
  /** Field errors from the server for the open draft. */
  serverErrors: ActivityCompletionErrors;
  topicName: (activity: Activity) => string;
  onOpen: (activityId: string) => void;
  onCancel: () => void;
  onDraftChange: (draft: CompletionDraft) => void;
  onSubmit: () => void;
}

/** Status shown for an activity: a completed activity is always "completed". */
export function activityStatus(activity: Pick<Activity, "status" | "completed">): string {
  return activity.completed ? "completed" : activity.status;
}

function activityStatusLabel(status: string): string {
  return status;
}

export function PlanActivities(props: PlanActivitiesProps) {
  const { activities, canComplete, locked, draft, serverErrors, topicName, onOpen, onCancel, onDraftChange, onSubmit } =
    props;
  const baseId = useId();
  const groups = groupActivities(activities);

  if (groups.length === 0) return <p data-testid="plan-no-activities">This plan has no activities.</p>;

  return (
    <div className="plan-activities" data-testid="plan-activities">
      {groups.map((group) => (
        <section
          key={group.date ?? "unscheduled"}
          className="plan-activity-group"
          aria-label={group.date === null ? group.label : formatLocalDate(group.date)}
          data-testid="plan-activity-group"
          data-group={group.date ?? "unscheduled"}
        >
          <div className="plan-activity-group__header">
            <h3>{group.date === null ? group.label : formatLocalDate(group.date)}</h3>
            <p>{group.date === null ? "Choose a time that works for you." : `${group.activities.length} ${group.activities.length === 1 ? "activity" : "activities"}`}</p>
          </div>
          <ul className="plan-activity-group__list">
            {group.activities.map((activity) => {
              const status = activityStatus(activity);
              const open = draft !== null && draft.activityId === activity.id;
              const controlBase = `${baseId}-${activity.id}`;
              const minutesError = open ? draft.errors.actualMinutes ?? serverErrors.actualMinutes : undefined;
              const notesError = open ? draft.errors.notes ?? serverErrors.notes : undefined;
              return (
                <li key={activity.id} className="plan-activity" data-testid="plan-activity" data-activity-id={activity.id}>
                  <article className="card plan-activity__card">
                    <div className="plan-activity__header">
                      <div>
                        <p className="plan-activity__eyebrow">{`${topicName(activity)} · ${activity.activity_type}`}</p>
                        <h4 data-testid="plan-activity-title">{activity.title}</h4>
                      </div>
                      <span className={`badge plan-activity__status plan-activity__status--${status}`} data-testid="plan-activity-status">
                        {activityStatusLabel(status)}
                      </span>
                    </div>
                    {activity.description ? <p className="plan-activity__description">{activity.description}</p> : null}
                    <p className="plan-activity__meta">{`${activity.estimated_minutes} minutes estimated`}</p>
                    <Citations citations={activity.citations as unknown as CitationPreview[] | undefined} />

                    {canComplete && status !== "completed" ? (
                      open ? (
                        <form
                          className="plan-completion-form"
                          aria-label={`Complete ${activity.title}`}
                          noValidate
                          onSubmit={(event: FormEvent<HTMLFormElement>) => {
                            event.preventDefault();
                            if (!locked) onSubmit();
                          }}
                        >
                          <div className="field">
                            <label className="field__label" htmlFor={`${controlBase}-minutes`}>Actual minutes (optional, 0 to 1440)</label>
                            <input
                              className="input"
                              id={`${controlBase}-minutes`}
                              type="text"
                              inputMode="numeric"
                              autoComplete="off"
                              value={draft.minutes}
                              disabled={locked}
                              onChange={(e) => onDraftChange({ ...draft, minutes: e.target.value })}
                              {...fieldErrorProps(`${controlBase}-minutes`, minutesError)}
                            />
                            <FieldError controlId={`${controlBase}-minutes`} message={minutesError} />
                          </div>
                          <div className="field">
                            <label className="field__label" htmlFor={`${controlBase}-notes`}>
                              {`Notes (optional, at most ${MAX_COMPLETION_NOTES_LENGTH} characters)`}
                            </label>
                            <textarea
                              className="textarea"
                              id={`${controlBase}-notes`}
                              value={draft.notes}
                              disabled={locked}
                              onChange={(e) => onDraftChange({ ...draft, notes: e.target.value })}
                              {...fieldErrorProps(`${controlBase}-notes`, notesError)}
                            />
                            <FieldError controlId={`${controlBase}-notes`} message={notesError} />
                          </div>
                          <div className="action-cluster">
                            <Button type="submit" disabled={locked}>Confirm completion</Button>
                            <Button type="button" variant="quiet" onClick={onCancel} disabled={locked}>Cancel</Button>
                          </div>
                        </form>
                      ) : (
                        <div className="plan-activity__actions">
                          <Button
                            type="button"
                            variant="secondary"
                            onClick={() => onOpen(activity.id)}
                            disabled={locked}
                            aria-label={`Mark ${activity.title} complete`}
                          >
                            Mark complete
                          </Button>
                        </div>
                      )
                    ) : null}
                  </article>
                </li>
              );
            })}
          </ul>
        </section>
      ))}
    </div>
  );
}
