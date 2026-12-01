/** Plan activity grouping by scheduled date (Requirement 12.7). Pure. */

export const UNSCHEDULED_LABEL = "Unscheduled";

export interface ActivityGroup<A> {
  /** Calendar date `YYYY-MM-DD`, or `null` for the Unscheduled group. */
  date: string | null;
  /** The date itself for scheduled groups (formatted by the UI), or "Unscheduled". */
  label: string;
  activities: A[];
}

/**
 * Groups activities by `scheduled_date` in ascending date order, followed by
 * one "Unscheduled" group (when any activity has no date). Activities keep
 * their input order within a group. The output is a partition of the input.
 */
export function groupActivities<A extends { scheduled_date?: string | null }>(
  activities: readonly A[],
): ActivityGroup<A>[] {
  const byDate = new Map<string, A[]>();
  const unscheduled: A[] = [];

  for (const activity of activities) {
    const date = activity.scheduled_date;
    if (typeof date === "string" && date !== "") {
      const bucket = byDate.get(date);
      if (bucket) bucket.push(activity);
      else byDate.set(date, [activity]);
    } else {
      unscheduled.push(activity);
    }
  }

  // ISO calendar dates order correctly as strings.
  const groups: ActivityGroup<A>[] = [...byDate.keys()]
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))
    .map((date) => ({ date, label: date, activities: byDate.get(date) as A[] }));

  if (unscheduled.length > 0) {
    groups.push({ date: null, label: UNSCHEDULED_LABEL, activities: unscheduled });
  }
  return groups;
}
