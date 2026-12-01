/** Remaining attempt time (Requirement 9.12). Pure; the clock is passed in. */

/** The displayed value must be refreshed at least this often (spec: every 60 s). */
export const REMAINING_TIME_REFRESH_MS = 30_000;

const MS_PER_MINUTE = 60_000;

function toMillis(value: string | number | Date): number {
  if (typeof value === "number") return value;
  return (value instanceof Date ? value : new Date(value)).getTime();
}

/**
 * Whole minutes remaining until `expiresAt`, rounded up, never negative.
 * Returns 0 when `expiresAt` is at or before `now`, or when either value
 * cannot be interpreted as a point in time.
 */
export function remainingMinutes(expiresAt: string | number | Date, now: number | Date): number {
  const remainingMs = toMillis(expiresAt) - toMillis(now);
  if (!Number.isFinite(remainingMs) || remainingMs <= 0) return 0;
  return Math.ceil(remainingMs / MS_PER_MINUTE);
}

/** True when no time remains, i.e. `remainingMinutes` is 0. */
export function hasExpired(expiresAt: string | number | Date, now: number | Date): boolean {
  return remainingMinutes(expiresAt, now) === 0;
}
