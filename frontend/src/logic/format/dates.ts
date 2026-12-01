/** Date and time formatting in the browser's local time zone. Pure. */

const DATE_TIME_OPTIONS: Intl.DateTimeFormatOptions = {
  year: "numeric",
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
};

const DATE_OPTIONS: Intl.DateTimeFormatOptions = {
  year: "numeric",
  month: "short",
  day: "numeric",
};

const DATE_ONLY = /^(\d{4})-(\d{2})-(\d{2})$/;

/**
 * Formats an ISO 8601 timestamp as date and time in the local time zone.
 * Returns the input unchanged when it cannot be parsed. `locale` and
 * `timeZone` are injectable for tests; by default the browser's are used.
 */
export function formatLocalDateTime(iso: string, locale?: string, timeZone?: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return new Intl.DateTimeFormat(locale, { ...DATE_TIME_OPTIONS, timeZone }).format(date);
}

/**
 * Formats a calendar date (`YYYY-MM-DD`) without shifting it across time
 * zones. A full timestamp is formatted in the local time zone. Unparseable
 * input is returned unchanged.
 */
export function formatLocalDate(value: string, locale?: string, timeZone?: string): string {
  const match = DATE_ONLY.exec(value);
  if (match) {
    const [, y, m, d] = match;
    const utc = new Date(Date.UTC(Number(y), Number(m) - 1, Number(d)));
    if (Number.isNaN(utc.getTime())) return value;
    return new Intl.DateTimeFormat(locale, { ...DATE_OPTIONS, timeZone: "UTC" }).format(utc);
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat(locale, { ...DATE_OPTIONS, timeZone }).format(date);
}
