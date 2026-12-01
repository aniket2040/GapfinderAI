/** Percentage formatting. Pure. Values are already percentages (0-100). */

export const NOT_AVAILABLE = "Not available";

function isNumber(value: number | null | undefined): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/** One-decimal percentage, e.g. 72.456 -> "72.5%". Missing values give `fallback`. */
export function formatPercentOneDecimal(value: number | null | undefined, fallback: string = NOT_AVAILABLE): string {
  return isNumber(value) ? `${value.toFixed(1)}%` : fallback;
}

/** Whole-number percentage, e.g. 72.5 -> "73%". Missing values give `fallback`. */
export function formatPercentWhole(value: number | null | undefined, fallback: string = NOT_AVAILABLE): string {
  return isNumber(value) ? `${Math.round(value)}%` : fallback;
}
