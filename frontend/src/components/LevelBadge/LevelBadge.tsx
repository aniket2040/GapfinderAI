/**
 * Level badge (Req 17.7): shows a Level with a fixed text label in addition to color.
 * The backend sends levels as strings; any value other than weak, medium or strong
 * is shown as "Insufficient data". Styling reuses the shared `.badge` class.
 */
import { cx } from "../classNames";

export type LevelKey = "weak" | "medium" | "strong" | "insufficient_data";

export const LEVEL_LABELS: Readonly<Record<LevelKey, string>> = {
  weak: "Weak",
  medium: "Medium",
  strong: "Strong",
  insufficient_data: "Insufficient data",
};

export function normalizeLevel(level: string | null | undefined): LevelKey {
  return level === "weak" || level === "medium" || level === "strong" ? level : "insufficient_data";
}

export function levelLabel(level: string | null | undefined): string {
  return LEVEL_LABELS[normalizeLevel(level)];
}

export interface LevelBadgeProps {
  level: string | null | undefined;
}

export function LevelBadge({ level }: LevelBadgeProps) {
  const key = normalizeLevel(level);
  // Colors come from the `.badge--level-*` classes (components.css); the text label always shows.
  return (
    <span className={cx("badge", `badge--level-${key}`)} data-level={key}>
      {LEVEL_LABELS[key]}
    </span>
  );
}
