/**
 * Level badge (Req 17.7): shows a Level with a fixed text label in addition to color.
 * The backend sends levels as strings; any value other than weak, medium or strong
 * is shown as "Insufficient data".
 */
import type { CSSProperties } from "react";

export type LevelKey = "weak" | "medium" | "strong" | "insufficient_data";

export const LEVEL_LABELS: Readonly<Record<LevelKey, string>> = {
  weak: "Weak",
  medium: "Medium",
  strong: "Strong",
  insufficient_data: "Insufficient data",
};

/** Text and fill colors with a contrast ratio of at least 4.5:1 (Req 17.8). */
const LEVEL_COLORS: Readonly<Record<LevelKey, { color: string; background: string }>> = {
  weak: { color: "#8a1c1c", background: "#fde8e8" },
  medium: { color: "#6b4a00", background: "#fff4d6" },
  strong: { color: "#14532d", background: "#def5e5" },
  insufficient_data: { color: "#37474f", background: "#eceff1" },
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
  const { color, background } = LEVEL_COLORS[key];
  const style: CSSProperties = {
    display: "inline-block",
    padding: "0.125rem 0.5rem",
    borderRadius: "0.25rem",
    border: `1px solid ${color}`,
    color,
    background,
    fontWeight: 600,
  };
  return (
    <span data-level={key} style={style}>
      {LEVEL_LABELS[key]}
    </span>
  );
}
