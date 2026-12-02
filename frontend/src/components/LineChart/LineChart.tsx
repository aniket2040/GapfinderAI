/**
 * LineChart: hand-written SVG line chart of score percentages.
 *
 * One point per attempt in chronological order, an optional horizontal
 * reference line, and a text summary rendered next to the SVG so the data is
 * available as text too. Colors, stroke widths of the chrome and type sizes come
 * from the `.line-chart*` classes in components.css, which use the design tokens
 * (all non-text chart elements at least 3:1 and all text at least 4.5:1 against
 * the white chart surface). Only the computed geometry (coordinates, path data,
 * viewBox) stays in the markup. Fewer than 2 points shows the available point
 * (if any) and a note.
 *
 * Requirements: 14.6, 14.7, 14.8, 17.8, 19.8
 */
import { useId } from "react";
import type { ScorePoint } from "@gapfinder/api-client";

import { formatLocalDate } from "../../logic/format/dates";
import { formatPercentOneDecimal } from "../../logic/format/percent";

export interface LineChartProps {
  points: ScorePoint[];
  /** Horizontal reference line value (a percentage, 0-100). */
  referenceValue?: number;
  /** Accessible name of the chart, e.g. "Overall score". */
  label: string;
}

/**
 * Reference values of the chart palette on a white background. The rendered colors come from
 * the CSS tokens (`--color-action`, `--color-danger`, `--color-text-muted`,
 * `--color-border-strong`, `--color-text`); these constants document the same palette for
 * consumers that need literal values.
 */
export const CHART_COLORS = {
  background: "#ffffff",
  line: "#191918", // --color-action, 17.6:1
  point: "#191918", // --color-action, 17.6:1
  reference: "#a33131", // --color-danger, 6.9:1
  axis: "#66645f", // --color-text-muted, 5.9:1
  grid: "#8f8d86", // --color-border-strong, 3.3:1 (axis tick marks)
  text: "#191918", // --color-text, 17.6:1
} as const;

export const MIN_POINTS_NOTE = "At least 2 attempts are needed to show a trend.";

const WIDTH = 600;
const HEIGHT = 240;
const MARGIN = { top: 16, right: 16, bottom: 28, left: 44 };
const PLOT_W = WIDTH - MARGIN.left - MARGIN.right;
const PLOT_H = HEIGHT - MARGIN.top - MARGIN.bottom;
const Y_TICKS = [0, 25, 50, 75, 100];

function clampPct(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(100, Math.max(0, value));
}

/** Returns a copy of `points` in ascending order of time. Stable for ties. */
export function sortChronologically(points: readonly ScorePoint[]): ScorePoint[] {
  return points
    .map((p, i) => ({ p, i, t: new Date(p.at).getTime() }))
    .sort((a, b) => {
      const ta = Number.isNaN(a.t) ? Number.POSITIVE_INFINITY : a.t;
      const tb = Number.isNaN(b.t) ? Number.POSITIVE_INFINITY : b.t;
      if (ta === tb) return a.i - b.i;
      return ta < tb ? -1 : 1;
    })
    .map((x) => x.p);
}

function yFor(pct: number): number {
  return MARGIN.top + PLOT_H * (1 - clampPct(pct) / 100);
}

function xFor(index: number, count: number): number {
  if (count <= 1) return MARGIN.left + PLOT_W / 2;
  return MARGIN.left + (PLOT_W * index) / (count - 1);
}

function summarize(label: string, sorted: ScorePoint[], referenceValue: number | undefined): string {
  const count = sorted.length;
  const parts: string[] = [];
  if (count === 0) {
    parts.push(`${label}: no attempts yet.`);
  } else {
    const last = sorted[count - 1];
    parts.push(
      `${label}: ${count} ${count === 1 ? "attempt" : "attempts"}. Latest score ${formatPercentOneDecimal(last.score_pct)}.`,
    );
  }
  if (referenceValue !== undefined && Number.isFinite(referenceValue)) {
    parts.push(`Target ${formatPercentOneDecimal(referenceValue)}.`);
  }
  return parts.join(" ");
}

export function LineChart({ points, referenceValue, label }: LineChartProps) {
  const id = useId();
  const titleId = `${id}-title`;
  const descId = `${id}-desc`;

  const sorted = sortChronologically(points);
  const count = sorted.length;
  const hasReference = referenceValue !== undefined && Number.isFinite(referenceValue);
  const summary = summarize(label, sorted, referenceValue);

  const coords = sorted.map((p, i) => ({ x: xFor(i, count), y: yFor(p.score_pct), p }));
  const path = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)} ${c.y.toFixed(1)}`).join(" ");

  return (
    <figure className="line-chart" data-testid="line-chart">
      <svg
        role="img"
        aria-labelledby={`${titleId} ${descId}`}
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        width="100%"
        className="line-chart__svg"
      >
        <title id={titleId}>{label}</title>
        <desc id={descId}>{summary}</desc>

        {Y_TICKS.map((t) => (
          <g key={t}>
            <line
              x1={MARGIN.left - 4}
              x2={MARGIN.left}
              y1={yFor(t)}
              y2={yFor(t)}
              className="line-chart__tick"
            />
            <text
              x={MARGIN.left - 8}
              y={yFor(t)}
              textAnchor="end"
              dominantBaseline="middle"
              className="line-chart__text"
            >
              {t}%
            </text>
          </g>
        ))}
        <line
          x1={MARGIN.left}
          x2={MARGIN.left}
          y1={MARGIN.top}
          y2={MARGIN.top + PLOT_H}
          className="line-chart__axis"
        />
        <line
          x1={MARGIN.left}
          x2={MARGIN.left + PLOT_W}
          y1={MARGIN.top + PLOT_H}
          y2={MARGIN.top + PLOT_H}
          className="line-chart__axis"
        />

        {hasReference && (
          <g data-testid="line-chart-reference">
            <line
              x1={MARGIN.left}
              x2={MARGIN.left + PLOT_W}
              y1={yFor(referenceValue)}
              y2={yFor(referenceValue)}
              className="line-chart__reference"
            />
            <text
              x={MARGIN.left + PLOT_W}
              y={yFor(referenceValue) - 4}
              textAnchor="end"
              className="line-chart__text line-chart__reference-label"
            >
              Target {formatPercentOneDecimal(referenceValue)}
            </text>
          </g>
        )}

        {count >= 2 && <path d={path} className="line-chart__line" data-testid="line-chart-path" />}
        {coords.map((c) => (
          <circle
            key={`${c.p.attempt_id}-${c.p.at}`}
            cx={c.x}
            cy={c.y}
            r={4}
            className="line-chart__point"
            data-testid="line-chart-point"
          />
        ))}
      </svg>

      <figcaption className="line-chart__caption">
        <p className="line-chart__summary">{summary}</p>
        {count < 2 && (
          <p role="note" className="line-chart__note">
            {MIN_POINTS_NOTE}
          </p>
        )}
        {count > 0 && (
          <ol aria-label={`${label} scores by attempt`} className="line-chart__scores">
            {sorted.map((p) => (
              <li key={`${p.attempt_id}-${p.at}`}>
                {formatLocalDate(p.at)}: {formatPercentOneDecimal(p.score_pct)}
              </li>
            ))}
          </ol>
        )}
      </figcaption>
    </figure>
  );
}

export default LineChart;
