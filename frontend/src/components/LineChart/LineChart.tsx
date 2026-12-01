/**
 * LineChart: hand-written SVG line chart of score percentages.
 *
 * One point per attempt in chronological order, an optional horizontal
 * reference line, and a text summary rendered next to the SVG so the data is
 * available as text too. All non-text chart elements use colors with at least
 * 3:1 contrast against the white chart background, and all text at least
 * 4.5:1. Fewer than 2 points shows the available point (if any) and a note.
 *
 * Requirements: 14.6, 14.7, 14.8, 17.8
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

/** Colors on a white background. Contrast ratios: see comments. */
export const CHART_COLORS = {
  background: "#ffffff",
  line: "#1d4ed8", // 6.7:1
  point: "#1d4ed8", // 6.7:1
  reference: "#b91c1c", // 6.5:1
  axis: "#595959", // 7.0:1
  grid: "#767676", // 4.5:1 (axis tick marks)
  text: "#1f2937", // 14.7:1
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
    <figure style={{ margin: 0 }} data-testid="line-chart">
      <svg
        role="img"
        aria-labelledby={`${titleId} ${descId}`}
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        width="100%"
        style={{ maxWidth: WIDTH, height: "auto", background: CHART_COLORS.background, display: "block" }}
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
              stroke={CHART_COLORS.grid}
              strokeWidth={1}
            />
            <text
              x={MARGIN.left - 8}
              y={yFor(t)}
              textAnchor="end"
              dominantBaseline="middle"
              fontSize={12}
              fill={CHART_COLORS.text}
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
          stroke={CHART_COLORS.axis}
          strokeWidth={1}
        />
        <line
          x1={MARGIN.left}
          x2={MARGIN.left + PLOT_W}
          y1={MARGIN.top + PLOT_H}
          y2={MARGIN.top + PLOT_H}
          stroke={CHART_COLORS.axis}
          strokeWidth={1}
        />

        {hasReference && (
          <g data-testid="line-chart-reference">
            <line
              x1={MARGIN.left}
              x2={MARGIN.left + PLOT_W}
              y1={yFor(referenceValue)}
              y2={yFor(referenceValue)}
              stroke={CHART_COLORS.reference}
              strokeWidth={2}
              strokeDasharray="6 4"
            />
            <text
              x={MARGIN.left + PLOT_W}
              y={yFor(referenceValue) - 4}
              textAnchor="end"
              fontSize={12}
              fill={CHART_COLORS.reference}
            >
              Target {formatPercentOneDecimal(referenceValue)}
            </text>
          </g>
        )}

        {count >= 2 && (
          <path d={path} fill="none" stroke={CHART_COLORS.line} strokeWidth={2} data-testid="line-chart-path" />
        )}
        {coords.map((c) => (
          <circle
            key={`${c.p.attempt_id}-${c.p.at}`}
            cx={c.x}
            cy={c.y}
            r={4}
            fill={CHART_COLORS.point}
            stroke={CHART_COLORS.background}
            strokeWidth={1}
            data-testid="line-chart-point"
          />
        ))}
      </svg>

      <figcaption>
        <p style={{ margin: "0.5rem 0 0", color: CHART_COLORS.text }}>{summary}</p>
        {count < 2 && (
          <p role="note" style={{ margin: "0.25rem 0 0", color: CHART_COLORS.text }}>
            {MIN_POINTS_NOTE}
          </p>
        )}
        {count > 0 && (
          <ol aria-label={`${label} scores by attempt`} style={{ margin: "0.25rem 0 0", color: CHART_COLORS.text }}>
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
