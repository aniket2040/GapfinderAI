/**
 * Pure helpers for the Gap_Report_View (Req 10.2-10.5, 10.7, 10.8).
 *
 * The backend returns the nested gap report parts (`topics`, `recommendations`,
 * `cross_topic_patterns`, `conceptual_gaps`, `misconceptions`) as untyped JSON objects, so
 * every reader here checks the type of each key and falls back to a neutral value. Nothing
 * throws, nothing mutates its input.
 */
import type { CitationPreview } from "@gapfinder/api-client";

import { normalizeLevel, type LevelKey } from "../../components/LevelBadge/LevelBadge";
import { formatPercentOneDecimal } from "../format/percent";

/** Text for a missing score (Req 10.2, 10.3, 10.8). */
export const NO_SCORE_TEXT = "No score yet";
/** Group order of the topic list (Req 10.3). */
export const LEVEL_GROUP_ORDER: readonly LevelKey[] = ["weak", "medium", "strong", "insufficient_data"];

export const FROM_STORED_REPORT = "From stored report";
export const COMPUTED_NOW = "Computed now";

type Json = unknown;
type JsonRecord = Record<string, Json>;

function isRecord(value: Json): value is JsonRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function str(value: Json): string | null {
  return typeof value === "string" ? value : null;
}

function num(value: Json): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function records(value: Json): JsonRecord[] {
  return Array.isArray(value) ? (value as Json[]).filter(isRecord) : [];
}

function strings(value: Json): string[] {
  return Array.isArray(value) ? (value as Json[]).filter((v): v is string => typeof v === "string") : [];
}

/** Score percentage with one decimal, or "No score yet" when null (Req 10.2, 10.3, 10.8). */
export function formatScoreOrNone(value: number | null | undefined): string {
  return formatPercentOneDecimal(value, NO_SCORE_TEXT);
}

/** Req 10.5: "From stored report" for `cache`, "Computed now" for `computed` and `uncached`. */
export function cacheSourceLabel(source: string | null | undefined): string {
  return source === "cache" ? FROM_STORED_REPORT : COMPUTED_NOW;
}

// ---------------------------------------------------------------------------
// Topics (Req 10.3)
// ---------------------------------------------------------------------------

export interface GapTopicView {
  id: string;
  name: string | null;
  level: LevelKey;
  scorePct: number | null;
  explanation: string;
}

export function parseGapTopics(topics: readonly unknown[] | null | undefined): GapTopicView[] {
  const out: GapTopicView[] = [];
  for (const raw of records(topics)) {
    const id = str(raw.topic_id);
    if (id === null) continue;
    out.push({
      id,
      name: str(raw.topic_name),
      level: normalizeLevel(str(raw.level)),
      scorePct: num(raw.score_pct),
      explanation: str(raw.explanation) ?? "",
    });
  }
  return out;
}

export interface GapTopicGroup {
  level: LevelKey;
  topics: GapTopicView[];
}

/** Groups in the order weak, medium, strong, insufficient data. Empty groups are omitted. */
export function groupTopicsByLevel(topics: readonly GapTopicView[]): GapTopicGroup[] {
  return LEVEL_GROUP_ORDER.map((level) => ({ level, topics: topics.filter((t) => t.level === level) })).filter(
    (group) => group.topics.length > 0,
  );
}

// ---------------------------------------------------------------------------
// Recommendations (Req 10.4)
// ---------------------------------------------------------------------------

export type PriorityLabel = "high" | "medium" | "low";

export interface RecommendationView {
  key: string;
  priority: PriorityLabel;
  priorityScore: number;
  title: string;
  description: string;
  reason: string;
  citations: CitationPreview[];
}

function toPriority(value: Json): PriorityLabel {
  return value === "high" || value === "medium" || value === "low" ? value : "low";
}

export function parseCitations(value: Json): CitationPreview[] {
  return records(value).map((c) => ({
    document_id: str(c.document_id),
    file_name: str(c.file_name),
    chunk_index: num(c.chunk_index),
    snippet: str(c.snippet),
  }));
}

export function parseRecommendations(items: readonly unknown[] | null | undefined): RecommendationView[] {
  return records(items).map((raw, index) => ({
    key: str(raw.id) ?? `rec-${index}`,
    priority: toPriority(raw.priority),
    priorityScore: num(raw.priority_score) ?? 0,
    title: str(raw.title) ?? "",
    description: str(raw.description) ?? "",
    reason: str(raw.reason) ?? "",
    citations: parseCitations(raw.citations),
  }));
}

/** Descending `priorityScore` (Req 10.4). Stable for equal scores, input unchanged. */
export function sortRecommendations<T extends { priorityScore: number }>(items: readonly T[]): T[] {
  return items
    .map((item, index) => ({ item, index }))
    .sort((a, b) => b.item.priorityScore - a.item.priorityScore || a.index - b.index)
    .map((x) => x.item);
}

// ---------------------------------------------------------------------------
// Topic detail (Req 10.7)
// ---------------------------------------------------------------------------

export interface MisconceptionView {
  description: string;
  severity: string | null;
  correction: string | null;
  citations: CitationPreview[];
}

export function parseMisconceptions(items: readonly unknown[] | null | undefined): MisconceptionView[] {
  return records(items).map((raw) => ({
    description: str(raw.description) ?? "",
    severity: str(raw.severity),
    correction: str(raw.correction),
    citations: parseCitations(raw.citations),
  }));
}

export interface PatternView {
  description: string;
  topicNames: string[];
}

export function parsePatterns(items: readonly unknown[] | null | undefined): PatternView[] {
  return records(items).map((raw) => ({
    description: str(raw.description) ?? "",
    topicNames: strings(raw.topic_names),
  }));
}

export interface ConceptualGapView {
  description: string;
  explanation: string | null;
}

export function parseConceptualGaps(items: readonly unknown[] | null | undefined): ConceptualGapView[] {
  return records(items).map((raw) => ({
    description: str(raw.description) ?? "",
    explanation: str(raw.explanation),
  }));
}

export interface TopicDetailView {
  name: string | null;
  level: LevelKey;
  scorePct: number | null;
  misconceptions: MisconceptionView[];
}

/** Reads the `topic` object of a topic detail response. */
export function parseTopicDetail(topic: unknown): TopicDetailView {
  const raw = isRecord(topic) ? topic : {};
  return {
    name: str(raw.topic_name),
    level: normalizeLevel(str(raw.level)),
    scorePct: num(raw.score_pct),
    misconceptions: parseMisconceptions(Array.isArray(raw.misconceptions) ? (raw.misconceptions as unknown[]) : []),
  };
}

/** The `code` of a thrown error, or `undefined`. */
export function errorCode(err: unknown): string | undefined {
  if (typeof err !== "object" || err === null) return undefined;
  const code = (err as { code?: unknown }).code;
  return typeof code === "string" ? code : undefined;
}
