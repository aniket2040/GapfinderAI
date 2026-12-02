/**
 * Request and response types for the GapFinder AI backend.
 *
 * Derived from the backend OpenAPI schema (`GET /openapi.json`). Names follow
 * docs/FRONTEND_INTEGRATION.md section 4. Fields the backend leaves as free-form
 * objects are `JsonObject`.
 */

export type Uuid = string;
/** ISO 8601 timestamp, e.g. `2025-05-01T09:30:00Z`. */
export type IsoDateTime = string;
/** Calendar date `YYYY-MM-DD`. */
export type IsoDate = string;

export type JsonPrimitive = string | number | boolean | null;
export type JsonValue = JsonPrimitive | JsonValue[] | { [key: string]: JsonValue };
export type JsonObject = { [key: string]: JsonValue };

export interface Activity {
  id: Uuid;
  plan_id?: Uuid | null;
  topic_id: Uuid;
  topic_name?: string | null;
  activity_type: ActivityType;
  kind: string;
  title: string;
  description: string;
  scheduled_date?: IsoDate | null;
  estimated_minutes: number;
  duration_minutes?: number | null;
  status: string;
  completed: boolean;
  completed_at?: IsoDateTime | null;
  notes?: string | null;
  revision: number;
  session_id?: string | null;
  activity_ref?: string | null;
  repetition?: number;
  citations?: JsonObject[];
}

export interface ActivityCompleteRequest {
  duration_minutes?: number | null;
  notes?: string | null;
}

export interface ActivityCompletionResponse {
  activity: Activity;
  plan_status: PlanStatus;
  pending_count: number;
  already_completed: boolean;
}

export type ActivityType = "study" | "review" | "practice";

export interface AggregatePrivacy {
  min_students_for_topic_stats: number;
  contains_individual_data?: boolean;
}

export interface AnalyticsFiltersEcho {
  topic_ids?: Uuid[] | null;
  since?: IsoDateTime | null;
  until?: IsoDateTime | null;
  completed_only?: boolean;
}

export interface AssistantAnswer {
  session_id: Uuid;
  question_message_id: Uuid;
  answer_message_id: Uuid;
  question: string;
  answer: string;
  citations: JsonObject[];
  confidence: number;
  answer_available: boolean;
  invalid_citations: number[];
  asked_at?: IsoDateTime | null;
  answered_at?: IsoDateTime | null;
}

export interface AnswerResult {
  question_id: Uuid;
  student_answer: string;
  submitted_at: IsoDateTime;
  score?: number | null;
  is_correct?: boolean | null;
  feedback?: string | null;
  confidence?: number | null;
  citations?: CitationPreview[];
  evaluated_at?: IsoDateTime | null;
}

export interface AnswerSubmitRequest {
  question_id: Uuid;
  answer: string;
}

export interface AnswerSubmitResponse {
  answer_id: Uuid;
  attempt_id: Uuid;
  question_id: Uuid;
  answer: string;
  submitted_at: IsoDateTime;
  evaluation_status: string;
  progress: AttemptProgress;
  updated: boolean;
}

export interface AttemptProgress {
  answered: number;
  total: number;
}

export interface Attempt {
  attempt_id: Uuid;
  quiz_id: Uuid;
  quiz_title: string;
  status: AttemptStatus;
  attempt_number?: number | null;
  started_at: IsoDateTime;
  completed_at?: IsoDateTime | null;
  expires_at?: IsoDateTime | null;
  end_reason?: string | null;
  questions?: QuestionPreview[];
  answered_question_ids?: Uuid[];
  progress: AttemptProgress;
  total_score?: number | null;
  results?: AnswerResult[] | null;
}

export type AttemptStatus = "in_progress" | "completed" | "abandoned";

export interface CacheStatus {
  cached: boolean;
  source: string;
  gap_report_id?: Uuid | null;
  generated_at?: IsoDateTime | null;
  expires_at?: IsoDateTime | null;
}

export interface CitationPreview {
  document_id?: Uuid | null;
  file_name?: string | null;
  chunk_index?: number | null;
  snippet?: string | null;
}

export interface ClassAnalytics {
  class_id: Uuid;
  generated_at: IsoDateTime;
  filters: AnalyticsFiltersEcho;
  has_data: boolean;
  students_enrolled: number;
  students_with_data: number;
  participation_pct: number;
  overall_score_pct?: number | null;
  overall_level: string;
  total_answers?: number | null;
  topics: ClassTopicModel[];
  topic_level_counts: Record<string, number>;
  suppressed_topics: number;
  privacy: AggregatePrivacy;
}

export interface ClassListResponse {
  classes: ClassInfo[];
  total: number;
  limit: number;
  offset: number;
}

export interface ClassReport {
  class_id: Uuid;
  class_name: string;
  generated_at: IsoDateTime;
  filters: AnalyticsFiltersEcho;
  has_data: boolean;
  summary: ReportSummaryModel;
  topic_mastery: ClassTopicModel[];
  common_weak_topics: CommonWeakTopicModel[];
  common_misconceptions: ReportMisconceptionModel[];
  include_flagged: boolean;
  flagged_students?: FlaggedStudentsSection | null;
  privacy: ReportPrivacy;
}

export interface ClassInfo {
  id: Uuid;
  teacher_id: Uuid;
  name: string;
  description?: string | null;
  student_count: number;
  created_at?: IsoDateTime | null;
  updated_at?: IsoDateTime | null;
}

export interface ClassTopicModel {
  topic_key: string;
  topic_name: string;
  students_with_data: number;
  suppressed: boolean;
  answered?: number | null;
  mean_score_pct?: number | null;
  level: string;
  mastery?: MasteryDistributionModel | null;
}

export interface CommonWeakTopicModel {
  topic_key: string;
  topic_name: string;
  students_with_data: number;
  weak_students: number;
  weak_share_pct: number;
  class_mean_score_pct: number;
  class_level: string;
  severity: string;
  misconceptions: MisconceptionModel[];
}

export interface CreateClassRequest {
  name: string;
  description?: string | null;
}

export interface DashboardFiltersEcho {
  topic_ids?: Uuid[] | null;
  since?: IsoDateTime | null;
  until?: IsoDateTime | null;
  completed_only?: boolean;
}

export type DifficultyLevel = "easy" | "medium" | "hard";

export type DocumentType = "syllabus" | "notes" | "past_paper";

/** One uploaded document with its processing status (`GET /api/materials`). */
export interface DocumentSummary {
  document_id: Uuid;
  status: UploadStatus;
  file_name: string;
  file_size: number;
  mime_type: string;
  document_type: DocumentType;
  /** Why processing failed; null unless `status` is `failed`. */
  processing_error?: string | null;
  uploaded_at: IsoDateTime;
  processed_at?: IsoDateTime | null;
}

export interface DocumentListResponse {
  documents: DocumentSummary[];
}
export interface DocumentUploadResponse {
  document_id: Uuid;
  processing_job_id: string;
  status: UploadStatus;
  file_name: string;
  file_size: number;
  mime_type: string;
  document_type: DocumentType;
  uploaded_at: IsoDateTime;
}

export interface EnrollRequest {
  student_ids?: Uuid[];
  emails?: string[];
}

export interface EnrollResponse {
  class_id: Uuid;
  outcomes: EnrollmentOutcomeResponse[];
  enrolled: number;
  already_enrolled: number;
  not_found: number;
  not_a_student: number;
}

export interface EnrollmentOutcomeResponse {
  reference: string;
  status: string;
  student_id?: Uuid | null;
}

export interface FlaggedStudentModel {
  student_id: Uuid;
  full_name: string;
  overall_score_pct: number;
  class_average_pct: number;
  gap_pct: number;
  gap_std_devs?: number | null;
  answered: number;
  weakest_topics: WeakTopicInfoModel[];
}

export interface FlaggedStudentsSection {
  contains_individual_data?: boolean;
  evaluated: boolean;
  reason?: string | null;
  students_enrolled: number;
  eligible_students: number;
  class_average_pct?: number | null;
  std_dev_pct?: number | null;
  min_gap_pct: number;
  min_std_devs: number;
  min_answers: number;
  students: FlaggedStudentModel[];
}

export interface GapAnalysisResponse {
  report: GapReportBody;
  cache: CacheStatus;
}

export interface GapReportBody {
  version: number;
  user_id: string;
  generated_at?: string | null;
  filters: GapReportFilters;
  has_data: boolean;
  summary: GapReportSummary;
  weak_topic_ids: string[];
  medium_topic_ids: string[];
  strong_topic_ids: string[];
  insufficient_topic_ids: string[];
  overall_trend?: JsonObject | null;
  topics: JsonObject[];
  cross_topic_patterns: JsonObject[];
  conceptual_gaps: JsonObject[];
  recommendations: JsonObject[];
  warnings: string[];
}

export interface GapReportFilters {
  topic_ids?: string[] | null;
  since?: string | null;
  until?: string | null;
  completed_only?: boolean;
}

export interface GapReportSummary {
  topics: number;
  answers: number;
  attempts: number;
  weak: number;
  medium: number;
  strong: number;
  insufficient_data: number;
  overall_score_pct?: number | null;
  misconceptions: number;
  cross_topic_patterns: number;
  conceptual_gaps: number;
  recommendations: number;
  high_priority_recommendations: number;
}

export interface GapTrendsResponse {
  generated_at: IsoDateTime;
  filters: GapReportFilters;
  topics: TopicTrend[];
  overall_trend?: JsonObject | null;
  warnings: string[];
}

export interface ImprovementSummaryModel {
  tracked_topics: number;
  significant_improvements: number;
  significant_declines: number;
  average_change_pct?: number | null;
  average_remaining_gap_pct?: number | null;
  most_improved_topic?: TopicRef | null;
  most_declined_topic?: TopicRef | null;
}

export interface InsightModel {
  type: string;
  severity: string;
  priority: number;
  topic_id?: Uuid | null;
  topic_name?: string | null;
  message: string;
  evidence: JsonObject;
}

export interface DashboardInsights {
  generated_at: IsoDateTime;
  filters: DashboardFiltersEcho;
  has_data: boolean;
  total: number;
  counts_by_severity: Record<string, number>;
  insights: InsightModel[];
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface MasteryDistributionModel {
  weak: number;
  medium: number;
  strong: number;
  weak_pct: number;
  medium_pct: number;
  strong_pct: number;
}

export interface Message {
  id: Uuid;
  session_id: Uuid;
  role: string;
  content: string;
  citations?: JsonObject[];
  timestamp?: IsoDateTime | null;
  metadata?: JsonObject;
}

export interface MessageListResponse {
  session_id: Uuid;
  messages: Message[];
}

export interface MessageRequest {
  question: string;
}

export interface MisconceptionModel {
  description: string;
  students_affected: number;
  occurrences: number;
  sources: string[];
}

export interface OverallSeries {
  points: ScorePoint[];
  trend: TrendInfo;
  baseline_pct?: number | null;
  current_pct?: number | null;
  change_pct?: number | null;
}

export interface OverviewAttention {
  needs_attention: number;
  stagnant: number;
}

export interface OverviewDistribution {
  total_topics: number;
  counts: Record<string, number>;
  percentages: Record<string, number>;
}

export interface OverviewPerformance {
  overall_score_pct?: number | null;
  total_answered: number;
  attempts: number;
  overall_baseline_pct?: number | null;
  overall_current_pct?: number | null;
  overall_change_pct?: number | null;
  overall_trend: TrendInfo;
}

export interface DashboardOverview {
  generated_at: IsoDateTime;
  filters: DashboardFiltersEcho;
  has_data: boolean;
  performance: OverviewPerformance;
  topic_distribution: OverviewDistribution;
  improvement: ImprovementSummaryModel;
  attention: OverviewAttention;
  study: StudySummary;
}

export interface PlanGenerateRequest {
  gap_report_id?: Uuid | null;
  time_available: number;
  exam_date?: IsoDate | null;
  start_date?: IsoDate | null;
  daily_minutes?: number | null;
}

export interface PlanListResponse {
  plans: PlanSummary[];
}

export interface PlanProgress {
  total: number;
  completed: number;
  pending: number;
}

export interface Plan {
  id: Uuid;
  user_id: Uuid;
  gap_report_id?: Uuid | null;
  status: PlanStatus;
  revision: number;
  total_minutes: number;
  estimated_completion_date?: IsoDate | null;
  created_at?: IsoDateTime | null;
  updated_at?: IsoDateTime | null;
  plan: JsonObject;
  activities: Activity[];
  progress: PlanProgress;
  warnings: string[];
  changes?: JsonObject | null;
}

export type PlanStatus = "active" | "completed" | "abandoned";

export interface PlanSummary {
  id: Uuid;
  gap_report_id?: Uuid | null;
  status: PlanStatus;
  revision: number;
  total_minutes: number;
  estimated_completion_date?: IsoDate | null;
  created_at?: IsoDateTime | null;
  updated_at?: IsoDateTime | null;
  exam_date?: string | null;
  topic_count: number;
  progress?: JsonObject | null;
}

export interface PlanUpdateRequest {
  gap_report_id?: Uuid | null;
  reanalyze?: boolean;
  time_available?: number | null;
  exam_date?: IsoDate | null;
  start_date?: IsoDate | null;
  daily_minutes?: number | null;
}

export interface QuestionPreview {
  id: Uuid;
  question_type: QuestionType;
  difficulty: DifficultyLevel;
  topic_id: Uuid;
  question_text: string;
  options?: Record<string, string> | null;
  citations?: CitationPreview[];
}

export type QuestionType = "multiple_choice" | "short_answer" | "true_false";

export interface QuizGenerateRequest {
  topic_ids: Uuid[];
  question_count: number;
  difficulty_distribution?: Record<string, number>;
  question_type_distribution?: Record<string, number>;
  proportional_coverage?: boolean;
  exclude_seen_questions?: boolean;
  title?: string | null;
}

export interface QuizGenerateResponse {
  quiz_id: Uuid;
  title: string;
  requested_question_count: number;
  generated_question_count: number;
  is_partial: boolean;
  warnings?: string[];
  questions?: QuestionPreview[];
  failed_slots?: SlotFailure[];
  skipped_topics?: SkippedTopicSummary[];
  source_document_ids?: Uuid[];
}

export interface RefreshRequest {
  refresh_token: string;
}

export interface RegisterRequest {
  email: string;
  password: string;
  full_name: string;
  role?: "student" | "teacher";
}

export interface ReportMisconceptionModel {
  description: string;
  students_affected: number;
  occurrences: number;
  sources: string[];
  topic_key: string;
  topic_name: string;
}

export interface ReportPrivacy {
  min_students_for_topic_stats: number;
  min_students_per_misconception: number;
  contains_individual_data: boolean;
}

export interface ReportSummaryModel {
  students_enrolled: number;
  students_with_data: number;
  participation_pct: number;
  overall_score_pct?: number | null;
  overall_level: string;
  total_answers?: number | null;
  topics_analyzed: number;
  topics_suppressed: number;
  topic_level_counts: Record<string, number>;
  common_weak_topic_count: number;
  flagged_student_count: number;
}

export interface ScorePoint {
  attempt_id: Uuid;
  at: IsoDateTime;
  score_pct: number;
  answered: number;
}

export interface SessionListResponse {
  sessions: AssistantSession[];
}

export interface AssistantSession {
  id: Uuid;
  user_id: Uuid;
  topic_id?: Uuid | null;
  started_at?: IsoDateTime | null;
  ended_at?: IsoDateTime | null;
  is_active: boolean;
}

export interface SessionStartRequest {
  topic_id?: Uuid | null;
}

export interface SkippedTopicSummary {
  topic_id: Uuid;
  reason: string;
}

export interface SlotFailure {
  index: number;
  topic_id: Uuid;
  reason: string;
  message: string;
}

export interface StudentListResponse {
  class_id: Uuid;
  students: StudentResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface StudentResponse {
  student_id: Uuid;
  full_name: string;
  email: string;
  enrolled_at?: IsoDateTime | null;
}

export interface StudySummary {
  tracking_enabled: boolean;
  total_study_minutes: number;
  activities_completed: number;
  untimed_activities: number;
  correlation?: number | null;
  direction: string;
  strength?: string | null;
}

export interface TaskCancelResponse {
  cancelled: boolean;
  status: TaskStatus;
}

export interface TaskProgressResponse {
  percent: number;
  step?: string | null;
  message?: string | null;
}

export type TaskState = "pending" | "started" | "progress" | "retry" | "success" | "failure" | "revoked";

export interface TaskStatus {
  task_id: string;
  task_name?: string | null;
  state: TaskState;
  ready: boolean;
  progress?: TaskProgressResponse | null;
  result?: JsonValue | null;
  error?: string | null;
  cancelled?: boolean;
}

export interface TokenResponse {
  access_token: string;
  refresh_token: string;
  token_type?: string;
  expires_in: number;
}

export interface TopicSummary {
  topic_id: Uuid;
  topic_name: string;
  full_path?: string | null;
  source_document_id?: Uuid | null;
}

export interface TopicListResponse {
  topics: TopicSummary[];
}
export interface TopicGapResponse {
  topic_id: Uuid;
  topic: JsonObject;
  recommendations: JsonObject[];
  cross_topic_patterns: JsonObject[];
  conceptual_gaps: JsonObject[];
  warnings: string[];
  cache: CacheStatus;
}

export interface TopicImprovementModel {
  attempts: number;
  baseline_score_pct?: number | null;
  current_score_pct?: number | null;
  change_pct?: number | null;
  rate_per_attempt?: number | null;
  rate_per_week?: number | null;
  direction: string;
  baseline_level?: string | null;
  current_level?: string | null;
  level_change?: string | null;
  remaining_gap_pct?: number | null;
  significance: string;
  needs_attention: boolean;
  stagnant: boolean;
  last_attempt_at?: IsoDateTime | null;
  days_since_last_attempt?: number | null;
}

export interface TopicRef {
  topic_id: Uuid;
  topic_name?: string | null;
}

export interface TopicSeries {
  topic_id: Uuid;
  topic_name?: string | null;
  level: string;
  score_pct: number;
  points: ScorePoint[];
  trend: TrendInfo;
  improvement?: TopicImprovementModel | null;
}

export interface TopicSummaryModel {
  topic_id: Uuid;
  topic_name?: string | null;
  score_pct: number;
  answered: number;
  level: string;
  low_confidence: boolean;
  remaining_gap_pct: number;
}

export interface TopicTrend {
  topic_id: string;
  topic_name?: string | null;
  level: string;
  score_pct?: number | null;
  answered: number;
  trend?: JsonObject | null;
}

export interface DashboardTopics {
  generated_at: IsoDateTime;
  filters: DashboardFiltersEcho;
  has_data: boolean;
  total_topics: number;
  total_answered: number;
  overall_score_pct?: number | null;
  counts: Record<string, number>;
  percentages: Record<string, number>;
  levels: Record<string, TopicSummaryModel[]>;
  remaining_gaps: TopicSummaryModel[];
}

export interface TrendInfo {
  direction: string;
  n_points: number;
  slope: number;
  r_squared: number;
  first_score?: number | null;
  last_score?: number | null;
  change?: number | null;
  span_days?: number | null;
  recent_scores?: number[];
}

export interface DashboardTrends {
  generated_at: IsoDateTime;
  filters: DashboardFiltersEcho;
  has_data: boolean;
  attempts: number;
  target_score_pct: number;
  overall: OverallSeries;
  topics: TopicSeries[];
  improvement_summary: ImprovementSummaryModel;
}

export type UploadStatus = "processing" | "completed" | "failed";

export interface User {
  id: Uuid;
  email: string;
  full_name: string;
  role: UserRole;
  created_at?: IsoDateTime | null;
}

export type UserRole = "student" | "teacher" | "admin";

export interface WeakTopicInfoModel {
  topic_name: string;
  score_pct: number;
  level: string;
  answered: number;
}

export interface ClassWeakTopics {
  class_id: Uuid;
  generated_at: IsoDateTime;
  filters: AnalyticsFiltersEcho;
  has_data: boolean;
  students_enrolled: number;
  students_with_data: number;
  weak_share_threshold_pct: number;
  include_misconceptions: boolean;
  suppressed_topics: number;
  topics: CommonWeakTopicModel[];
  privacy: AggregatePrivacy;
}


// ---------------------------------------------------------------------------
// Hand-written types (not generated from the schema)
// ---------------------------------------------------------------------------

/** Topic mastery level used across gap, dashboard and class responses. */
export type Level = "weak" | "medium" | "strong" | "insufficient_data";

/** Access and refresh token pair held by the client. */
export interface AuthTokens {
  accessToken: string;
  refreshToken: string;
}

/** Body of `POST /api/auth/logout`. Both tokens are revoked. */
export interface LogoutRequest {
  refresh_token?: string | null;
}

/** Response of `GET /health`. */
export interface HealthResponse {
  status: string;
  version?: string;
}

/**
 * Query filters shared by gap, dashboard and teacher analytics endpoints.
 * `topic_ids` is sent as repeated parameters (`?topic_ids=a&topic_ids=b`).
 */
export interface GapFilters {
  topic_ids?: Uuid[];
  since?: IsoDateTime;
  until?: IsoDateTime;
  completed_only?: boolean;
}

/** Filters of `GET /api/gaps/analysis`. */
export interface GapAnalysisParams extends GapFilters {
  refresh?: boolean;
}

/** Filters of `GET /api/teacher/classes/{id}/weak-topics`. */
export interface ClassWeakTopicsParams extends GapFilters {
  include_misconceptions?: boolean;
}

/** Filters of `GET /api/teacher/classes/{id}/reports`. */
export interface ClassReportParams extends GapFilters {
  include_flagged?: boolean;
}

/** Paging of list endpoints (`limit` 1 to 200, default 50). */
export interface PageParams {
  limit?: number;
  offset?: number;
}

export interface ListSessionsParams extends PageParams {
  topic_id?: Uuid;
}

/** Input of `uploadMaterial()`. Sent as multipart form data. */
export interface UploadMaterialRequest {
  file: Blob;
  document_type: DocumentType;
  /** Optional JSON object. Serialized with `JSON.stringify`. */
  metadata?: JsonObject;
  /** File name sent with the part. Defaults to `File.name` when `file` is a `File`. */
  file_name?: string;
}

/** Result of `startAttempt()`. `created` is false when an attempt was resumed (HTTP 200). */
export interface StartAttemptResult {
  attempt: Attempt;
  created: boolean;
}

/** One entry of a 422 schema-validation error. */
export interface FieldError {
  /** Location path, e.g. `["body", "email"]`. */
  loc: Array<string | number>;
  msg: string;
  type: string;
}
