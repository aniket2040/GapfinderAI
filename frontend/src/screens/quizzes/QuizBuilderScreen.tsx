/**
 * Quiz_Builder screen (Req 7.7, 8.1-8.11, 5.2, 20.4-20.10).
 *
 * The builder refreshes the Current_User Topic_Registry from `GET /api/topics` on entry,
 * then keeps the familiar registry and manual-id fallback available. A valid submit sends one
 * Slow_Call (`POST /api/quizzes/generate`) and preserves the configured settings for retry.
 */
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import type { QuizGenerateResponse } from "@gapfinder/api-client";

import { Button, buttonClassName } from "../../components/Button";
import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
import { EMPTY_REGISTRY_MESSAGE } from "../../components/FilterPanel/FilterPanel";
import { ManualTopicForm } from "../../components/ManualTopicForm";
import { PendingIndicator } from "../../components/PendingIndicator";
import { PageHeader } from "../../components/PageHeader";
import { SectionCard } from "../../components/Card";
import { Notice } from "../../components/Notice";
import { Skeleton } from "../../components/Skeleton";
import { topicLabel } from "../../logic/format/sort";
import {
  buildGenerateRequest,
  DEFAULT_DIFFICULTY_SHARES,
  DEFAULT_QUESTION_TYPE_SHARES,
  type GenerateRequestBody,
} from "../../logic/quiz/buildGenerateRequest";
import {
  MAX_QUIZ_TITLE_LENGTH,
  validateQuizForm,
  type QuizFormErrors,
} from "../../logic/validators/quizForm";
import { parseWholeNumber } from "../../logic/validators/wholeNumber";
import { useRequest } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";
import {
  emptyRegistry,
  getEntry,
  listSorted,
  loadTopicRegistry,
  registryKey,
  remove,
  saveTopicRegistry,
  upsertFromResponse,
  type TopicRegistryState,
} from "../../stores/topicRegistry";

export const INSUFFICIENT_CONTENT_MESSAGE =
  "The selected topics do not have enough processed study material yet. Upload materials for them and try again.";
export const TOPICS_NOT_FOUND_MESSAGE =
  "One or more of the selected topics do not exist for your account.";
export const QUIZ_GENERATION_UNAVAILABLE_MESSAGE = "Quiz generation is temporarily unavailable.";
export const SHARE_VALUE_MESSAGE = "Each share must be a whole number from 0 to 100";

const REQUEST_KEY = "quiz-builder:generate";
const KNOWN_FIELDS = [
  "topic_ids",
  "question_count",
  "title",
  "difficulty_distribution",
  "question_type_distribution",
];

type GenerateOutcome =
  | { kind: "created"; response: QuizGenerateResponse }
  | { kind: "insufficientContent" }
  | { kind: "topicsNotFound" }
  | { kind: "unavailable" };

function errorCode(err: unknown): string | undefined {
  if (typeof err !== "object" || err === null) return undefined;
  const code = (err as { code?: unknown }).code;
  return typeof code === "string" ? code : undefined;
}

interface ShareInputs {
  a: string;
  b: string;
  c: string;
}

/** Parses the three share fields. `valid` is false when one is not a whole number from 0 to 100. */
function parseShares(inputs: ShareInputs): { values: [number, number, number]; valid: boolean } {
  let valid = true;
  const values = [inputs.a, inputs.b, inputs.c].map((raw) => {
    const parsed = parseWholeNumber(raw);
    if (parsed.kind !== "ok" || parsed.value < 0 || parsed.value > 100) {
      valid = false;
      return 0;
    }
    return parsed.value;
  }) as [number, number, number];
  return { values, valid };
}

function sharesToInputs(a: number, b: number, c: number): ShareInputs {
  return { a: String(a), b: String(b), c: String(c) };
}

export function QuizBuilderScreen() {
  const { user, getClient, manager } = useSession();
  const userId = user?.id ?? "";
  const baseId = useId();
  const topicsId = `${baseId}-topics`;
  const countId = `${baseId}-count`;
  const titleId = `${baseId}-title`;
  const difficultyId = `${baseId}-difficulty`;
  const typeId = `${baseId}-types`;

  const [registry, setRegistry] = useState<TopicRegistryState>(() =>
    userId === "" ? emptyRegistry() : loadTopicRegistry(userId),
  );
  const registryRef = useRef(registry);
  const [selected, setSelected] = useState<string[]>([]);
  const [topicsLoading, setTopicsLoading] = useState(userId !== "");
  const [showManualForm, setShowManualForm] = useState(false);
  const [questionCount, setQuestionCount] = useState("10");
  const [title, setTitle] = useState("");
  const [difficulty, setDifficulty] = useState<ShareInputs>(() =>
    sharesToInputs(
      DEFAULT_DIFFICULTY_SHARES.easy,
      DEFAULT_DIFFICULTY_SHARES.medium,
      DEFAULT_DIFFICULTY_SHARES.hard,
    ),
  );
  const [types, setTypes] = useState<ShareInputs>(() =>
    sharesToInputs(
      DEFAULT_QUESTION_TYPE_SHARES.multiple_choice,
      DEFAULT_QUESTION_TYPE_SHARES.short_answer,
      DEFAULT_QUESTION_TYPE_SHARES.true_false,
    ),
  );
  const [proportionalCoverage, setProportionalCoverage] = useState(true);
  const [excludeSeen, setExcludeSeen] = useState(true);
  const [localErrors, setLocalErrors] = useState<QuizFormErrors>({});
  const [outcome, setOutcome] = useState<GenerateOutcome | null>(null);

  useEffect(() => {
    if (userId === "") {
      const next = emptyRegistry();
      registryRef.current = next;
      setRegistry(next);
      setSelected([]);
      setTopicsLoading(false);
      return;
    }

    const controller = new AbortController();
    let active = true;
    const stored = loadTopicRegistry(userId);
    registryRef.current = stored;
    setRegistry(stored);
    // Wait for topic discovery to settle before applying the one-topic default.
    // A cached singleton may become a multi-topic choice once the server list merges.
    setSelected([]);
    setTopicsLoading(true);

    void manager
      .getClient()
      .listTopics({ signal: controller.signal })
      .then(({ topics }) => {
        if (!active) return;
        let next = registryRef.current;
        for (const topic of topics) {
          next = upsertFromResponse(next, topic.topic_id, topic.topic_name);
        }
        registryRef.current = next;
        saveTopicRegistry(userId, next);
        setRegistry(next);
      })
      .catch(() => {
        // Cached topics remain usable if discovery is temporarily unavailable.
      })
      .finally(() => {
        if (!active) return;
        // Default only after merging the server response. This preserves an explicit
        // user choice made while loading and keeps multi-topic choices unselected.
        const available = listSorted(registryRef.current);
        setSelected((currentSelection) =>
          currentSelection.length === 0 && available.length === 1 ? [available[0].id] : currentSelection,
        );
        setTopicsLoading(false);
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [manager, userId]);

  // The body of the last valid submit. The request function reads it, so a retry resends it.
  const bodyRef = useRef<GenerateRequestBody | null>(null);

  const request = useRequest<GenerateOutcome>(
    REQUEST_KEY,
    async (signal) => {
      const body = bodyRef.current;
      if (body === null) throw new Error("No quiz request to send.");
      try {
        const response = await getClient().generateQuiz(body, { signal });
        return { kind: "created", response };
      } catch (err) {
        const code = errorCode(err);
        if (code === "INSUFFICIENT_CONTENT") return { kind: "insufficientContent" };
        if (code === "TOPICS_NOT_FOUND") return { kind: "topicsNotFound" };
        if (code === "QUIZ_GENERATION_UNAVAILABLE") return { kind: "unavailable" };
        throw err;
      }
    },
    { slowCall: true, knownFields: KNOWN_FIELDS },
  );
  const { pending, submitDisabled, retryDisabled, error } = request;

  function updateRegistry(next: TopicRegistryState): void {
    registryRef.current = next;
    setRegistry(next);
    if (userId !== "") saveTopicRegistry(userId, next);
  }

  function toggleTopic(id: string, checked: boolean): void {
    setSelected((current) => {
      const without = current.filter((value) => registryKey(value) !== registryKey(id));
      return checked ? [...without, id] : without;
    });
  }

  function selectAllTopics(): void {
    // A generate request accepts at most 50 distinct topics (Req 8.1).
    setSelected(rows.slice(0, 50).map((entry) => entry.id));
  }

  function removeFromRegistry(id: string): void {
    updateRegistry(remove(registry, id));
    setSelected((current) => current.filter((value) => registryKey(value) !== registryKey(id)));
  }

  function handleAdded(topicId: string): void {
    toggleTopic(topicId, true);
    setShowManualForm(false);
  }

  function labelFor(topicId: string): string {
    const entry = getEntry(registry, topicId);
    return entry ? topicLabel(entry) : topicId;
  }

  async function send(action: "run" | "retry"): Promise<void> {
    setOutcome(null);
    const result = action === "run" ? await request.run() : await request.retry();
    if (result !== undefined) setOutcome(result);
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (pending || submitDisabled) return;

    const diff = parseShares(difficulty);
    const typ = parseShares(types);
    const result = validateQuizForm({
      topicCount: selected.length,
      questionCount,
      title,
      difficultyShares: { easy: diff.values[0], medium: diff.values[1], hard: diff.values[2] },
      typeShares: { multiple_choice: typ.values[0], short_answer: typ.values[1], true_false: typ.values[2] },
    });
    const errors: QuizFormErrors = { ...result.errors };
    if (!diff.valid) errors.difficultyShares = SHARE_VALUE_MESSAGE;
    if (!typ.valid) errors.typeShares = SHARE_VALUE_MESSAGE;
    setLocalErrors(errors);
    if (!result.valid || !diff.valid || !typ.valid) return;

    const count = parseWholeNumber(questionCount);
    if (count.kind !== "ok") return;
    bodyRef.current = buildGenerateRequest({
      topicIds: selected,
      questionCount: count.value,
      title,
      difficultyShares: { easy: diff.values[0], medium: diff.values[1], hard: diff.values[2] },
      questionTypeShares: {
        multiple_choice: typ.values[0],
        short_answer: typ.values[1],
        true_false: typ.values[2],
      },
      proportionalCoverage,
      excludeSeenQuestions: excludeSeen,
    });
    void send("run");
  }

  const server = error?.kind === "field" ? error.fieldErrors : {};
  const topicsError = localErrors.topics ?? server.topic_ids;
  const countError = localErrors.questionCount ?? server.question_count;
  const titleError = localErrors.title ?? server.title;
  const difficultyError = localErrors.difficultyShares ?? server.difficulty_distribution;
  const typeError = localErrors.typeShares ?? server.question_type_distribution;

  const diffParsed = parseShares(difficulty);
  const typeParsed = parseShares(types);
  const difficultySum = diffParsed.values.reduce((a, b) => a + b, 0);
  const typeSum = typeParsed.values.reduce((a, b) => a + b, 0);

  const rows = listSorted(registry);
  const selectedKeys = new Set(selected.map(registryKey));
  const created = outcome?.kind === "created" ? outcome.response : null;
  const canSelectAll = rows.length > 1;

  return (
    <section className="page-shell page-shell--form quiz-builder" aria-labelledby={`${baseId}-heading`} data-testid="quiz-builder-screen">
      <PageHeader
        eyebrow="Generate quiz"
        title="Build a quiz"
        titleProps={{ id: `${baseId}-heading`, tabIndex: -1 }}
        description="Choose the topics and question mix for your diagnostic quiz."
      />

      <form onSubmit={handleSubmit} noValidate aria-label="Quiz settings" data-testid="quiz-builder-form" className="stack stack--lg">
        <SectionCard
          title="Topics"
          headingId={`${topicsId}-heading`}
          description="Choose the material you want to test."
          actions={
            canSelectAll ? (
              <div className="action-cluster">
                <Button variant="quiet" onClick={selectAllTopics} disabled={selected.length === Math.min(rows.length, 50)}>
                  {rows.length > 50 ? "Select first 50" : "Select all"}
                </Button>
                {selected.length > 0 ? (
                  <Button variant="quiet" onClick={() => setSelected([])}>
                    Clear selection
                  </Button>
                ) : null}
              </div>
            ) : null
          }
          className="quiz-builder__section"
        >
          <fieldset id={topicsId} data-testid="quiz-topics" className="fieldset quiz-builder__topics" {...fieldErrorProps(topicsId, topicsError)}>
            <legend className="visually-hidden">Topics</legend>
            {topicsLoading && rows.length === 0 ? (
              <div className="quiz-builder__topic-loading" data-testid="quiz-topics-loading">
                <PendingIndicator label="Loading available topics" />
                <Skeleton variant="line" lines={3} />
              </div>
            ) : rows.length === 0 ? (
              <div className="quiz-builder__topic-empty" data-testid="quiz-empty-registry">
                <p>{EMPTY_REGISTRY_MESSAGE}</p>
                <Link to="/materials" className={buttonClassName({ variant: "primary" })}>
                  Upload material
                </Link>
              </div>
            ) : (
              <ul className="quiz-builder__topic-list" aria-label="Available topics">
                {rows.map((entry) => {
                  const controlId = `${baseId}-topic-${registryKey(entry.id)}`;
                  return (
                    <li key={registryKey(entry.id)} className="quiz-builder__topic-item">
                      <label className="choice" htmlFor={controlId}>
                        <input
                          id={controlId}
                          type="checkbox"
                          checked={selectedKeys.has(registryKey(entry.id))}
                          onChange={(e) => toggleTopic(entry.id, e.target.checked)}
                        />
                        <span className="choice__text">
                          <span>{topicLabel(entry)}</span>
                          {entry.source === "manual" ? <span className="choice__description">Added manually</span> : null}
                        </span>
                      </label>
                      {entry.source === "manual" ? (
                        <Button variant="quiet" size="compact" onClick={() => removeFromRegistry(entry.id)}>
                          {`Remove ${topicLabel(entry)}`}
                        </Button>
                      ) : null}
                    </li>
                  );
                })}
              </ul>
            )}
            {topicsLoading && rows.length > 0 ? <PendingIndicator label="Refreshing available topics" /> : null}
          </fieldset>
          <FieldError controlId={topicsId} message={topicsError} />
          <details className="quiz-builder__manual-topic">
            <summary>Advanced topic options</summary>
            <p>Know a topic id that is not listed? You can add it manually.</p>
            <Button variant="secondary" onClick={() => setShowManualForm(true)}>
              Add topic by id
            </Button>
          </details>
        </SectionCard>

        <SectionCard
          title="Quiz length"
          headingId={`${countId}-heading`}
          description="Set the number of questions and an optional title."
          className="quiz-builder__section"
        >
          <div className="field">
            <label htmlFor={countId} className="field__label">Number of questions (1 to 100)</label>
            <input
              id={countId}
              className="input"
              type="text"
              inputMode="numeric"
              value={questionCount}
              autoComplete="off"
              onChange={(e) => setQuestionCount(e.target.value)}
              {...fieldErrorProps(countId, countError)}
            />
            <FieldError controlId={countId} message={countError} />
          </div>

          <div className="field">
            <label htmlFor={titleId} className="field__label">Title (optional)</label>
            <input
              id={titleId}
              className="input"
              type="text"
              value={title}
              autoComplete="off"
              onChange={(e) => setTitle(e.target.value)}
              aria-describedby={titleError ? `${titleId}-error` : undefined}
              aria-invalid={titleError ? true : undefined}
            />
            <p className="field__description">{`${title.length} of ${MAX_QUIZ_TITLE_LENGTH} characters`}</p>
            <FieldError controlId={titleId} message={titleError} />
          </div>
        </SectionCard>

        <SectionCard title="Difficulty" headingId={`${difficultyId}-heading`} className="quiz-builder__section">
          <ShareGroup
            id={difficultyId}
            legend="Difficulty shares (%)"
            sum={difficultySum}
            error={difficultyError}
            fields={[
              { name: "Easy", value: difficulty.a, onChange: (v) => setDifficulty((s) => ({ ...s, a: v })) },
              { name: "Medium", value: difficulty.b, onChange: (v) => setDifficulty((s) => ({ ...s, b: v })) },
              { name: "Hard", value: difficulty.c, onChange: (v) => setDifficulty((s) => ({ ...s, c: v })) },
            ]}
          />
        </SectionCard>

        <SectionCard title="Question types" headingId={`${typeId}-heading`} className="quiz-builder__section">
          <ShareGroup
            id={typeId}
            legend="Question type shares (%)"
            sum={typeSum}
            error={typeError}
            fields={[
              { name: "Multiple choice", value: types.a, onChange: (v) => setTypes((s) => ({ ...s, a: v })) },
              { name: "Short answer", value: types.b, onChange: (v) => setTypes((s) => ({ ...s, b: v })) },
              { name: "True/false", value: types.c, onChange: (v) => setTypes((s) => ({ ...s, c: v })) },
            ]}
          />
        </SectionCard>

        <details className="quiz-builder__advanced-settings">
          <summary>Advanced settings</summary>
          <div className="quiz-builder__advanced-content">
            <label className="choice" htmlFor={`${baseId}-coverage`}>
              <input
                id={`${baseId}-coverage`}
                type="checkbox"
                checked={proportionalCoverage}
                onChange={(e) => setProportionalCoverage(e.target.checked)}
              />
              <span className="choice__text">Proportional coverage of topics</span>
            </label>
            <label className="choice" htmlFor={`${baseId}-exclude-seen`}>
              <input
                id={`${baseId}-exclude-seen`}
                type="checkbox"
                checked={excludeSeen}
                onChange={(e) => setExcludeSeen(e.target.checked)}
              />
              <span className="choice__text">Exclude questions I have already seen</span>
            </label>
          </div>
        </details>

        <div className="quiz-builder__actions">
          <Button type="submit" variant="primary" disabled={submitDisabled}>
            {pending ? "Generating quiz…" : "Generate quiz"}
          </Button>
          {pending ? <PendingIndicator label="Generating quiz" slowCall slowCallMessage={request.slowCallMessage ?? undefined} /> : null}
        </div>
      </form>

      {showManualForm ? (
        <section className="quiz-builder__manual-form" aria-label="Manual topic entry">
          <ManualTopicForm
            registry={registry}
            onRegistryChange={updateRegistry}
            onAdded={handleAdded}
            onCancel={() => setShowManualForm(false)}
          />
        </section>
      ) : null}

      <ErrorBanner error={error} onRetry={() => void send("retry")} retryDisabled={pending} />

      {outcome?.kind === "insufficientContent" ? (
        <Notice variant="warning" role="alert" data-testid="quiz-insufficient-content" action={<Link to="/materials" className={buttonClassName({ variant: "secondary" })}>Go to Materials</Link>}>
          <p>{INSUFFICIENT_CONTENT_MESSAGE}</p>
        </Notice>
      ) : null}

      {outcome?.kind === "topicsNotFound" ? (
        <Notice variant="error" role="alert" data-testid="quiz-topics-not-found">
          <p>{TOPICS_NOT_FOUND_MESSAGE}</p>
        </Notice>
      ) : null}

      {outcome?.kind === "unavailable" ? (
        <Notice
          variant="warning"
          role="alert"
          data-testid="quiz-generation-unavailable"
          action={<Button variant="secondary" onClick={() => void send("retry")} disabled={retryDisabled}>Retry</Button>}
        >
          <p>{QUIZ_GENERATION_UNAVAILABLE_MESSAGE}</p>
        </Notice>
      ) : null}

      {created ? (
        <SectionCard
          title={created.title}
          headingId={`${baseId}-result-heading`}
          description={`${created.generated_question_count} questions generated.`}
          actions={<Link to={`/quizzes/${created.quiz_id}`} className={buttonClassName({ variant: "primary" })}>Start quiz</Link>}
          data-testid="quiz-result"
          className="quiz-builder__result"
        >
          <Notice variant="success" label="Quiz ready">
            Your quiz is ready. Start it when you are prepared to answer the questions.
          </Notice>

          {created.is_partial ? (
            <div data-testid="quiz-partial">
              <p>
                {`Partial quiz: ${created.requested_question_count} questions requested, ${created.generated_question_count} generated.`}
              </p>
              {(created.warnings ?? []).length > 0 ? (
                <ul aria-label="Warnings" data-testid="quiz-warnings">
                  {(created.warnings ?? []).map((warning, index) => <li key={index}>{warning}</li>)}
                </ul>
              ) : null}
              {(created.failed_slots ?? []).length > 0 ? (
                <ul aria-label="Questions that could not be generated" data-testid="quiz-failed-slots">
                  {(created.failed_slots ?? []).map((slot, index) => (
                    <li key={index}>{`${labelFor(slot.topic_id)}: ${slot.reason}. ${slot.message}`}</li>
                  ))}
                </ul>
              ) : null}
              {(created.skipped_topics ?? []).length > 0 ? (
                <ul aria-label="Skipped topics" data-testid="quiz-skipped-topics">
                  {(created.skipped_topics ?? []).map((skipped, index) => (
                    <li key={index}>{`${labelFor(skipped.topic_id)}: ${skipped.reason}`}</li>
                  ))}
                </ul>
              ) : null}
            </div>
          ) : null}
        </SectionCard>
      ) : null}
    </section>
  );
}

interface ShareField {
  name: string;
  value: string;
  onChange: (value: string) => void;
}

interface ShareGroupProps {
  id: string;
  legend: string;
  sum: number;
  error: string | undefined;
  fields: ShareField[];
}

/** Three share inputs with a live sum (Req 8.2, 8.3). */
function ShareGroup({ id, legend, sum, error, fields }: ShareGroupProps) {
  return (
    <fieldset id={id} className="fieldset quiz-builder__share-group" {...fieldErrorProps(id, error)}>
      <legend className="fieldset__legend">{legend}</legend>
      <div className="quiz-builder__share-fields">
        {fields.map((field) => {
          const controlId = `${id}-${field.name.toLowerCase().replace(/[^a-z]+/g, "-")}`;
          return (
            <div key={field.name} className="field">
              <label htmlFor={controlId} className="field__label">{field.name}</label>
              <input
                id={controlId}
                className="input"
                type="text"
                inputMode="numeric"
                value={field.value}
                autoComplete="off"
                onChange={(e) => field.onChange(e.target.value)}
              />
            </div>
          );
        })}
      </div>
      <p
        aria-live="polite"
        data-testid={`${id}-sum`}
        className={`quiz-builder__share-sum${sum === 100 ? "" : " quiz-builder__share-sum--invalid"}`}
      >
        {`Total: ${sum}% (must be 100%)`}
      </p>
      <FieldError controlId={id} message={error} />
    </fieldset>
  );
}
