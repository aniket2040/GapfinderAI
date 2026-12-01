/**
 * Quiz_Builder screen (Req 7.7, 8.1-8.11, 5.2).
 *
 * The user selects 1 to 50 topics from the Topic_Registry, a question count, an optional
 * title, difficulty and question type shares (live sums, each group must add up to 100)
 * and two toggles. A valid submit sends one Slow_Call (`POST /api/quizzes/generate`).
 *
 * Screen-specific codes never reach the generic error table (design, "Resolution order"):
 * `INSUFFICIENT_CONTENT`, `TOPICS_NOT_FOUND` and `QUIZ_GENERATION_UNAVAILABLE` are turned
 * into an outcome inside the request function, so the form values stay unchanged and no
 * "not found" screen is shown. Every other failure goes through `useRequest` and
 * `ErrorBanner`.
 */
import { useId, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import type { QuizGenerateResponse } from "@gapfinder/api-client";

import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
import { EMPTY_REGISTRY_MESSAGE } from "../../components/FilterPanel/FilterPanel";
import { ManualTopicForm } from "../../components/ManualTopicForm";
import { PendingIndicator } from "../../components/PendingIndicator";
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
  const { user, getClient } = useSession();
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
  const [selected, setSelected] = useState<string[]>([]);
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
    setRegistry(next);
    if (userId !== "") saveTopicRegistry(userId, next);
  }

  function toggleTopic(id: string, checked: boolean): void {
    setSelected((current) => {
      const without = current.filter((value) => registryKey(value) !== registryKey(id));
      return checked ? [...without, id] : without;
    });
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

  return (
    <section aria-labelledby={`${baseId}-heading`} data-testid="quiz-builder-screen">
      <h1 id={`${baseId}-heading`} tabIndex={-1}>
        Build a quiz
      </h1>

      <form onSubmit={handleSubmit} noValidate aria-label="Quiz settings" data-testid="quiz-builder-form">
        <fieldset id={topicsId} data-testid="quiz-topics" {...fieldErrorProps(topicsId, topicsError)}>
          <legend>Topics</legend>
          {rows.length === 0 ? (
            <p data-testid="quiz-empty-registry">{EMPTY_REGISTRY_MESSAGE}</p>
          ) : (
            <ul style={{ listStyle: "none", margin: 0, padding: 0 }}>
              {rows.map((entry) => {
                const controlId = `${baseId}-topic-${registryKey(entry.id)}`;
                return (
                  <li key={registryKey(entry.id)}>
                    <input
                      id={controlId}
                      type="checkbox"
                      checked={selectedKeys.has(registryKey(entry.id))}
                      onChange={(e) => toggleTopic(entry.id, e.target.checked)}
                    />
                    <label htmlFor={controlId}>{topicLabel(entry)}</label>
                    {entry.source === "manual" ? (
                      <button type="button" onClick={() => removeFromRegistry(entry.id)}>
                        {`Remove ${topicLabel(entry)}`}
                      </button>
                    ) : null}
                  </li>
                );
              })}
            </ul>
          )}
          {showManualForm ? null : (
            <button type="button" onClick={() => setShowManualForm(true)}>
              Add topic by id
            </button>
          )}
        </fieldset>
        <FieldError controlId={topicsId} message={topicsError} />

        <div>
          <label htmlFor={countId}>Number of questions (1 to 100)</label>
          <input
            id={countId}
            type="text"
            inputMode="numeric"
            value={questionCount}
            autoComplete="off"
            onChange={(e) => setQuestionCount(e.target.value)}
            {...fieldErrorProps(countId, countError)}
          />
          <FieldError controlId={countId} message={countError} />
        </div>

        <div>
          <label htmlFor={titleId}>Title (optional)</label>
          <input
            id={titleId}
            type="text"
            value={title}
            autoComplete="off"
            onChange={(e) => setTitle(e.target.value)}
            aria-describedby={titleError ? `${titleId}-error` : undefined}
            aria-invalid={titleError ? true : undefined}
          />
          <p style={{ margin: 0 }}>{`${title.length} of ${MAX_QUIZ_TITLE_LENGTH} characters`}</p>
          <FieldError controlId={titleId} message={titleError} />
        </div>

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

        <div>
          <input
            id={`${baseId}-coverage`}
            type="checkbox"
            checked={proportionalCoverage}
            onChange={(e) => setProportionalCoverage(e.target.checked)}
          />
          <label htmlFor={`${baseId}-coverage`}>Proportional coverage of topics</label>
        </div>
        <div>
          <input
            id={`${baseId}-exclude-seen`}
            type="checkbox"
            checked={excludeSeen}
            onChange={(e) => setExcludeSeen(e.target.checked)}
          />
          <label htmlFor={`${baseId}-exclude-seen`}>Exclude questions I have already seen</label>
        </div>

        <button type="submit" disabled={submitDisabled}>
          Generate quiz
        </button>
      </form>

      {showManualForm ? (
        <ManualTopicForm
          registry={registry}
          onRegistryChange={updateRegistry}
          onAdded={handleAdded}
          onCancel={() => setShowManualForm(false)}
        />
      ) : null}

      {pending ? <PendingIndicator label="Generating quiz" slowCall slowCallMessage={request.slowCallMessage ?? undefined} /> : null}

      <ErrorBanner error={error} onRetry={() => void send("retry")} retryDisabled={pending} />

      {outcome?.kind === "insufficientContent" ? (
        <div role="alert" data-testid="quiz-insufficient-content">
          <p>{INSUFFICIENT_CONTENT_MESSAGE}</p>
          <Link to="/materials">Go to Materials</Link>
        </div>
      ) : null}

      {outcome?.kind === "topicsNotFound" ? (
        <p role="alert" data-testid="quiz-topics-not-found">
          {TOPICS_NOT_FOUND_MESSAGE}
        </p>
      ) : null}

      {outcome?.kind === "unavailable" ? (
        <div role="alert" data-testid="quiz-generation-unavailable">
          <p>{QUIZ_GENERATION_UNAVAILABLE_MESSAGE}</p>
          <button type="button" onClick={() => void send("retry")} disabled={retryDisabled}>
            Retry
          </button>
        </div>
      ) : null}

      {created ? (
        <section aria-label="Generated quiz" data-testid="quiz-result">
          <h2>{created.title}</h2>
          <p>{`${created.generated_question_count} questions generated.`}</p>
          <Link to={`/quizzes/${created.quiz_id}`}>Open quiz</Link>

          {created.is_partial ? (
            <div data-testid="quiz-partial">
              <p>
                {`Partial quiz: ${created.requested_question_count} questions requested, ${created.generated_question_count} generated.`}
              </p>
              {(created.warnings ?? []).length > 0 ? (
                <ul aria-label="Warnings" data-testid="quiz-warnings">
                  {(created.warnings ?? []).map((warning, index) => (
                    <li key={index}>{warning}</li>
                  ))}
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
        </section>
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
    <fieldset id={id} {...fieldErrorProps(id, error)}>
      <legend>{legend}</legend>
      {fields.map((field) => {
        const controlId = `${id}-${field.name.toLowerCase().replace(/[^a-z]+/g, "-")}`;
        return (
          <div key={field.name}>
            <label htmlFor={controlId}>{field.name}</label>
            <input
              id={controlId}
              type="text"
              inputMode="numeric"
              value={field.value}
              autoComplete="off"
              onChange={(e) => field.onChange(e.target.value)}
            />
          </div>
        );
      })}
      <p aria-live="polite" data-testid={`${id}-sum`} style={sum === 100 ? undefined : { color: "#8a1c1c" }}>
        {`Total: ${sum}% (must be 100%)`}
      </p>
      <FieldError controlId={id} message={error} />
    </fieldset>
  );
}
