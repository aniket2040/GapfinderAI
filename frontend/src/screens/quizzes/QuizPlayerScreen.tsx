/**
 * Quiz_Player screen (Req 9.1-9.18, 5.2, 4.7).
 *
 * One component serves two addresses:
 * - `/quizzes/:quizId`: shows a start control. `POST /api/quizzes/{id}/attempts` returns 201
 *   for a new attempt and 200 for the open one, which is resumed with a notice (9.1, 9.2).
 * - `/attempts/:attemptId`: reopens a stored attempt with `GET /api/attempts/{id}`. A 404
 *   removes the attempt from the Attempt_History and shows that it is no longer available
 *   (9.15, 9.18).
 *
 * Inside an attempt the player shows exactly one question at a time, chosen by
 * `nextUnansweredQuestion` (9.1, 9.6, 9.11). Screen-specific codes (`ATTEMPT_EXPIRED`,
 * `ATTEMPT_NOT_IN_PROGRESS`, `ANSWER_ALREADY_EVALUATED`, `INVALID_ANSWER_FORMAT`) never reach
 * the generic error table: they become an outcome inside the request function, as in the
 * Quiz_Builder. Every other failure goes through `useRequest` and `ErrorBanner`.
 *
 * Evaluation status: after a 201 or 200 the question counts as answered and the player moves
 * on (9.6). A question whose evaluation `failed` or is `pending` stays listed under "Answers
 * needing attention" with its label and a resubmit control, which sends the stored answer
 * again and is disabled while the status is `pending` (9.8, 9.9).
 */
import { useEffect, useId, useMemo, useRef, useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import type { AnswerSubmitResponse, Attempt, QuestionPreview, StartAttemptResult } from "@gapfinder/api-client";

import { Card } from "../../components/Card/Card";
import { Citations } from "../../components/Citations";
import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
import { PendingIndicator } from "../../components/PendingIndicator";
import { formatLocalDateTime } from "../../logic/format/dates";
import { buildAnswerValue } from "../../logic/quiz/answerValue";
import { nextUnansweredQuestion } from "../../logic/quiz/nextQuestion";
import { hasExpired, remainingMinutes, REMAINING_TIME_REFRESH_MS } from "../../logic/quiz/remainingTime";
import { validateAnswer } from "../../logic/validators/answerForm";
import { useRequest } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";
import {
  addAttempt,
  loadAttemptHistory,
  removeAttempt,
  type StartedAttemptEntry,
} from "../../stores/attemptHistory";
import { NotFoundScreen } from "../shared/NotFoundScreen";

export const RESUMING_NOTICE = "Resuming your earlier attempt";
export const ATTEMPT_ENDED_MESSAGE = "This attempt has ended. Answers can no longer be submitted.";
export const ATTEMPT_GONE_MESSAGE = "This attempt is no longer available.";
export const EVALUATION_FAILED_LABEL = "evaluation failed";
export const EVALUATION_PENDING_LABEL = "processing";

const START_KEY = "quiz-player:start";
const LOAD_KEY = "quiz-player:load";
const ANSWER_KEY = "quiz-player:answer";
const ANSWER_FIELDS = ["answer", "question_id"];

function errorCode(err: unknown): string | undefined {
  if (typeof err !== "object" || err === null) return undefined;
  const code = (err as { code?: unknown }).code;
  return typeof code === "string" ? code : undefined;
}

function errorStatus(err: unknown): number | undefined {
  if (typeof err !== "object" || err === null) return undefined;
  const status = (err as { status?: unknown }).status;
  return typeof status === "number" ? status : undefined;
}

function errorText(err: unknown): string {
  if (typeof err === "object" && err !== null) {
    const message = (err as { message?: unknown }).message;
    if (typeof message === "string" && message !== "") return message;
  }
  return "The answer is not in a valid format for this question.";
}

function formatScore(value: number | null | undefined): string {
  return typeof value === "number" && Number.isFinite(value) ? String(Math.round(value * 100) / 100) : "Not scored";
}

/* -------------------------------------------------------------------------- */
/* Attempt_History list (Req 9.15)                                             */
/* -------------------------------------------------------------------------- */

export interface AttemptHistoryListProps {
  entries: readonly StartedAttemptEntry[];
}

/** Started attempts, newest first, each with a link that reopens it. */
export function AttemptHistoryList({ entries }: AttemptHistoryListProps) {
  return (
    <section aria-label="Started attempts" data-testid="attempt-history">
      <h2>Your started attempts</h2>
      {entries.length === 0 ? (
        <p data-testid="attempt-history-empty">You have not started any attempts in this browser yet.</p>
      ) : (
        <ul>
          {entries.map((entry) => (
            <li key={entry.attemptId} data-testid="attempt-history-entry">
              <span>{`${entry.quizTitle}, started ${formatLocalDateTime(entry.startedAt)} `}</span>
              <Link to={`/attempts/${entry.attemptId}`} aria-label={`Reopen ${entry.quizTitle}`}>
                Reopen
              </Link>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

/** The Attempt_History of the Current_User, read from browser storage. */
export function StoredAttemptHistory() {
  const { user } = useSession();
  const userId = user?.id ?? "";
  const [entries] = useState(() => (userId === "" ? [] : loadAttemptHistory(userId)));
  return <AttemptHistoryList entries={entries} />;
}

/* -------------------------------------------------------------------------- */
/* Screen                                                                      */
/* -------------------------------------------------------------------------- */

export function QuizPlayerScreen() {
  const { quizId, attemptId } = useParams();
  if (attemptId !== undefined) return <ReopenView key={attemptId} attemptId={attemptId} />;
  if (quizId !== undefined) return <StartView key={quizId} quizId={quizId} />;
  return <NotFoundScreen resourceType="quiz" />;
}

/* -------------------------------------------------------------------------- */
/* Start or resume (Req 9.1, 9.2, 9.15)                                         */
/* -------------------------------------------------------------------------- */

type StartOutcome = { kind: "started"; result: StartAttemptResult } | { kind: "notFound" };

function StartView({ quizId }: { quizId: string }) {
  const { user, getClient } = useSession();
  const userId = user?.id ?? "";
  const headingId = useId();
  const [started, setStarted] = useState<StartAttemptResult | null>(null);
  const [missing, setMissing] = useState(false);

  const request = useRequest<StartOutcome>(START_KEY, async (signal) => {
    try {
      const result = await getClient().startAttempt(quizId, { signal });
      return { kind: "started", result };
    } catch (err) {
      if (errorStatus(err) === 404) return { kind: "notFound" };
      throw err;
    }
  });
  const { pending, submitDisabled, error } = request;

  function apply(outcome: StartOutcome | undefined): void {
    if (outcome === undefined) return;
    if (outcome.kind === "notFound") {
      setMissing(true);
      return;
    }
    const { attempt, created } = outcome.result;
    if (userId !== "") {
      const known = loadAttemptHistory(userId).some((entry) => entry.attemptId === attempt.attempt_id);
      if (created || !known) {
        addAttempt(userId, {
          attemptId: attempt.attempt_id,
          quizId: attempt.quiz_id,
          quizTitle: attempt.quiz_title,
          startedAt: attempt.started_at,
        });
      }
    }
    setStarted(outcome.result);
  }

  if (missing) return <NotFoundScreen resourceType="quiz" />;
  if (started !== null) {
    return (
      <AttemptPlayer
        key={started.attempt.attempt_id}
        initial={started.attempt}
        notice={started.created ? null : RESUMING_NOTICE}
      />
    );
  }

  return (
    <section aria-labelledby={headingId} data-testid="quiz-player-start" className="quiz-player-start page-shell page-shell--form">
      <header className="quiz-player-start__header">
        <p className="quiz-player__eyebrow">Diagnostic quiz</p>
        <h1 id={headingId} tabIndex={-1}>
          Quiz
        </h1>
        <p>Answer the questions one at a time. If you already started this quiz, your earlier attempt opens again.</p>
      </header>
      <div className="quiz-player-start__actions">
        <button
          type="button"
          className="btn btn--primary"
          disabled={submitDisabled}
          onClick={() => {
            if (pending || submitDisabled) return;
            void request.run().then(apply);
          }}
        >
          Start quiz
        </button>
      </div>
      {pending ? <PendingIndicator label="Starting quiz" /> : null}
      <ErrorBanner
        error={error}
        onRetry={() => void request.retry().then(apply)}
        retryDisabled={pending}
      />
      <StoredAttemptHistory />
    </section>
  );
}

/* -------------------------------------------------------------------------- */
/* Reopen a stored attempt (Req 9.15, 9.18)                                     */
/* -------------------------------------------------------------------------- */

type LoadOutcome = { kind: "loaded"; attempt: Attempt } | { kind: "notFound" };

function ReopenView({ attemptId }: { attemptId: string }) {
  const { user, getClient } = useSession();
  const userId = user?.id ?? "";
  const headingId = useId();
  const [attempt, setAttempt] = useState<Attempt | null>(null);
  const [gone, setGone] = useState(false);

  const request = useRequest<LoadOutcome>(LOAD_KEY, async (signal) => {
    try {
      return { kind: "loaded", attempt: await getClient().getAttempt(attemptId, { signal }) };
    } catch (err) {
      if (errorStatus(err) === 404) return { kind: "notFound" };
      throw err;
    }
  });
  const { run, pending, error } = request;

  function apply(outcome: LoadOutcome | undefined): void {
    if (outcome === undefined) return;
    if (outcome.kind === "notFound") {
      if (userId !== "") removeAttempt(userId, attemptId);
      setGone(true);
      return;
    }
    setAttempt(outcome.attempt);
  }

  useEffect(() => {
    let active = true;
    void run().then((outcome) => {
      if (active) apply(outcome);
    });
    return () => {
      active = false;
    };
    // `apply` only uses setters and stable ids of this attempt.
  }, [attemptId, run]);

  if (gone) {
    return (
      <section aria-labelledby={headingId} data-testid="attempt-gone">
        <h1 id={headingId} tabIndex={-1}>
          Attempt not available
        </h1>
        <p role="status">{ATTEMPT_GONE_MESSAGE}</p>
        <p>
          <Link to="/quizzes">Back to quizzes</Link>
        </p>
      </section>
    );
  }

  if (attempt !== null) return <AttemptPlayer key={attempt.attempt_id} initial={attempt} notice={null} />;

  return (
    <section aria-labelledby={headingId} data-testid="quiz-player-loading">
      <h1 id={headingId} tabIndex={-1}>
        Quiz attempt
      </h1>
      {pending ? <PendingIndicator label="Loading attempt" /> : null}
      <ErrorBanner
        error={error}
        onRetry={() => void request.retry().then(apply)}
        retryDisabled={pending}
      />
    </section>
  );
}

/* -------------------------------------------------------------------------- */
/* Attempt player                                                              */
/* -------------------------------------------------------------------------- */

type SubmitOutcome =
  | { kind: "submitted"; questionId: string; answer: string; response: AnswerSubmitResponse }
  | { kind: "ended" }
  | { kind: "alreadyEvaluated"; questionId: string }
  | { kind: "invalidFormat"; questionId: string; message: string };

interface Draft {
  choice: string | null;
  text: string;
}

interface Submission {
  answer: string;
  status: string;
}

const EMPTY_DRAFT: Draft = { choice: null, text: "" };

function statusLabel(status: string | undefined): string | null {
  if (status === "failed") return EVALUATION_FAILED_LABEL;
  if (status === "pending") return EVALUATION_PENDING_LABEL;
  return null;
}

interface AttemptPlayerProps {
  initial: Attempt;
  notice: string | null;
}

function AttemptPlayer({ initial, notice }: AttemptPlayerProps) {
  const { getClient } = useSession();
  const baseId = useId();
  const questions = useMemo<QuestionPreview[]>(() => initial.questions ?? [], [initial]);

  const [answered, setAnswered] = useState<Set<string>>(() => new Set(initial.answered_question_ids ?? []));
  const [progress, setProgress] = useState(initial.progress);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [submissions, setSubmissions] = useState<Record<string, Submission>>({});
  const [fieldError, setFieldError] = useState<{ questionId: string; message: string } | null>(null);
  const [endedByServer, setEndedByServer] = useState(false);
  const [now, setNow] = useState(() => Date.now());

  // The answer of the last submit. The request function reads it, so a retry resends it.
  const submissionRef = useRef<{ questionId: string; answer: string } | null>(null);

  const request = useRequest<SubmitOutcome>(
    ANSWER_KEY,
    async (signal) => {
      const body = submissionRef.current;
      if (body === null) throw new Error("No answer to send.");
      try {
        const response = await getClient().submitAnswer(
          initial.attempt_id,
          { question_id: body.questionId, answer: body.answer },
          { signal },
        );
        return { kind: "submitted", questionId: body.questionId, answer: body.answer, response };
      } catch (err) {
        const code = errorCode(err);
        if (code === "ATTEMPT_EXPIRED" || code === "ATTEMPT_NOT_IN_PROGRESS") return { kind: "ended" };
        if (code === "ANSWER_ALREADY_EVALUATED") return { kind: "alreadyEvaluated", questionId: body.questionId };
        if (code === "INVALID_ANSWER_FORMAT") {
          return { kind: "invalidFormat", questionId: body.questionId, message: errorText(err) };
        }
        throw err;
      }
    },
    { slowCall: true, knownFields: ANSWER_FIELDS },
  );
  const { pending, submitDisabled, retryDisabled, error } = request;

  // Remaining time (Req 9.12): refreshed every REMAINING_TIME_REFRESH_MS, at most 60 s.
  const expiresAt = initial.expires_at ?? null;
  const timed = expiresAt !== null && initial.status === "in_progress";
  useEffect(() => {
    if (!timed) return undefined;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), REMAINING_TIME_REFRESH_MS);
    return () => clearInterval(timer);
  }, [timed]);
  const expired = timed && expiresAt !== null && hasExpired(expiresAt, now);
  const minutesLeft = timed && expiresAt !== null ? remainingMinutes(expiresAt, now) : null;
  const ended = endedByServer || expired || initial.status !== "in_progress";

  const next = nextUnansweredQuestion(questions, answered);
  const current = questions.find((q) => q.id === selectedId) ?? next;
  const allAnswered = questions.length > 0 && next === null;
  const showResults = initial.status === "completed" && Array.isArray(initial.results);

  function apply(outcome: SubmitOutcome | undefined): void {
    if (outcome === undefined) return;
    switch (outcome.kind) {
      case "submitted": {
        const nextAnswered = new Set(answered);
        nextAnswered.add(outcome.questionId);
        setAnswered(nextAnswered);
        setProgress(outcome.response.progress);
        setSubmissions((prev) => ({
          ...prev,
          [outcome.questionId]: { answer: outcome.answer, status: outcome.response.evaluation_status },
        }));
        setFieldError(null);
        setSelectedId(null);
        return;
      }
      case "ended":
        setEndedByServer(true);
        return;
      case "alreadyEvaluated": {
        const nextAnswered = new Set(answered);
        nextAnswered.add(outcome.questionId);
        setAnswered(nextAnswered);
        setProgress({ answered: nextAnswered.size, total: progress.total });
        setFieldError(null);
        setSelectedId(null);
        return;
      }
      case "invalidFormat":
        setFieldError({ questionId: outcome.questionId, message: outcome.message });
        return;
    }
  }

  function send(questionId: string, answer: string): void {
    submissionRef.current = { questionId, answer };
    void request.run().then(apply);
  }

  function updateDraft(questionId: string, patch: Partial<Draft>): void {
    setDrafts((prev) => ({ ...prev, [questionId]: { ...(prev[questionId] ?? EMPTY_DRAFT), ...patch } }));
    setFieldError(null);
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (current === null || pending || submitDisabled || ended || answered.has(current.id)) return;
    const draft = drafts[current.id] ?? EMPTY_DRAFT;
    const check = validateAnswer({
      questionType: current.question_type,
      choice: draft.choice,
      text: draft.text,
    });
    if (!check.ok) {
      setFieldError({ questionId: current.id, message: check.message });
      return;
    }
    setFieldError(null);
    const answer =
      current.question_type === "short_answer"
        ? buildAnswerValue({ type: "short_answer", text: draft.text })
        : current.question_type === "true_false"
          ? buildAnswerValue({ type: "true_false", choice: draft.choice === "true" ? "true" : "false" })
          : buildAnswerValue({ type: "multiple_choice", selectedKey: draft.choice ?? "" });
    send(current.id, answer);
  }

  const serverAnswerError = error?.kind === "field" ? error.fieldErrors.answer : undefined;
  const answerError =
    current !== null && fieldError?.questionId === current.id ? fieldError.message : serverAnswerError;

  const attention = questions.filter((q) => statusLabel(submissions[q.id]?.status) !== null);
  const inputId = `${baseId}-answer`;
  const currentAnswered = current !== null && answered.has(current.id);
  const inputsLocked = pending || ended || currentAnswered;
  const currentIndex = current === null ? -1 : questions.findIndex((q) => q.id === current.id);
  const questionById = new Map(questions.map((q) => [q.id, q]));

  return (
    <section aria-labelledby={`${baseId}-heading`} data-testid="quiz-player" className="quiz-player page-shell page-shell--form">
      <header className="quiz-player__header">
        <div className="quiz-player__title-group">
          <p className="quiz-player__eyebrow">Diagnostic quiz</p>
          <h1 id={`${baseId}-heading`} tabIndex={-1}>
            {initial.quiz_title}
          </h1>
        </div>
        <div className="quiz-player__status" aria-label="Quiz progress and time remaining">
          <p data-testid="quiz-progress" aria-live="polite" className="quiz-player__progress">
            {`${progress.answered} of ${progress.total} answered`}
          </p>
          {minutesLeft !== null && !ended ? (
            <p data-testid="quiz-remaining-time" className="quiz-player__time">
              {`Time remaining: ${minutesLeft} ${minutesLeft === 1 ? "minute" : "minutes"}`}
            </p>
          ) : null}
        </div>
      </header>

      {notice !== null ? (
        <p role="status" data-testid="quiz-resume-notice" className="notice notice--neutral">
          {notice}
        </p>
      ) : null}

      {ended ? (
        <p role="alert" data-testid="quiz-attempt-ended" className="notice notice--warning">
          {ATTEMPT_ENDED_MESSAGE}
        </p>
      ) : null}

      {allAnswered ? (
        <Card as="section" aria-label="Summary" data-testid="quiz-summary" className="quiz-player__completion">
          <p className="quiz-player__eyebrow">Quiz complete</p>
          <h2>Ready to review your gaps?</h2>
          <p>{`You answered ${answered.size} of ${questions.length} questions.`}</p>
          <div className="action-cluster quiz-player__completion-actions">
            <Link to="/gaps" className="btn btn--primary">
              Review gaps
            </Link>
            <Link to="/dashboard" className="btn btn--secondary">
              Return to dashboard
            </Link>
          </div>
        </Card>
      ) : null}

      {showResults ? <ResultsView attempt={initial} questionById={questionById} /> : null}

      {!allAnswered && current !== null ? (
        <>
          <nav aria-label="Questions" data-testid="quiz-navigation" className="quiz-player__navigation">
            <ol className="quiz-player__question-list">
              {questions.map((question, index) => (
                <li key={question.id}>
                  <button
                    type="button"
                    className="btn btn--quiet btn--compact quiz-player__question-link"
                    disabled={pending}
                    aria-current={question.id === current.id ? "step" : undefined}
                    onClick={() => {
                      setSelectedId(question.id);
                      setFieldError(null);
                    }}
                  >
                    {`Question ${index + 1}${answered.has(question.id) ? " (answered)" : ""}`}
                  </button>
                </li>
              ))}
            </ol>
          </nav>

          <form onSubmit={handleSubmit} noValidate aria-label="Answer" data-testid="quiz-answer-form" className="card quiz-player__question-surface">
            <header className="quiz-player__question-header">
              <p className="quiz-player__eyebrow" data-testid="quiz-question-heading">{`Question ${currentIndex + 1} of ${questions.length}`}</p>
              <h2 data-testid="quiz-question-text">{current.question_text}</h2>
            </header>
            <fieldset
              id={inputId}
              className="fieldset quiz-player__answer-fieldset"
              disabled={inputsLocked}
              {...(current.question_type === "short_answer" ? {} : fieldErrorProps(inputId, answerError))}
            >
              <legend className="visually-hidden">Your answer</legend>
              <QuestionControl
                question={current}
                draft={drafts[current.id] ?? EMPTY_DRAFT}
                groupName={`${baseId}-${current.id}`}
                textId={`${inputId}-text`}
                error={answerError}
                onChange={(patch) => updateDraft(current.id, patch)}
              />
            </fieldset>
            <FieldError controlId={current.question_type === "short_answer" ? `${inputId}-text` : inputId} message={answerError} />

            {currentAnswered ? <p className="quiz-player__answered-note">You have already answered this question.</p> : null}
            {statusLabel(submissions[current.id]?.status) !== null ? (
              <p data-testid="quiz-question-status" className="quiz-player__question-status">{statusLabel(submissions[current.id]?.status)}</p>
            ) : null}

            {current.citations && current.citations.length > 0 ? (
              <details className="quiz-player__sources">
                <summary>{`Sources (${current.citations.length})`}</summary>
                <Citations citations={current.citations} />
              </details>
            ) : null}

            <div className="quiz-player__submit-action">
              <button type="submit" className="btn btn--primary btn--block" disabled={inputsLocked || submitDisabled}>
                Submit answer
              </button>
            </div>
          </form>
        </>
      ) : null}

      {pending ? <PendingIndicator label="Submitting answer" slowCall slowCallMessage={request.slowCallMessage ?? undefined} /> : null}

      <ErrorBanner
        error={error}
        onRetry={() => void request.retry().then(apply)}
        retryDisabled={pending || retryDisabled}
      />

      {attention.length > 0 ? (
        <Card as="section" aria-label="Answers needing attention" data-testid="quiz-attention" className="quiz-player__attention">
          <h2>Answers needing attention</h2>
          <ul className="quiz-player__attention-list">
            {attention.map((question) => {
              const submission = submissions[question.id];
              const status = submission?.status;
              const index = questions.findIndex((q) => q.id === question.id);
              return (
                <li key={question.id} data-testid="quiz-attention-item" className="quiz-player__attention-item">
                  <div>
                    <span>{`Question ${index + 1}: `}</span>
                    <span data-testid="quiz-attention-label">{statusLabel(status)}</span>
                  </div>
                  <button
                    type="button"
                    className="btn btn--secondary"
                    disabled={status === "pending" || pending || submitDisabled || ended}
                    onClick={() => {
                      if (submission !== undefined) send(question.id, submission.answer);
                    }}
                  >
                    {`Resubmit question ${index + 1}`}
                  </button>
                </li>
              );
            })}
          </ul>
        </Card>
      ) : null}

      <p className="quiz-player__back-link">
        <Link to="/quizzes" className="btn btn--quiet">
          Back to quizzes
        </Link>
      </p>
    </section>
  );
}

/* -------------------------------------------------------------------------- */
/* Per-type answer controls (Req 9.3)                                           */
/* -------------------------------------------------------------------------- */

interface QuestionControlProps {
  question: QuestionPreview;
  draft: Draft;
  groupName: string;
  textId: string;
  error: string | undefined;
  onChange: (patch: Partial<Draft>) => void;
}

function QuestionControl({ question, draft, groupName, textId, error, onChange }: QuestionControlProps) {
  if (question.question_type === "short_answer") {
    return (
      <div className="field quiz-player__short-answer">
        <label htmlFor={textId} className="field__label">Your answer</label>
        <textarea
          id={textId}
          className="textarea"
          rows={6}
          value={draft.text}
          onChange={(e) => onChange({ text: e.target.value })}
          {...fieldErrorProps(textId, error)}
        />
      </div>
    );
  }

  const choices: Array<{ value: string; label: string }> =
    question.question_type === "true_false"
      ? [
          { value: "true", label: "True" },
          { value: "false", label: "False" },
        ]
      : Object.entries(question.options ?? {})
          .sort(([a], [b]) => a.localeCompare(b))
          .map(([key, text]) => ({ value: key, label: `${key}. ${text}` }));

  return (
    <div role="radiogroup" aria-label="Answer choices" className="quiz-player__choices">
      {choices.map((choice) => {
        const id = `${groupName}-${choice.value}`;
        return (
          <label key={choice.value} htmlFor={id} className="choice quiz-player__answer-choice">
            <input
              id={id}
              type="radio"
              name={groupName}
              value={choice.value}
              checked={draft.choice === choice.value}
              onChange={() => onChange({ choice: choice.value })}
            />
            <span className="choice__text">{choice.label}</span>
          </label>
        );
      })}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Results (Req 9.14)                                                          */
/* -------------------------------------------------------------------------- */

interface ResultsViewProps {
  attempt: Attempt;
  questionById: ReadonlyMap<string, QuestionPreview>;
}

function ResultsView({ attempt, questionById }: ResultsViewProps) {
  const results = attempt.results ?? [];
  return (
    <section aria-label="Results" data-testid="quiz-results" className="card quiz-player__results">
      <h2>Results</h2>
      <p data-testid="quiz-total-score" className="quiz-player__total-score">{`Total score: ${formatScore(attempt.total_score)}`}</p>
      <ol className="quiz-player__results-list">
        {results.map((result) => {
          const question = questionById.get(result.question_id);
          const correctness =
            result.is_correct === true ? "Correct" : result.is_correct === false ? "Incorrect" : "Not graded";
          return (
            <li key={result.question_id} data-testid="quiz-result-item" className="quiz-player__result-item">
              {question ? <p>{question.question_text}</p> : null}
              <p>{`Your answer: ${result.student_answer}`}</p>
              <p>{`Score: ${formatScore(result.score)}`}</p>
              <p>{`Result: ${correctness}`}</p>
              {result.feedback ? <p>{`Feedback: ${result.feedback}`}</p> : null}
              <Citations citations={result.citations} />
            </li>
          );
        })}
      </ol>
    </section>
  );
}
