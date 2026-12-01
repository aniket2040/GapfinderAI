/**
 * Class_Manager class detail: enrollment form and enrolled-student list
 * (Req 15.4 to 15.9, 15.12).
 *
 * - The enrollment input takes emails and student ids separated by commas, spaces, tabs or
 *   new lines. `parseReferences` removes duplicates and classifies each reference.
 * - A reference count of 0 or above 100, or a student id that is not a UUID, keeps the form
 *   unsubmitted with the input unchanged and a message next to the input.
 * - After the request returns, each reference shows its outcome, the four totals are shown,
 *   and the enrolled-student list and the student count are requested again.
 * - The enrolled students are requested in pages of up to 50 and shown ordered by full name,
 *   case-insensitive, with the total student count and previous and next page controls.
 * - A 404 for the class id shows the "not found" screen (Req 4.7).
 */
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import type { EnrollRequest, EnrollResponse, StudentListResponse } from "@gapfinder/api-client";

import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
import { PendingIndicator } from "../../components/PendingIndicator";
import { parseReferences, findMalformedStudentIds, isReferenceCountValid, MAX_ENROLLMENT_REFERENCES } from "../../logic/enrollment/enrollmentParser";
import { formatLocalDate } from "../../logic/format/dates";
import { sortByKeyCaseInsensitive } from "../../logic/format/sort";
import { useRequest } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";
import { NotFoundScreen } from "../shared/NotFoundScreen";
import { PageControls } from "./PageControls";

export const STUDENT_PAGE_SIZE = 50;

const ENROLL_FIELDS = ["emails", "student_ids"];

export const OUTCOME_LABELS: Readonly<Record<string, string>> = {
  enrolled: "Enrolled",
  already_enrolled: "Already enrolled",
  not_found: "Not found",
  not_a_student: "Not a student",
};

export function outcomeLabel(status: string): string {
  return OUTCOME_LABELS[status] ?? status;
}

/** Message next to the enrollment input for an invalid input, or `null` when it can be sent. */
export function enrollmentInputError(input: string): string | null {
  const references = parseReferences(input);
  if (!isReferenceCountValid(references)) {
    return `Enter 1 to ${MAX_ENROLLMENT_REFERENCES} different student emails or ids. Current count: ${references.length}`;
  }
  const malformed = findMalformedStudentIds(references);
  if (malformed.length > 0) {
    return `These student ids are not valid UUIDs: ${malformed.join(", ")}`;
  }
  return null;
}

/** Request body for a valid enrollment input. */
export function buildEnrollRequest(input: string): EnrollRequest {
  const references = parseReferences(input);
  const emails = references.filter((ref) => ref.kind === "email").map((ref) => ref.raw);
  const studentIds = references.filter((ref) => ref.kind === "studentId").map((ref) => ref.raw);
  const body: EnrollRequest = {};
  if (emails.length > 0) body.emails = emails;
  if (studentIds.length > 0) body.student_ids = studentIds;
  return body;
}

function errorStatus(err: unknown): number | undefined {
  if (typeof err !== "object" || err === null) return undefined;
  const status = (err as { status?: unknown }).status;
  return typeof status === "number" ? status : undefined;
}

type StudentsOutcome = { kind: "loaded"; response: StudentListResponse } | { kind: "notFound" };
type EnrollOutcome = { kind: "enrolled"; response: EnrollResponse } | { kind: "notFound" };

export function ClassDetailScreen() {
  const { classId } = useParams();
  if (classId === undefined) return <NotFoundScreen resourceType="class" />;
  return <ClassDetailView key={classId} classId={classId} />;
}

function ClassDetailView({ classId }: { classId: string }) {
  const { getClient } = useSession();
  const location = useLocation();
  const baseId = useId();
  const inputId = `${baseId}-references`;
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const stateName = (location.state as { className?: unknown } | null)?.className;
  const className = typeof stateName === "string" && stateName !== "" ? stateName : null;

  const [offset, setOffset] = useState(0);
  const [input, setInput] = useState("");
  const [inputError, setInputError] = useState<string | null>(null);
  const [result, setResult] = useState<EnrollResponse | null>(null);
  const [missing, setMissing] = useState(false);
  // The body of the last valid submit. The request function reads it, so a retry resends it.
  const bodyRef = useRef<EnrollRequest | null>(null);

  const students = useRequest<StudentsOutcome>(`classes:students:${classId}`, async (signal) => {
    try {
      const response = await getClient().listClassStudents(
        classId,
        { limit: STUDENT_PAGE_SIZE, offset },
        { signal },
      );
      return { kind: "loaded", response };
    } catch (err) {
      if (errorStatus(err) === 404) return { kind: "notFound" };
      throw err;
    }
  });
  const { run: loadStudents } = students;

  function applyStudents(outcome: StudentsOutcome | undefined): void {
    if (outcome?.kind === "notFound") setMissing(true);
  }

  useEffect(() => {
    void loadStudents().then(applyStudents);
  }, [offset, loadStudents]);

  const enroll = useRequest<EnrollOutcome>(
    `classes:enroll:${classId}`,
    async (signal) => {
      const body = bodyRef.current;
      if (body === null) throw new Error("No enrollment request to send.");
      try {
        const response = await getClient().enrollStudents(classId, body, { signal });
        return { kind: "enrolled", response };
      } catch (err) {
        if (errorStatus(err) === 404) return { kind: "notFound" };
        throw err;
      }
    },
    { knownFields: ENROLL_FIELDS },
  );

  function applyEnroll(outcome: EnrollOutcome | undefined): void {
    if (outcome === undefined) return;
    if (outcome.kind === "notFound") {
      setMissing(true);
      return;
    }
    setResult(outcome.response);
    // Req 15.8: reload the student count and the enrolled-student list.
    void loadStudents().then(applyStudents);
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (enroll.pending || enroll.submitDisabled) return;
    const message = enrollmentInputError(input);
    setInputError(message);
    if (message !== null) {
      inputRef.current?.focus();
      return;
    }
    bodyRef.current = buildEnrollRequest(input);
    setResult(null);
    void enroll.run().then(applyEnroll);
  }

  if (missing) return <NotFoundScreen resourceType="class" />;

  const serverErrors = enroll.error?.kind === "field" ? enroll.error.fieldErrors : {};
  const shownInputError = inputError ?? serverErrors.emails ?? serverErrors.student_ids;
  const liveReferenceCount = parseReferences(input).length;

  const page = students.data?.kind === "loaded" ? students.data.response : null;
  const rows = page === null ? [] : sortByKeyCaseInsensitive(page.students, (student) => student.full_name);

  return (
    <section aria-labelledby={`${baseId}-heading`} data-testid="class-detail-screen">
      <p>
        <Link to="/classes">Back to classes</Link>
      </p>
      <h1 id={`${baseId}-heading`} tabIndex={-1}>
        {className === null ? "Class" : `Class: ${className}`}
      </h1>
      <p>
        <Link to={`/classes/${classId}/analytics`}>View class analytics</Link>
      </p>

      <form onSubmit={handleSubmit} noValidate aria-label="Enroll students" data-testid="enroll-form">
        <h2>Enroll students</h2>
        <div>
          <label htmlFor={inputId}>Student emails or ids, separated by commas, spaces or new lines</label>
          <textarea
            id={inputId}
            ref={inputRef}
            rows={5}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            {...fieldErrorProps(inputId, shownInputError)}
          />
          <p style={{ margin: 0 }} data-testid="reference-count">{`${liveReferenceCount} of ${MAX_ENROLLMENT_REFERENCES} references`}</p>
          <FieldError controlId={inputId} message={shownInputError} />
        </div>
        <button type="submit" disabled={enroll.submitDisabled}>
          Enroll students
        </button>
        {enroll.pending ? <PendingIndicator label="Enrolling students" /> : null}
        <ErrorBanner
          error={enroll.error}
          onRetry={() => void enroll.retry().then(applyEnroll)}
          retryDisabled={enroll.pending}
        />
      </form>

      {result !== null ? (
        <section aria-label="Enrollment results" data-testid="enroll-results">
          <h2>Enrollment results</h2>
          <ul data-testid="enroll-totals" aria-label="Totals">
            <li>{`Enrolled: ${result.enrolled}`}</li>
            <li>{`Already enrolled: ${result.already_enrolled}`}</li>
            <li>{`Not found: ${result.not_found}`}</li>
            <li>{`Not a student: ${result.not_a_student}`}</li>
          </ul>
          <ul aria-label="Outcome per reference" data-testid="enroll-outcomes">
            {result.outcomes.map((outcome, index) => (
              <li key={`${outcome.reference}-${index}`} data-testid="enroll-outcome" data-status={outcome.status}>
                {`${outcome.reference}: ${outcomeLabel(outcome.status)}`}
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      <section aria-label="Enrolled students" data-testid="student-list">
        <h2>Enrolled students</h2>
        {students.pending ? <PendingIndicator label="Loading students" /> : null}
        <ErrorBanner
          error={students.error}
          onRetry={() => void students.retry().then(applyStudents)}
          retryDisabled={students.pending}
        />
        {page !== null ? (
          <>
            {rows.length === 0 ? (
              <p data-testid="student-list-empty">No students are enrolled on this page.</p>
            ) : (
              <table aria-label="Enrolled students ordered by full name">
                <thead>
                  <tr>
                    <th scope="col">Full name</th>
                    <th scope="col">Email</th>
                    <th scope="col">Enrolled</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((student) => (
                    <tr key={student.student_id} data-testid="student-row">
                      <th scope="row">{student.full_name}</th>
                      <td>{student.email}</td>
                      <td>{student.enrolled_at ? formatLocalDate(student.enrolled_at) : "Not available"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            <PageControls
              noun="students"
              total={page.total}
              offset={page.offset ?? offset}
              count={page.students.length}
              disabled={students.pending}
              onPrevious={() => setOffset((current) => Math.max(0, current - STUDENT_PAGE_SIZE))}
              onNext={() => setOffset((current) => current + STUDENT_PAGE_SIZE)}
            />
          </>
        ) : null}
      </section>
    </section>
  );
}
