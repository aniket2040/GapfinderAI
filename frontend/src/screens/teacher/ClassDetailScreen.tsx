/**
 * Class_Manager class detail: enrollment form and enrolled-student list
 * (Req 15.4 to 15.9, 15.12).
 *
 * The screen keeps the existing enrollment and pagination semantics while presenting them as
 * responsive data rows, a consistent form surface and a compact outcome summary.
 */
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import type { EnrollRequest, EnrollResponse, StudentListResponse } from "@gapfinder/api-client";

import { Button, buttonClassName } from "../../components/Button";
import { Card, SectionCard } from "../../components/Card";
import { EmptyState } from "../../components/EmptyState";
import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
import { Notice } from "../../components/Notice";
import { PageHeader } from "../../components/PageHeader";
import { PendingIndicator } from "../../components/PendingIndicator";
import { formatLocalDate } from "../../logic/format/dates";
import { sortByKeyCaseInsensitive } from "../../logic/format/sort";
import { parseReferences, findMalformedStudentIds, isReferenceCountValid, MAX_ENROLLMENT_REFERENCES } from "../../logic/enrollment/enrollmentParser";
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
  const bodyRef = useRef<EnrollRequest | null>(null);

  const students = useRequest<StudentsOutcome>(`classes:students:${classId}`, async (signal) => {
    try {
      const response = await getClient().listClassStudents(classId, { limit: STUDENT_PAGE_SIZE, offset }, { signal });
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
  const title = className === null ? "Class" : className;

  return (
    <section className="page-shell page-shell--wide teacher-class-screen stack stack--lg" aria-labelledby={`${baseId}-heading`} data-testid="class-detail-screen">
      <p className="teacher-class-screen__back"><Link to="/classes" className={buttonClassName({ variant: "quiet", size: "compact" })}>Back to classes</Link></p>
      <PageHeader
        eyebrow="Teacher workspace"
        title={title}
        titleProps={{ id: `${baseId}-heading`, tabIndex: -1 }}
        description="Enroll students and keep the class roster up to date."
        actions={<Link to={`/classes/${classId}/analytics`} className={buttonClassName({ variant: "secondary" })}>View class analytics</Link>}
      />

      <Card as="section" className="teacher-class-form" aria-labelledby={`${baseId}-enroll-heading`}>
        <div className="teacher-class-form__header">
          <div>
            <h2 id={`${baseId}-enroll-heading`}>Enroll students</h2>
            <p>Paste student emails or IDs. Duplicates are counted once before enrollment.</p>
          </div>
        </div>
        <form onSubmit={handleSubmit} noValidate aria-label="Enroll students" data-testid="enroll-form" className="teacher-class-form__body">
          <div className="field">
            <label className="field__label" htmlFor={inputId}>Student emails or ids, separated by commas, spaces or new lines</label>
            <textarea
              id={inputId}
              ref={inputRef}
              className="textarea"
              rows={5}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              {...fieldErrorProps(inputId, shownInputError)}
            />
            <p className="field__description" data-testid="reference-count">{`${liveReferenceCount} of ${MAX_ENROLLMENT_REFERENCES} references`}</p>
            <FieldError controlId={inputId} message={shownInputError} />
          </div>
          <div className="action-cluster teacher-class-form__actions">
            <Button type="submit" disabled={enroll.submitDisabled}>Enroll students</Button>
            {enroll.pending ? <PendingIndicator label="Enrolling students" /> : null}
          </div>
          <ErrorBanner error={enroll.error} onRetry={() => void enroll.retry().then(applyEnroll)} retryDisabled={enroll.pending} />
        </form>
      </Card>

      {result !== null ? (
        <SectionCard title="Enrollment results" headingId={`${baseId}-results-heading`} data-testid="enroll-results" className="teacher-enrollment-results">
          <Notice variant="success" title="Enrollment processed" role="status">
            Review the outcomes below. The roster has been refreshed with any newly enrolled students.
          </Notice>
          <ul className="teacher-enrollment-summary" data-testid="enroll-totals" aria-label="Totals">
            <li><span>Enrolled</span><strong>{result.enrolled}</strong></li>
            <li><span>Already enrolled</span><strong>{result.already_enrolled}</strong></li>
            <li><span>Not found</span><strong>{result.not_found}</strong></li>
            <li><span>Not a student</span><strong>{result.not_a_student}</strong></li>
          </ul>
          <ul className="data-list teacher-enrollment-outcomes" aria-label="Outcome per reference" data-testid="enroll-outcomes">
            {result.outcomes.map((outcome, index) => (
              <li key={`${outcome.reference}-${index}`} className="data-list__row" data-testid="enroll-outcome" data-status={outcome.status}>
                <div className="data-list__main">
                  <span className="data-list__primary">{outcome.reference}</span>
                </div>
                <span className="badge">{outcomeLabel(outcome.status)}</span>
              </li>
            ))}
          </ul>
        </SectionCard>
      ) : null}

      <Card as="section" className="teacher-class-list" aria-labelledby={`${baseId}-students-heading`} data-testid="student-list">
        <div className="teacher-class-list__header">
          <div>
            <h2 id={`${baseId}-students-heading`}>Enrolled students</h2>
            <p>Students are listed alphabetically by full name.</p>
          </div>
          {page !== null ? <p className="teacher-class-list__total">{`Total students: ${page.total}`}</p> : null}
        </div>
        {students.pending ? <PendingIndicator label="Loading students" /> : null}
        <ErrorBanner error={students.error} onRetry={() => void students.retry().then(applyStudents)} retryDisabled={students.pending} />
        {page !== null ? (
          <>
            {rows.length === 0 ? (
              <EmptyState
                title="No students enrolled"
                description="Use the enrollment form above to add students to this class."
                headingLevel={3}
                primaryAction={<a className={buttonClassName({ variant: "primary" })} href={`#${inputId}`}>Enroll students</a>}
                data-testid="student-list-empty"
              />
            ) : (
              <div className="table-wrap" role="region" aria-label="Enrolled students ordered by full name">
                <table className="data-table data-table--stacked" aria-label="Enrolled students ordered by full name">
                  <caption className="visually-hidden">Enrolled students ordered by full name</caption>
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
                        <th scope="row" data-label="Full name">{student.full_name}</th>
                        <td data-label="Email">{student.email}</td>
                        <td data-label="Enrolled">{student.enrolled_at ? formatLocalDate(student.enrolled_at) : "Not available"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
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
      </Card>
    </section>
  );
}
