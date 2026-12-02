/**
 * Class_Manager class list and create-class form (Req 15.1, 15.2, 15.3, 15.10, 15.11).
 *
 * The screen preserves the existing class-list, validation and request semantics while composing
 * them with the shared responsive presentation primitives.
 */
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import type { ClassInfo, ClassListResponse } from "@gapfinder/api-client";

import { Button, buttonClassName } from "../../components/Button";
import { Card } from "../../components/Card";
import { EmptyState } from "../../components/EmptyState";
import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
import { Notice } from "../../components/Notice";
import { PageHeader } from "../../components/PageHeader";
import { PendingIndicator } from "../../components/PendingIndicator";
import { formatLocalDate } from "../../logic/format/dates";
import { sortByKeyCaseInsensitive } from "../../logic/format/sort";
import { MAX_CLASS_DESCRIPTION_LENGTH, validateClassForm, type ClassFormErrors } from "../../logic/validators/classForm";
import { useRequest } from "../../requests/useRequest";
import { useSession } from "../../session/SessionProvider";
import { PageControls } from "./PageControls";

export const CLASS_PAGE_SIZE = 50;
export const CLASS_NAME_TAKEN_MESSAGE = "You already have a class with this name";

const LIST_KEY = "classes:list";
const CREATE_KEY = "classes:create";
const CREATE_FIELDS = ["name", "description"];

interface CreateBody {
  name: string;
  description: string | null;
}

type CreateOutcome = { kind: "created"; info: ClassInfo } | { kind: "nameTaken" };

function errorCode(err: unknown): string | undefined {
  if (typeof err !== "object" || err === null) return undefined;
  const code = (err as { code?: unknown }).code;
  return typeof code === "string" ? code : undefined;
}

export function ClassListScreen() {
  const { getClient } = useSession();
  const baseId = useId();
  const nameId = `${baseId}-name`;
  const descriptionId = `${baseId}-description`;

  const [offset, setOffset] = useState(0);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [localErrors, setLocalErrors] = useState<ClassFormErrors>({});
  const [nameTaken, setNameTaken] = useState(false);
  const [createdName, setCreatedName] = useState<string | null>(null);
  const nameRef = useRef<HTMLInputElement>(null);
  const descriptionRef = useRef<HTMLTextAreaElement>(null);
  const bodyRef = useRef<CreateBody | null>(null);

  const list = useRequest<ClassListResponse>(LIST_KEY, (signal) =>
    getClient().listClasses({ limit: CLASS_PAGE_SIZE, offset }, { signal }),
  );
  const { run: loadList } = list;
  useEffect(() => {
    void loadList();
  }, [offset, loadList]);

  const create = useRequest<CreateOutcome>(
    CREATE_KEY,
    async (signal) => {
      const body = bodyRef.current;
      if (body === null) throw new Error("No class request to send.");
      try {
        const info = await getClient().createClass(
          body.description === null ? { name: body.name } : { name: body.name, description: body.description },
          { signal },
        );
        return { kind: "created", info };
      } catch (err) {
        if (errorCode(err) === "CLASS_NAME_TAKEN") return { kind: "nameTaken" };
        throw err;
      }
    },
    { knownFields: CREATE_FIELDS },
  );

  function apply(outcome: CreateOutcome | undefined): void {
    if (outcome === undefined) return;
    if (outcome.kind === "nameTaken") {
      setNameTaken(true);
      nameRef.current?.focus();
      return;
    }
    setName("");
    setDescription("");
    setLocalErrors({});
    setNameTaken(false);
    setCreatedName(outcome.info.name);
    void loadList();
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (create.pending || create.submitDisabled) return;
    setNameTaken(false);
    setCreatedName(null);
    const result = validateClassForm(name, description);
    if (!result.ok) {
      setLocalErrors(result.errors);
      if (result.errors.name !== undefined) nameRef.current?.focus();
      else descriptionRef.current?.focus();
      return;
    }
    setLocalErrors({});
    bodyRef.current = { name: result.name, description: result.description === "" ? null : result.description };
    void create.run().then(apply);
  }

  const serverErrors = create.error?.kind === "field" ? create.error.fieldErrors : {};
  const nameError = localErrors.name ?? (nameTaken ? CLASS_NAME_TAKEN_MESSAGE : undefined) ?? serverErrors.name;
  const descriptionError = localErrors.description ?? serverErrors.description;
  const page = list.data;
  const classes = page === null ? [] : sortByKeyCaseInsensitive(page.classes, (item) => item.name);

  return (
    <section className="page-shell page-shell--wide teacher-class-screen stack stack--lg" aria-labelledby={`${baseId}-heading`} data-testid="class-list-screen">
      <PageHeader
        eyebrow="Teacher workspace"
        title="Classes"
        titleProps={{ id: `${baseId}-heading`, tabIndex: -1 }}
        description="Create classes, enroll students and review group progress."
        actions={<a className={buttonClassName({ variant: "primary" })} href="#create-class">Create a class</a>}
      />

      <Card as="section" className="teacher-class-form" id="create-class" aria-labelledby={`${baseId}-create-heading`}>
        <div className="teacher-class-form__header">
          <div>
            <h2 id={`${baseId}-create-heading`}>Create a class</h2>
            <p>Set a clear name now. You can add students after the class is created.</p>
          </div>
        </div>
        <form onSubmit={handleSubmit} noValidate aria-label="Create a class" data-testid="create-class-form" className="teacher-class-form__body">
          <div className="field">
            <label className="field__label" htmlFor={nameId}>Class name</label>
            <input
              id={nameId}
              ref={nameRef}
              className="input"
              type="text"
              value={name}
              autoComplete="off"
              onChange={(e) => setName(e.target.value)}
              {...fieldErrorProps(nameId, nameError)}
            />
            <FieldError controlId={nameId} message={nameError} />
          </div>
          <div className="field">
            <label className="field__label" htmlFor={descriptionId}>Description (optional)</label>
            <textarea
              id={descriptionId}
              ref={descriptionRef}
              className="textarea"
              rows={3}
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              {...fieldErrorProps(descriptionId, descriptionError)}
            />
            <p className="field__description">{`${description.length} of ${MAX_CLASS_DESCRIPTION_LENGTH} characters`}</p>
            <FieldError controlId={descriptionId} message={descriptionError} />
          </div>
          <div className="action-cluster teacher-class-form__actions">
            <Button type="submit" disabled={create.submitDisabled}>Create class</Button>
            {create.pending ? <PendingIndicator label="Creating class" /> : null}
          </div>
          <ErrorBanner error={create.error} onRetry={() => void create.retry().then(apply)} retryDisabled={create.pending} />
          {createdName !== null ? (
            <Notice variant="success" title="Class created" role="status" data-testid="class-created">
              {`Class "${createdName}" was created. You can enroll students from its class page.`}
            </Notice>
          ) : null}
        </form>
      </Card>

      <Card as="section" className="teacher-class-list" aria-labelledby={`${baseId}-list-heading`} data-testid="class-list">
        <div className="teacher-class-list__header">
          <div>
            <h2 id={`${baseId}-list-heading`}>Your classes</h2>
            <p>Open a class to add students or review its analytics.</p>
          </div>
          {page !== null ? <p className="teacher-class-list__total">{`Total classes: ${page.total}`}</p> : null}
        </div>
        {list.pending ? <PendingIndicator label="Loading classes" /> : null}
        <ErrorBanner error={list.error} onRetry={() => void list.retry()} retryDisabled={list.pending} />
        {page !== null ? (
          <>
            {classes.length === 0 ? (
              <EmptyState
                title="No classes yet"
                description="Create a class to begin enrolling students and viewing group progress."
                headingLevel={3}
                primaryAction={<a className={buttonClassName({ variant: "primary" })} href="#create-class">Create a class</a>}
                data-testid="class-list-empty"
              />
            ) : (
              <div className="table-wrap" role="region" aria-label="Classes ordered by name">
                <table className="data-table data-table--stacked" aria-label="Classes ordered by name">
                  <caption className="visually-hidden">Classes ordered by name</caption>
                  <thead>
                    <tr>
                      <th scope="col">Name</th>
                      <th scope="col">Description</th>
                      <th scope="col">Students</th>
                      <th scope="col">Created</th>
                      <th scope="col">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {classes.map((item) => (
                      <tr key={item.id} data-testid="class-row">
                        <th scope="row" data-label="Name">
                          <Link to={`/classes/${item.id}`} state={{ className: item.name }}>{item.name}</Link>
                        </th>
                        <td data-label="Description">{item.description ?? "No description"}</td>
                        <td className="data-table__numeric" data-label="Students">{item.student_count}</td>
                        <td data-label="Created">{item.created_at ? formatLocalDate(item.created_at) : "Not available"}</td>
                        <td className="data-table__actions" data-label="Actions">
                          <div className="action-cluster">
                            <Link to={`/classes/${item.id}`} state={{ className: item.name }} className={buttonClassName({ variant: "secondary", size: "compact" })}>Open class</Link>
                            <Link to={`/classes/${item.id}/analytics`} className={buttonClassName({ variant: "quiet", size: "compact" })} aria-label={`Analytics for ${item.name}`}>Analytics</Link>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <PageControls
              noun="classes"
              total={page.total}
              offset={page.offset ?? offset}
              count={page.classes.length}
              disabled={list.pending}
              onPrevious={() => setOffset((current) => Math.max(0, current - CLASS_PAGE_SIZE))}
              onNext={() => setOffset((current) => current + CLASS_PAGE_SIZE)}
            />
          </>
        ) : null}
      </Card>
    </section>
  );
}
