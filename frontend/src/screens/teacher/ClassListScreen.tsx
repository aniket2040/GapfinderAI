/**
 * Class_Manager class list and create-class form (Req 15.1, 15.2, 15.3, 15.10, 15.11).
 *
 * - The list is requested in pages of up to 50 classes and shown ordered by name,
 *   case-insensitive, with name, description, student count and creation date. The total
 *   class count and the previous and next page controls sit under it.
 * - The create-class form validates the trimmed name (1 to 200 characters) and the
 *   description (at most 2000 characters) before it sends anything.
 * - `CLASS_NAME_TAKEN` is turned into an outcome inside the request function, so the
 *   message appears next to the name field and the entered values stay. Every other
 *   failure goes through `useRequest` and `ErrorBanner`.
 * - After a successful create the form is cleared and the list is requested again.
 */
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import type { ClassInfo, ClassListResponse } from "@gapfinder/api-client";

import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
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
  // The body of the last valid submit. The request function reads it, so a retry resends it.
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
    // Req 15.11: clear the form and show the new class in the list.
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
    <section aria-labelledby={`${baseId}-heading`} data-testid="class-list-screen">
      <h1 id={`${baseId}-heading`} tabIndex={-1}>
        Classes
      </h1>

      <form onSubmit={handleSubmit} noValidate aria-label="Create a class" data-testid="create-class-form">
        <h2>Create a class</h2>
        <div>
          <label htmlFor={nameId}>Class name</label>
          <input
            id={nameId}
            ref={nameRef}
            type="text"
            value={name}
            autoComplete="off"
            onChange={(e) => setName(e.target.value)}
            {...fieldErrorProps(nameId, nameError)}
          />
          <FieldError controlId={nameId} message={nameError} />
        </div>
        <div>
          <label htmlFor={descriptionId}>Description (optional)</label>
          <textarea
            id={descriptionId}
            ref={descriptionRef}
            rows={3}
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            {...fieldErrorProps(descriptionId, descriptionError)}
          />
          <p style={{ margin: 0 }}>{`${description.length} of ${MAX_CLASS_DESCRIPTION_LENGTH} characters`}</p>
          <FieldError controlId={descriptionId} message={descriptionError} />
        </div>
        <button type="submit" disabled={create.submitDisabled}>
          Create class
        </button>
        {create.pending ? <PendingIndicator label="Creating class" /> : null}
        <ErrorBanner
          error={create.error}
          onRetry={() => void create.retry().then(apply)}
          retryDisabled={create.pending}
        />
        {createdName !== null ? (
          <p role="status" data-testid="class-created">{`Class "${createdName}" was created.`}</p>
        ) : null}
      </form>

      <section aria-label="Your classes" data-testid="class-list">
        <h2>Your classes</h2>
        {list.pending ? <PendingIndicator label="Loading classes" /> : null}
        <ErrorBanner error={list.error} onRetry={() => void list.retry()} retryDisabled={list.pending} />
        {page !== null ? (
          <>
            {classes.length === 0 ? (
              <p data-testid="class-list-empty">You have no classes on this page yet.</p>
            ) : (
              <table aria-label="Classes ordered by name">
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
                      <th scope="row">
                        <Link to={`/classes/${item.id}`} state={{ className: item.name }}>
                          {item.name}
                        </Link>
                      </th>
                      <td>{item.description ?? ""}</td>
                      <td>{item.student_count}</td>
                      <td>{item.created_at ? formatLocalDate(item.created_at) : "Not available"}</td>
                      <td>
                        <Link to={`/classes/${item.id}/analytics`} aria-label={`Analytics for ${item.name}`}>
                          Analytics
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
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
      </section>
    </section>
  );
}
