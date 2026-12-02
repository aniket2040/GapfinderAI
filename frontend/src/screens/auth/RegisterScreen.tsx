/**
 * Registration screen (Req 1.1-1.9, 17.11).
 *
 * - Fields: email, masked password, full name and a role choice of `student` and `teacher`,
 *   `student` preselected (Req 1.1).
 * - Validation runs before anything is sent. Each failing field shows its error, all values
 *   are kept, and focus moves to the first failing control in reading order (Req 1.2-1.4, 17.11).
 * - 201: the Session_Manager signs in with the submitted email and password. When that
 *   succeeds the Route_Guard opens the home screen of the role (Req 1.5). When it fails the
 *   session state carries the "account created" message and the email, and this screen opens
 *   the sign-in screen, which shows both (Req 1.8).
 * - 409: "Email already registered" next to the email field, other values kept (Req 1.6).
 * - 422: each message next to its field, the rest listed above the form (Req 1.7).
 * - Other failures: the Error_Presenter message, with a retry control for 503 and network
 *   errors that re-sends the same values (Req 1.9).
 */
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ApiError, type RegisterRequest } from "@gapfinder/api-client";

import { Button } from "../../components/Button";
import { ErrorBanner } from "../../components/ErrorBanner";
import { FieldError, fieldErrorProps } from "../../components/FieldError";
import { PendingIndicator } from "../../components/PendingIndicator";
import { validateEmail } from "../../logic/validators/email";
import { validateFullName } from "../../logic/validators/fullName";
import { validatePassword } from "../../logic/validators/password";
import { useRequest } from "../../requests/useRequest";
import { SIGN_IN_PATH } from "../../routing/paths";
import { useSession } from "../../session/SessionProvider";
import { AuthLayout } from "./AuthLayout";
import { AuthTextField } from "./AuthTextField";

/** Req 1.6. */
export const EMAIL_TAKEN_MESSAGE = "Email already registered";

const REQUEST_KEY = "auth:register";
const KNOWN_FIELDS = ["email", "password", "full_name", "role"];

type Role = "student" | "teacher";
type RegisterOutcome = { kind: "done" } | { kind: "emailTaken" };

interface RegisterErrors {
  email?: string;
  password?: string;
  fullName?: string;
}

export function RegisterScreen() {
  const { registerAndSignIn, manager } = useSession();
  const navigate = useNavigate();
  const baseId = useId();
  const emailId = `${baseId}-email`;
  const passwordId = `${baseId}-password`;
  const fullNameId = `${baseId}-full-name`;
  const roleId = `${baseId}-role`;

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [role, setRole] = useState<Role>("student");
  const [localErrors, setLocalErrors] = useState<RegisterErrors>({});
  const [emailTaken, setEmailTaken] = useState(false);

  const emailRef = useRef<HTMLInputElement>(null);
  const passwordRef = useRef<HTMLInputElement>(null);
  const fullNameRef = useRef<HTMLInputElement>(null);
  const studentRef = useRef<HTMLInputElement>(null);
  const teacherRef = useRef<HTMLInputElement>(null);
  // Values of the last valid submit. The request function reads them, so a retry resends the same values.
  const bodyRef = useRef<RegisterRequest | null>(null);

  const request = useRequest<RegisterOutcome>(
    REQUEST_KEY,
    async () => {
      const body = bodyRef.current;
      if (body === null) throw new Error("No registration request to send.");
      try {
        await registerAndSignIn(body);
        return { kind: "done" };
      } catch (err) {
        if (err instanceof ApiError && err.status === 409) return { kind: "emailTaken" };
        throw err;
      }
    },
    { knownFields: KNOWN_FIELDS },
  );
  const { pending, submitDisabled, retryDisabled, error } = request;

  async function send(action: "run" | "retry"): Promise<void> {
    setEmailTaken(false);
    const outcome = action === "run" ? await request.run() : await request.retry();
    if (outcome === undefined) return;
    if (outcome.kind === "emailTaken") {
      setEmailTaken(true);
      emailRef.current?.focus();
      return;
    }
    // Registered, but the automatic sign-in failed: continue on the sign-in screen (Req 1.8).
    if (manager.getState().status === "signedOut") navigate(SIGN_IN_PATH, { replace: true });
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (pending || submitDisabled) return;

    const errors: RegisterErrors = {};
    const emailCheck = validateEmail(email);
    if (!emailCheck.ok) errors.email = emailCheck.message;
    const passwordCheck = validatePassword(password);
    if (!passwordCheck.ok) errors.password = passwordCheck.message;
    const nameCheck = validateFullName(fullName);
    if (!nameCheck.ok) errors.fullName = nameCheck.message;
    setLocalErrors(errors);

    // Focus the first failing control in reading order (Req 17.11).
    if (errors.email !== undefined) return void emailRef.current?.focus();
    if (errors.password !== undefined) return void passwordRef.current?.focus();
    if (errors.fullName !== undefined) return void fullNameRef.current?.focus();

    bodyRef.current = { email, password, full_name: fullName, role };
    void send("run");
  }

  // 422 from the server: focus the first control with a message (Req 17.11).
  useEffect(() => {
    if (error?.kind !== "field") return;
    const messages = error.fieldErrors;
    if (messages.email !== undefined) emailRef.current?.focus();
    else if (messages.password !== undefined) passwordRef.current?.focus();
    else if (messages.full_name !== undefined) fullNameRef.current?.focus();
    else if (messages.role !== undefined) (role === "teacher" ? teacherRef : studentRef).current?.focus();
    // Only a new error moves focus, not a change of the role afterwards.
  }, [error]);

  const server = error?.kind === "field" ? error.fieldErrors : {};
  const emailError = localErrors.email ?? (emailTaken ? EMAIL_TAKEN_MESSAGE : server.email);
  const passwordError = localErrors.password ?? server.password;
  const fullNameError = localErrors.fullName ?? server.full_name;
  const roleError = server.role;

  return (
    <AuthLayout
      headingId={`${baseId}-heading`}
      title="Create an account"
      description="Start with your email, a password and your name."
      testId="register-screen"
      switchPrompt={
        <>
          {"Already have an account? "}
          <Link to={SIGN_IN_PATH}>Sign in</Link>
        </>
      }
    >
      <ErrorBanner error={error} onRetry={() => void send("retry")} retryDisabled={retryDisabled} />

      <form
        onSubmit={handleSubmit}
        noValidate
        aria-label="Create an account"
        data-testid="register-form"
        className="auth-form"
      >
        <AuthTextField
          ref={emailRef}
          id={emailId}
          label="Email"
          type="text"
          inputMode="email"
          autoComplete="email"
          value={email}
          onValueChange={setEmail}
          error={emailError}
        />
        <AuthTextField
          ref={passwordRef}
          id={passwordId}
          label="Password"
          type="password"
          autoComplete="new-password"
          value={password}
          onValueChange={setPassword}
          error={passwordError}
        />
        <AuthTextField
          ref={fullNameRef}
          id={fullNameId}
          label="Full name"
          type="text"
          autoComplete="name"
          value={fullName}
          onValueChange={setFullName}
          error={fullNameError}
        />

        <fieldset id={roleId} className="fieldset" {...fieldErrorProps(roleId, roleError)}>
          <legend className="fieldset__legend">Role</legend>
          <div className="auth-form__roles">
            <label className="choice" htmlFor={`${roleId}-student`}>
              <input
                ref={studentRef}
                id={`${roleId}-student`}
                type="radio"
                name={roleId}
                value="student"
                checked={role === "student"}
                onChange={() => setRole("student")}
              />
              <span className="choice__text">Student</span>
            </label>
            <label className="choice" htmlFor={`${roleId}-teacher`}>
              <input
                ref={teacherRef}
                id={`${roleId}-teacher`}
                type="radio"
                name={roleId}
                value="teacher"
                checked={role === "teacher"}
                onChange={() => setRole("teacher")}
              />
              <span className="choice__text">Teacher</span>
            </label>
          </div>
          <FieldError controlId={roleId} message={roleError} />
        </fieldset>

        <Button type="submit" block disabled={submitDisabled}>
          Create account
        </Button>
      </form>

      {pending ? <PendingIndicator label="Creating your account" /> : null}
    </AuthLayout>
  );
}
