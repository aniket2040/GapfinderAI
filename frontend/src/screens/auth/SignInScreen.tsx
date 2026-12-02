/**
 * Sign-in screen (Req 2.1, 2.3, 2.8, 2.9, 2.6, 2.11, 1.8, 17.11).
 *
 * - Validation: an invalid email and an empty password each show a field error, nothing is
 *   sent, and focus moves to the first failing field in reading order (Req 2.9, 17.11).
 * - 401: "Incorrect email or password", the password is cleared, the email is kept (Req 2.3).
 * - 503: "Authentication service temporarily unavailable" with a retry control that re-sends
 *   the same call with the same values (Req 2.8). The same message and a retry control show
 *   when the load-time restore failed with a stored refresh token (`canRetryRestore`).
 * - Messages from the Session_Manager (session expired, account created, sign-in could not
 *   be completed) come from the signed-out session state, and the email is prefilled after a
 *   registration whose automatic sign-in failed (Req 1.8, 2.6, 2.11).
 * - After a successful sign-in the Route_Guard opens the return address or the role home.
 */
import { useEffect, useId, useMemo, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { ApiError } from "@gapfinder/api-client";

import { Button } from "../../components/Button";
import { ErrorBanner } from "../../components/ErrorBanner";
import { Notice } from "../../components/Notice";
import { PendingIndicator } from "../../components/PendingIndicator";
import { type PresentedError } from "../../errors/presentError";
import { validateEmail } from "../../logic/validators/email";
import { useRequest } from "../../requests/useRequest";
import { REGISTER_PATH } from "../../routing/paths";
import { ACCOUNT_CREATED_MESSAGE, AUTH_UNAVAILABLE_MESSAGE } from "../../session/SessionManager";
import { useSession } from "../../session/SessionProvider";
import { AuthLayout } from "./AuthLayout";
import { AuthTextField } from "./AuthTextField";

/** Req 2.3. */
export const INCORRECT_CREDENTIALS_MESSAGE = "Incorrect email or password";
/** Req 2.9. */
export const PASSWORD_REQUIRED_MESSAGE = "A password is required";

const REQUEST_KEY = "auth:sign-in";
const KNOWN_FIELDS = ["email", "password"];

type SignInOutcome = { kind: "done" } | { kind: "badCredentials" };

interface SignInErrors {
  email?: string;
  password?: string;
}

export function SignInScreen() {
  const { state, login, restore } = useSession();
  const baseId = useId();
  const emailId = `${baseId}-email`;
  const passwordId = `${baseId}-password`;

  const signedOutState = state.status === "signedOut" ? state : null;
  const [email, setEmail] = useState(() => signedOutState?.prefillEmail ?? "");
  const [password, setPassword] = useState("");
  const [localErrors, setLocalErrors] = useState<SignInErrors>({});
  const [badCredentials, setBadCredentials] = useState(false);
  // The signed-out state whose message was already answered by a submit; a newer state shows again.
  const [dismissedState, setDismissedState] = useState<unknown>(null);

  const emailRef = useRef<HTMLInputElement>(null);
  const passwordRef = useRef<HTMLInputElement>(null);
  // Values of the last submit. The request function reads them, so a retry resends the same values.
  const credentialsRef = useRef<{ email: string; password: string } | null>(null);

  const request = useRequest<SignInOutcome>(
    REQUEST_KEY,
    async () => {
      const credentials = credentialsRef.current;
      if (credentials === null) throw new Error("No sign-in request to send.");
      try {
        await login(credentials.email, credentials.password);
        return { kind: "done" };
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) return { kind: "badCredentials" };
        throw err;
      }
    },
    { knownFields: KNOWN_FIELDS },
  );
  const { pending, submitDisabled, retryDisabled } = request;

  // 503 from sign-in shows the authentication message (Req 2.8).
  const requestError = request.error;
  const error = useMemo(() => withAuthUnavailableMessage(requestError), [requestError]);

  async function send(action: "run" | "retry"): Promise<void> {
    setBadCredentials(false);
    const outcome = action === "run" ? await request.run() : await request.retry();
    if (outcome?.kind === "badCredentials") {
      setBadCredentials(true);
      setPassword("");
      passwordRef.current?.focus();
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    if (pending || submitDisabled) return;

    const errors: SignInErrors = {};
    const emailCheck = validateEmail(email);
    if (!emailCheck.ok) errors.email = emailCheck.message;
    if (password === "") errors.password = PASSWORD_REQUIRED_MESSAGE;
    setLocalErrors(errors);
    if (errors.email !== undefined) {
      emailRef.current?.focus();
      return;
    }
    if (errors.password !== undefined) {
      passwordRef.current?.focus();
      return;
    }

    setDismissedState(state);
    credentialsRef.current = { email, password };
    void send("run");
  }

  // 422 from the server: focus the first control with a message (Req 17.11).
  useEffect(() => {
    if (requestError?.kind !== "field") return;
    if (requestError.fieldErrors.email !== undefined) emailRef.current?.focus();
    else if (requestError.fieldErrors.password !== undefined) passwordRef.current?.focus();
  }, [requestError]);

  const server = requestError?.kind === "field" ? requestError.fieldErrors : {};
  const emailError = localErrors.email ?? server.email;
  const passwordError = localErrors.password ?? server.password;

  const sessionMessage = signedOutState !== null && signedOutState !== dismissedState ? signedOutState.message : undefined;
  const canRetryRestore = sessionMessage !== undefined && signedOutState?.canRetryRestore === true;

  const accountCreated = sessionMessage === ACCOUNT_CREATED_MESSAGE;

  return (
    <AuthLayout
      headingId={`${baseId}-heading`}
      title="Sign in"
      description="Welcome back. Sign in to continue studying."
      testId="sign-in-screen"
      switchPrompt={
        <>
          {"No account yet? "}
          <Link to={REGISTER_PATH}>Create an account</Link>
        </>
      }
    >
      {sessionMessage !== undefined ? (
        <Notice
          variant={accountCreated ? "success" : "warning"}
          role={accountCreated ? "status" : "alert"}
          data-testid="sign-in-session-message"
          action={
            canRetryRestore ? (
              <Button variant="secondary" onClick={() => void restore()}>
                Retry
              </Button>
            ) : undefined
          }
        >
          <p>{sessionMessage}</p>
        </Notice>
      ) : null}

      {badCredentials ? (
        <Notice variant="error" role="alert" data-testid="sign-in-bad-credentials">
          <p>{INCORRECT_CREDENTIALS_MESSAGE}</p>
        </Notice>
      ) : null}

      <ErrorBanner error={error} onRetry={() => void send("retry")} retryDisabled={retryDisabled} />

      <form onSubmit={handleSubmit} noValidate aria-label="Sign in" data-testid="sign-in-form" className="auth-form">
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
          autoComplete="current-password"
          value={password}
          onValueChange={setPassword}
          error={passwordError}
        />
        <Button type="submit" block disabled={submitDisabled}>
          Sign in
        </Button>
      </form>

      {pending ? <PendingIndicator label="Signing in" /> : null}
    </AuthLayout>
  );
}

/** Replaces the generic 503 text with the authentication-service text (Req 2.8). */
function withAuthUnavailableMessage(error: PresentedError | null): PresentedError | null {
  if (error === null || error.kind !== "serviceUnavailable") return error;
  return { ...error, message: AUTH_UNAVAILABLE_MESSAGE };
}
