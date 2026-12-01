/**
 * "Not available for your role" screen (Req 3.6). Shown by the Route_Guard in place of a
 * Teacher-only screen when a Student opens it; the requested screen is not rendered.
 */
import { Link } from "react-router-dom";

export interface ForbiddenScreenProps {
  /** Address of the Student home screen. */
  homePath: string;
}

export function ForbiddenScreen({ homePath }: ForbiddenScreenProps) {
  return (
    <section data-testid="forbidden-screen">
      <h1 tabIndex={-1}>Not available for your role</h1>
      <p>This screen is not available for your role.</p>
      <p>
        <Link to={homePath}>Go to your home screen</Link>
      </p>
    </section>
  );
}
