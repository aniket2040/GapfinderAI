/**
 * "Not available for your role" screen (Req 3.6). Shown by the Route_Guard in place of a
 * Teacher-only screen when a Student opens it; the requested screen is not rendered.
 */
import { RouteState } from "./RouteState";

export interface ForbiddenScreenProps {
  /** Address of the Student home screen. */
  homePath: string;
}

export function ForbiddenScreen({ homePath }: ForbiddenScreenProps) {
  return (
    <RouteState
      title="Not available for your role"
      action={{ to: homePath, label: "Go to your home screen" }}
      data-testid="forbidden-screen"
    >
      This screen is not available for your role.
    </RouteState>
  );
}
