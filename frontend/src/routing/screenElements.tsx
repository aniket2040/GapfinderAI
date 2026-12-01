/**
 * The real screens of the Web_App, keyed by `ScreenKey`, for `createAppRouter` in `main.tsx`.
 *
 * Screens that are addressed by a resource id (quiz, attempt, plan, assistant session, class)
 * are wrapped in `ResourceIdGate`. An id in the address that cannot be a backend id (not a
 * UUID) opens the "not found" screen with a link to the list screen and sends no request,
 * the same screen a 404 from the backend opens (Req 4.7). Ids of the right shape that the
 * backend does not know are handled by the screens through the 404 response.
 *
 * Access rules (guest, signed in, teacher) are applied by `routes.tsx`, not here.
 *
 * Requirements: 3.4, 3.5, 3.6, 4.7, 8.5, 8.7, 9.13, 10.9, 14.11
 */
import type { ReactElement } from "react";
import { useParams } from "react-router-dom";

import { isUuidShape } from "../logic/validators/topicId";
import { ChatScreen } from "../screens/assistant/ChatScreen";
import { SessionListScreen } from "../screens/assistant/SessionListScreen";
import { RegisterScreen } from "../screens/auth/RegisterScreen";
import { SignInScreen } from "../screens/auth/SignInScreen";
import { DashboardScreen } from "../screens/dashboard/DashboardScreen";
import { GapReportScreen } from "../screens/gaps/GapReportScreen";
import { MaterialUploaderScreen } from "../screens/materials/MaterialUploaderScreen";
import { PlanDetailScreen } from "../screens/plans/PlanDetailScreen";
import { PlanFormScreen } from "../screens/plans/PlanFormScreen";
import { PlanListScreen } from "../screens/plans/PlanListScreen";
import { QuizBuilderScreen } from "../screens/quizzes/QuizBuilderScreen";
import { QuizPlayerScreen } from "../screens/quizzes/QuizPlayerScreen";
import { NotFoundScreen, type NotFoundResourceType } from "../screens/shared/NotFoundScreen";
import { ClassAnalyticsScreen } from "../screens/teacher/ClassAnalyticsScreen";
import { ClassDetailScreen } from "../screens/teacher/ClassDetailScreen";
import { ClassListScreen } from "../screens/teacher/ClassListScreen";
import type { ScreenElements } from "./routes";
import { ScreenTitle } from "./screenContext";

export const NOT_FOUND_SCREEN_TITLE = "Not found";

interface ResourceIdGateProps {
  /** Name of the address segment that holds the id, for example `quizId`. */
  param: string;
  resourceType: NotFoundResourceType;
  children: ReactElement;
}

/** Renders the screen when the id in the address has the shape of a backend id, else "not found". */
export function ResourceIdGate({ param, resourceType, children }: ResourceIdGateProps) {
  const params = useParams();
  const id = params[param];
  if (id === undefined || !isUuidShape(id)) {
    return (
      <>
        <ScreenTitle title={NOT_FOUND_SCREEN_TITLE} />
        <NotFoundScreen resourceType={resourceType} />
      </>
    );
  }
  return children;
}

/** Every screen of `SCREENS`, ready to pass to `createAppRouter`. */
export function createScreenElements(): ScreenElements {
  return {
    signIn: <SignInScreen />,
    register: <RegisterScreen />,
    dashboard: <DashboardScreen />,
    materials: <MaterialUploaderScreen />,
    quizBuilder: <QuizBuilderScreen />,
    quizPlayer: (
      <ResourceIdGate param="quizId" resourceType="quiz">
        <QuizPlayerScreen />
      </ResourceIdGate>
    ),
    attemptPlayer: (
      <ResourceIdGate param="attemptId" resourceType="attempt">
        <QuizPlayerScreen />
      </ResourceIdGate>
    ),
    gapReport: <GapReportScreen />,
    planList: <PlanListScreen />,
    planForm: <PlanFormScreen />,
    planDetail: (
      <ResourceIdGate param="planId" resourceType="plan">
        <PlanDetailScreen />
      </ResourceIdGate>
    ),
    assistantList: <SessionListScreen />,
    assistantChat: (
      <ResourceIdGate param="sessionId" resourceType="assistantSession">
        <ChatScreen />
      </ResourceIdGate>
    ),
    classList: <ClassListScreen />,
    classDetail: (
      <ResourceIdGate param="classId" resourceType="class">
        <ClassDetailScreen />
      </ResourceIdGate>
    ),
    classAnalytics: (
      <ResourceIdGate param="classId" resourceType="class">
        <ClassAnalyticsScreen />
      </ResourceIdGate>
    ),
  };
}
