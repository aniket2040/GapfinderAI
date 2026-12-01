/**
 * Screen address table of the Web_App: one entry per screen, with its address pattern,
 * the title used for the document title, and who may open it.
 *
 * Pure data and helpers, no React. `routes.tsx` builds the route table from it and
 * `returnAddress.ts` uses it to decide whether an address is a Web_App screen (Req 3.3).
 *
 * Requirements: 3.3, 3.4, 3.5, 3.6, 17.10
 */
import type { UserRole } from "../logic/jwt/decodeTokenPayload";

export type ScreenKey =
  | "signIn"
  | "register"
  | "dashboard"
  | "materials"
  | "quizBuilder"
  | "quizPlayer"
  | "attemptPlayer"
  | "gapReport"
  | "planList"
  | "planForm"
  | "planDetail"
  | "assistantList"
  | "assistantChat"
  | "classList"
  | "classDetail"
  | "classAnalytics";

/**
 * Who may open a screen:
 * - `guest`: sign-in and registration. A signed-in user is sent to the home screen (Req 3.9).
 * - `signedIn`: any signed-in role.
 * - `teacher`: roles `teacher` and `admin` only (Req 3.6).
 */
export type ScreenAccess = "guest" | "signedIn" | "teacher";

export interface ScreenDefinition {
  key: ScreenKey;
  /** Address pattern. A `:name` segment matches one non-empty segment. */
  path: string;
  /** Name of the screen, used in the document title (Req 17.10). */
  title: string;
  access: ScreenAccess;
}

export const SIGN_IN_PATH = "/signin";
export const REGISTER_PATH = "/register";
/** Home screen of a Student (Req 2.2). */
export const STUDENT_HOME_PATH = "/dashboard";
/** Home screen of a Teacher: the Class_Manager class list (Req 2.2). */
export const TEACHER_HOME_PATH = "/classes";

export const SCREENS: readonly ScreenDefinition[] = [
  { key: "signIn", path: SIGN_IN_PATH, title: "Sign in", access: "guest" },
  { key: "register", path: REGISTER_PATH, title: "Register", access: "guest" },
  { key: "dashboard", path: STUDENT_HOME_PATH, title: "Dashboard", access: "signedIn" },
  { key: "materials", path: "/materials", title: "Materials", access: "signedIn" },
  { key: "quizBuilder", path: "/quizzes", title: "Quizzes", access: "signedIn" },
  { key: "quizPlayer", path: "/quizzes/:quizId", title: "Quiz", access: "signedIn" },
  { key: "attemptPlayer", path: "/attempts/:attemptId", title: "Quiz attempt", access: "signedIn" },
  { key: "gapReport", path: "/gaps", title: "Gap Report", access: "signedIn" },
  { key: "planList", path: "/plans", title: "Revision Plans", access: "signedIn" },
  { key: "planForm", path: "/plans/new", title: "New revision plan", access: "signedIn" },
  { key: "planDetail", path: "/plans/:planId", title: "Revision plan", access: "signedIn" },
  { key: "assistantList", path: "/assistant", title: "Assistant", access: "signedIn" },
  { key: "assistantChat", path: "/assistant/:sessionId", title: "Assistant chat", access: "signedIn" },
  { key: "classList", path: TEACHER_HOME_PATH, title: "Classes", access: "teacher" },
  { key: "classDetail", path: "/classes/:classId", title: "Class", access: "teacher" },
  { key: "classAnalytics", path: "/classes/:classId/analytics", title: "Class analytics", access: "teacher" },
];

/** True for the roles that count as Teacher: `teacher` and `admin` (glossary). */
export function isTeacherRole(role: UserRole): boolean {
  return role === "teacher" || role === "admin";
}

/** Home screen address for a role (Req 2.2, 3.3, 3.9). */
export function homePathFor(role: UserRole): string {
  return isTeacherRole(role) ? TEACHER_HOME_PATH : STUDENT_HOME_PATH;
}

export interface NavigationEntry {
  label: string;
  path: string;
}

const STUDENT_NAVIGATION: readonly NavigationEntry[] = [
  { label: "Dashboard", path: STUDENT_HOME_PATH },
  { label: "Materials", path: "/materials" },
  { label: "Quizzes", path: "/quizzes" },
  { label: "Gap Report", path: "/gaps" },
  { label: "Revision Plans", path: "/plans" },
  { label: "Assistant", path: "/assistant" },
];

const CLASSES_ENTRY: NavigationEntry = { label: "Classes", path: TEACHER_HOME_PATH };

/**
 * Navigation entries in display order. A Student sees the six entries and no Classes
 * entry (Req 3.4). A Teacher sees the same six entries followed by Classes (Req 3.5).
 */
export function navigationFor(role: UserRole): NavigationEntry[] {
  return isTeacherRole(role) ? [...STUDENT_NAVIGATION, CLASSES_ENTRY] : [...STUDENT_NAVIGATION];
}

/** Display label of a role for the application header (Req 3.8). */
export function roleLabel(role: UserRole): string {
  switch (role) {
    case "student":
      return "Student";
    case "teacher":
      return "Teacher";
    case "admin":
      return "Admin";
  }
}
