/**
 * Full first-use journey through the real app router.
 *
 * The tests deliberately exercise the presentation-only first-use redesign through
 * the actual SDK client and screen routes. They assert that the redesign leaves
 * validation and API payloads unchanged.
 *
 * Validates: Requirements 6.2, 6.4, 7.1, 8.1, 8.5, 8.9, 8.10, 9.4, 9.6,
 * 17.1-17.11, 19.14, 20.1-20.12
 */
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { describe, expect, it } from "vitest";

import {
  ATTEMPT_ID,
  FakeApi,
  QUIZ_ID,
  T_ALGEBRA,
  T_BIOLOGY,
  currentAddress,
  installE2eSetup,
  jsonResponse,
  renderApp,
  type RecordedCall,
} from "./harness";

installE2eSetup();

const Q1 = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa1";
const Q2 = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaa2";
const UPLOAD_PATH = "/api/materials/upload";
const GENERATE_PATH = "/api/quizzes/generate";
const ANSWERS_PATH = `/api/attempts/${ATTEMPT_ID}/answers`;

function noDataDashboard(api: FakeApi): void {
  for (const path of [
    "/api/dashboard/overview",
    "/api/dashboard/topics",
    "/api/dashboard/trends",
    "/api/dashboard/insights",
  ]) {
    api.on("GET", path, { has_data: false });
  }
}

function completedDocument(status: "processing" | "completed") {
  return {
    documents: [
      {
        document_id: "doc-1",
        file_name: "algebra.pdf",
        document_type: "notes",
        file_size: 4,
        mime_type: "application/pdf",
        uploaded_at: "2025-01-01T10:00:00Z",
        status,
        processing_error: null,
      },
    ],
  };
}

function generatedQuiz() {
  return {
    quiz_id: QUIZ_ID,
    title: "Algebra diagnostic",
    requested_question_count: 10,
    generated_question_count: 10,
    is_partial: false,
  };
}

function answerResponse(call: RecordedCall) {
  const body = call.body as { question_id: string; answer: string };
  const answered = body.question_id === Q1 ? 1 : 2;
  return jsonResponse(
    {
      answer_id: `answer-${body.question_id}`,
      attempt_id: ATTEMPT_ID,
      question_id: body.question_id,
      answer: body.answer,
      submitted_at: "2025-01-01T10:02:00Z",
      evaluation_status: "evaluated",
      progress: { answered, total: 2 },
      updated: false,
    },
    201,
  );
}

describe("first-use journey", () => {
  it("takes a new student from an empty dashboard through upload, topic discovery, generation, and quiz completion", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    let uploaded = false;
    let processingComplete = false;
    // Assigned inside the generate responder; the assertion keeps TypeScript from narrowing it to `null`.
    let resolveGeneration = null as ((response: Response) => void) | null;

    noDataDashboard(api);
    api.on("GET", "/api/materials", () =>
      jsonResponse(uploaded ? completedDocument(processingComplete ? "completed" : "processing") : { documents: [] }),
    );
    api.on("POST", UPLOAD_PATH, () => {
      uploaded = true;
      return jsonResponse(
        {
          document_id: "doc-1",
          file_name: "algebra.pdf",
          document_type: "notes",
          file_size: 4,
          mime_type: "application/pdf",
          uploaded_at: "2025-01-01T10:00:00Z",
          status: "processing",
        },
        202,
      );
    });
    api.on("GET", "/api/topics", {
      topics: [{ topic_id: T_ALGEBRA, topic_name: "Algebra" }],
    });
    api.on("POST", GENERATE_PATH, () =>
      new Promise<Response>((resolve) => {
        resolveGeneration = resolve;
      }),
    );
    api.on("POST", ANSWERS_PATH, answerResponse);

    const { container, router } = await renderApp(api, "/dashboard", { signedInAs: "student" });

    const gettingStarted = await screen.findByTestId("dashboard-getting-started");
    expect(within(gettingStarted).getByRole("link", { name: "Upload material" })).toHaveClass("btn--primary");
    expect(await axe(container)).toHaveNoViolations();

    await user.click(within(gettingStarted).getByRole("link", { name: "Upload material" }));
    await waitFor(() => expect(currentAddress(router)).toBe("/materials"));

    // Invalid files never leave the browser, preserving the original upload validation branch.
    await user.upload(screen.getByLabelText("File"), new File(["x"], "notes.exe", { type: "application/octet-stream" }));
    await user.selectOptions(screen.getByLabelText("Document type"), "notes");
    await user.click(screen.getByRole("button", { name: "Upload" }));
    expect(await screen.findByText("Supported formats: PDF, TXT, DOCX")).toBeInTheDocument();
    expect(api.callsTo("POST", UPLOAD_PATH)).toHaveLength(0);

    await user.upload(screen.getByLabelText("File"), new File(["2+2"], "algebra.pdf", { type: "application/pdf" }));
    await user.click(screen.getByRole("button", { name: "Upload" }));
    await screen.findByTestId("upload-success");

    const upload = api.callsTo("POST", UPLOAD_PATH)[0];
    expect(upload?.formData?.get("document_type")).toBe("notes");
    expect((upload?.formData?.get("file") as File | null)?.name).toBe("algebra.pdf");
    expect(await screen.findByText("Processing", { selector: ".badge" })).toBeInTheDocument();

    // The status remains visible while processing, then the completed row exposes the next action.
    processingComplete = true;
    await user.click(screen.getByRole("link", { name: "Dashboard" }));
    await waitFor(() => expect(currentAddress(router)).toBe("/dashboard"));
    await user.click(screen.getByRole("link", { name: "Materials" }));
    await waitFor(() => expect(currentAddress(router)).toBe("/materials"));
    const buildQuiz = await screen.findByRole("link", { name: "Build a quiz" });
    expect(buildQuiz).toHaveClass("btn--primary");

    await user.click(buildQuiz);
    await waitFor(() => expect(currentAddress(router)).toBe("/quizzes"));
    const algebra = await screen.findByRole("checkbox", { name: "Algebra" });
    expect(algebra).toBeChecked();
    expect(screen.queryByRole("button", { name: "Select all" })).not.toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();

    await user.click(screen.getByRole("button", { name: "Generate quiz" }));
    expect(screen.getByRole("button", { name: "Generating quiz…" })).toBeDisabled();
    expect(screen.getByTestId("pending-indicator")).toHaveTextContent(/can take up to a minute/i);
    await waitFor(() => expect(resolveGeneration).not.toBeNull());

    expect(api.callsTo("POST", GENERATE_PATH)[0]?.body).toEqual({
      topic_ids: [T_ALGEBRA],
      question_count: 10,
      difficulty_distribution: { easy: 0, medium: 1, hard: 0 },
      question_type_distribution: { multiple_choice: 0.6, short_answer: 0.3, true_false: 0.1 },
      proportional_coverage: true,
      exclude_seen_questions: true,
    });

    resolveGeneration?.(jsonResponse(generatedQuiz(), 201));
    const result = await screen.findByTestId("quiz-result");
    await user.click(within(result).getByRole("link", { name: "Start quiz" }));
    await waitFor(() => expect(currentAddress(router)).toBe(`/quizzes/${QUIZ_ID}`));

    await user.click(await screen.findByRole("button", { name: "Start quiz" }));
    await screen.findByTestId("quiz-player");
    await user.click(screen.getByLabelText("B. 4"));
    await user.click(screen.getByRole("button", { name: "Submit answer" }));
    await screen.findByText("Define a variable.");
    await user.type(screen.getByLabelText("Your answer"), "A named value that can change.");
    await user.click(screen.getByRole("button", { name: "Submit answer" }));

    const completion = await screen.findByTestId("quiz-summary");
    expect(within(completion).getByRole("link", { name: "Review gaps" })).toHaveAttribute("href", "/gaps");
    expect(within(completion).getByRole("link", { name: "Return to dashboard" })).toHaveAttribute("href", "/dashboard");
    expect(api.callsTo("POST", ANSWERS_PATH).map((call) => call.body)).toEqual([
      { question_id: Q1, answer: "B" },
      { question_id: Q2, answer: "A named value that can change." },
    ]);
    expect(await axe(container)).toHaveNoViolations();

    await user.click(within(completion).getByRole("link", { name: "Review gaps" }));
    await waitFor(() => expect(currentAddress(router)).toBe("/gaps"));
    await screen.findByTestId("gap-report-screen");
    expect(api.unhandled).toEqual([]);
  });

  it("keeps an empty selection invalid and sends every selected topic when Select all is available", async () => {
    const api = new FakeApi();
    const user = userEvent.setup();
    api.on("GET", "/api/topics", {
      topics: [
        { topic_id: T_BIOLOGY, topic_name: "Biology" },
        { topic_id: T_ALGEBRA, topic_name: "Algebra" },
      ],
    });
    api.on("POST", GENERATE_PATH, jsonResponse(generatedQuiz(), 201));

    const { container } = await renderApp(api, "/quizzes", { signedInAs: "student" });
    const selectAll = await screen.findByRole("button", { name: "Select all" });
    expect(screen.getByRole("checkbox", { name: "Algebra" })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Biology" })).not.toBeChecked();

    await user.click(screen.getByRole("button", { name: "Generate quiz" }));
    expect(await screen.findByText(/select between 1 and 50 topics/i)).toBeInTheDocument();
    expect(api.callsTo("POST", GENERATE_PATH)).toHaveLength(0);

    await user.click(selectAll);
    expect(screen.getByRole("checkbox", { name: "Algebra" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Biology" })).toBeChecked();
    await user.click(screen.getByRole("button", { name: "Generate quiz" }));
    await screen.findByTestId("quiz-result");

    expect(api.callsTo("POST", GENERATE_PATH)[0]?.body).toEqual({
      topic_ids: [T_ALGEBRA, T_BIOLOGY],
      question_count: 10,
      difficulty_distribution: { easy: 0, medium: 1, hard: 0 },
      question_type_distribution: { multiple_choice: 0.6, short_answer: 0.3, true_false: 0.1 },
      proportional_coverage: true,
      exclude_seen_questions: true,
    });
    expect(await axe(container)).toHaveNoViolations();
    expect(api.unhandled).toEqual([]);
  });
});
