import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  ATTEMPT_HISTORY_CAP,
  add as addAttemptEntry,
  type StartedAttemptEntry,
} from "../../src/stores/attemptHistory";
import {
  UPLOAD_HISTORY_CAP,
  add as addUploadEntry,
  type UploadEntry,
} from "../../src/stores/uploadHistory";

// Feature: gapfinder-frontend, Property 9: Bounded history reducers keep a capped, newest-first, size-respecting list
// **Validates: Requirements 6.9, 9.15**

const NUM_RUNS = 200;

const documentType = fc.constantFrom("syllabus", "notes", "past_paper" as const);

/** Upload entries whose `fileName` is unique per position, so identity can be checked. */
const uploadEntries = fc
  .array(
    fc.record({
      documentType,
      fileSizeBytes: fc.integer({ min: 1, max: 10_000_000 }),
    }),
    { minLength: 0, maxLength: UPLOAD_HISTORY_CAP * 2 + 20 },
  )
  .map((items): UploadEntry[] =>
    items.map((item, i) => ({
      fileName: `file-${i}.pdf`,
      documentType: item.documentType as UploadEntry["documentType"],
      fileSizeBytes: item.fileSizeBytes,
      uploadedAt: new Date(Date.UTC(2024, 0, 1) + i * 1000).toISOString(),
      status: "processing" as const,
    })),
  );

const attemptEntries = fc
  .array(fc.string({ maxLength: 20 }), { minLength: 0, maxLength: ATTEMPT_HISTORY_CAP * 2 + 20 })
  .map((titles): StartedAttemptEntry[] =>
    titles.map((title, i) => ({
      attemptId: `attempt-${i}`,
      quizId: `quiz-${i % 7}`,
      quizTitle: title,
      startedAt: new Date(Date.UTC(2024, 0, 1) + i * 1000).toISOString(),
    })),
  );

/** The oracle: the most recent `cap` added entries, newest first. */
const expectedAfter = <T>(added: readonly T[], cap: number): T[] => [...added].reverse().slice(0, cap);

describe("Property 9: bounded history reducers keep a capped, newest-first, size-respecting list", () => {
  it("Upload_History add: never exceeds the cap, newest first, holds the most recent entries", () => {
    fc.assert(
      fc.property(uploadEntries, (entries) => {
        let list: readonly UploadEntry[] = [];
        entries.forEach((entry, i) => {
          const before = list;
          const beforeCopy = [...before];
          list = addUploadEntry(list, entry);

          expect(list.length).toBeLessThanOrEqual(UPLOAD_HISTORY_CAP);
          expect(list.length).toBe(Math.min(i + 1, UPLOAD_HISTORY_CAP));
          expect(list[0]).toBe(entry);
          // input list is not mutated
          expect([...before]).toEqual(beforeCopy);
        });
        expect(list).toEqual(expectedAfter(entries, UPLOAD_HISTORY_CAP));
        // newest first by uploadedAt
        for (let i = 1; i < list.length; i++) {
          expect(list[i - 1].uploadedAt > list[i].uploadedAt).toBe(true);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("Upload_History add: adding to an already-capped list drops the oldest entry", () => {
    fc.assert(
      fc.property(uploadEntries, (entries) => {
        // Seed with an already-full (capped, newest first) list, then add one more entry.
        if (entries.length === 0) return;
        const seed = expectedAfter(entries.slice(0, -1), UPLOAD_HISTORY_CAP);
        const last = entries[entries.length - 1];
        const next = addUploadEntry(seed, last);
        expect(next).toEqual(expectedAfter(entries, UPLOAD_HISTORY_CAP));
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("Started-attempts add: never exceeds the cap, newest first, holds the most recent entries", () => {
    fc.assert(
      fc.property(attemptEntries, (entries) => {
        let list: readonly StartedAttemptEntry[] = [];
        entries.forEach((entry, i) => {
          const before = list;
          const beforeCopy = [...before];
          list = addAttemptEntry(list, entry);

          expect(list.length).toBeLessThanOrEqual(ATTEMPT_HISTORY_CAP);
          expect(list.length).toBe(Math.min(i + 1, ATTEMPT_HISTORY_CAP));
          expect(list[0]).toBe(entry);
          expect([...before]).toEqual(beforeCopy);
        });
        expect(list).toEqual(expectedAfter(entries, ATTEMPT_HISTORY_CAP));
        for (let i = 1; i < list.length; i++) {
          expect(list[i - 1].startedAt > list[i].startedAt).toBe(true);
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("uses the stated caps (100 uploads, 50 started attempts)", () => {
    expect(UPLOAD_HISTORY_CAP).toBe(100);
    expect(ATTEMPT_HISTORY_CAP).toBe(50);
  });
});
