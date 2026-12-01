import fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  ALLOWED_UPLOAD_EXTENSIONS,
  MAX_UPLOAD_BYTES,
  validateFile,
} from "../../src/logic/validators/fileUpload";

// Feature: gapfinder-frontend, Property 8: File validator matches the stated extension, size and emptiness rules
// **Validates: Requirements 6.2, 6.3, 6.11**

const NUM_RUNS = 200;

/** Randomly flips the case of each character of the given string. */
const withRandomCase = (text: string) =>
  fc
    .array(fc.boolean(), { minLength: text.length, maxLength: text.length })
    .map((flags) =>
      text
        .split("")
        .map((ch, i) => (flags[i] ? ch.toUpperCase() : ch.toLowerCase()))
        .join(""),
    );

const allowedExtension = fc
  .constantFrom(...ALLOWED_UPLOAD_EXTENSIONS)
  .chain((ext) => withRandomCase(ext));

/** File names that always end in an allowed extension (any case). */
const validName = fc.tuple(fc.string({ maxLength: 40 }), allowedExtension).map(([base, ext]) => base + ext);

/** File names that are arbitrary, so they usually (but not always) have a bad extension. */
const arbitraryName = fc.oneof(
  fc.string({ maxLength: 40 }),
  fc.fullUnicodeString({ maxLength: 40 }),
  validName,
  // near-miss extensions
  fc
    .tuple(
      fc.string({ maxLength: 20 }),
      fc.constantFrom(".pdf ", ".pdf.exe", "pdf", ".doc", ".docx.zip", ".tx", ".txtx", ".PDFF", ""),
    )
    .map(([base, ext]) => base + ext),
);

/** Sizes biased toward the 0 and 50 MB boundaries. */
const arbitrarySize = fc.oneof(
  fc.integer({ min: -1000, max: 1000 }),
  fc.integer({ min: 0, max: MAX_UPLOAD_BYTES * 2 }),
  fc.constantFrom(-1, 0, 1, MAX_UPLOAD_BYTES - 1, MAX_UPLOAD_BYTES, MAX_UPLOAD_BYTES + 1),
  fc.integer({ min: MAX_UPLOAD_BYTES - 5, max: MAX_UPLOAD_BYTES + 5 }),
);

const hasAllowedExtension = (name: string) =>
  [".pdf", ".txt", ".docx"].some((ext) => name.toLowerCase().endsWith(ext));

describe("Property 8: File validator matches the stated extension, size and emptiness rules", () => {
  it("accepts iff the extension is .pdf/.txt/.docx (case-insensitive), size > 0 and size <= 52,428,800", () => {
    fc.assert(
      fc.property(arbitraryName, arbitrarySize, (name, size) => {
        const expectedOk = hasAllowedExtension(name) && size > 0 && size <= 52_428_800;
        expect(validateFile(name, size).ok).toBe(expectedOk);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("reports the specific failing rule when rejecting", () => {
    fc.assert(
      fc.property(arbitraryName, arbitrarySize, (name, size) => {
        const result = validateFile(name, size);
        if (result.ok) return;
        if (!hasAllowedExtension(name)) {
          expect(result.reason).toBe("format");
        } else if (size <= 0) {
          expect(result.reason).toBe("empty");
        } else {
          expect(size).toBeGreaterThan(52_428_800);
          expect(result.reason).toBe("size");
        }
        expect(result.message.length).toBeGreaterThan(0);
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("reports 'empty' for a valid name with size 0 and 'size' for a valid name over 50 MB", () => {
    fc.assert(
      fc.property(
        validName,
        fc.integer({ min: MAX_UPLOAD_BYTES + 1, max: MAX_UPLOAD_BYTES * 4 }),
        fc.integer({ min: -1000, max: 0 }),
        (name, tooBig, nonPositive) => {
          expect(validateFile(name, nonPositive)).toMatchObject({ ok: false, reason: "empty" });
          expect(validateFile(name, tooBig)).toMatchObject({ ok: false, reason: "size" });
        },
      ),
      { numRuns: NUM_RUNS },
    );
  });

  it("accepts boundary sizes 1 and 52,428,800 and rejects 52,428,801 for a valid name", () => {
    expect(validateFile("notes.PDF", 1).ok).toBe(true);
    expect(validateFile("notes.Txt", 52_428_800).ok).toBe(true);
    expect(validateFile("notes.docx", 52_428_801)).toMatchObject({ ok: false, reason: "size" });
    expect(validateFile("notes.docx", 0)).toMatchObject({ ok: false, reason: "empty" });
    expect(validateFile("notes.exe", 10)).toMatchObject({ ok: false, reason: "format" });
  });
});
