import { render } from "@testing-library/react";
import fc from "fast-check";
import type { ReactElement } from "react";
import { describe, expect, it } from "vitest";
import { Citations } from "../../src/components/Citations";
import { ErrorBanner } from "../../src/components/ErrorBanner";
import { FieldError } from "../../src/components/FieldError";
import { ForbiddenNotice } from "../../src/components/ForbiddenNotice";
import { LevelBadge } from "../../src/components/LevelBadge";
import type { PresentedError } from "../../src/errors/presentError";

// Feature: gapfinder-frontend, Property 32: Plain-text rendering never interprets server-provided text as markup
// **Validates: Requirements 18.3**

const NUM_RUNS = 200;

/** Markup-like fragments mixed into arbitrary text. */
const markupFragments = [
  "<script>window.__pwned = true</script>",
  "<img src=x onerror=\"window.__pwned = true\">",
  "<svg onload=alert(1)>",
  "<a href=\"javascript:alert(1)\">x</a>",
  "<iframe src=\"about:blank\"></iframe>",
  "</span></li></ul>",
  "<b>bold</b>",
  "&lt;b&gt;",
  "&amp;",
  "&#60;script&#62;",
  "<!-- comment -->",
  "<style>body{display:none}</style>",
  "<![CDATA[x]]>",
  "\u0000",
  "{{constructor}}",
];

/** Arbitrary strings, including HTML tags, entities and script-like sequences. */
const serverTextArb: fc.Arbitrary<string> = fc
  .array(
    fc.oneof(
      { weight: 3, arbitrary: fc.string({ unit: "binary", maxLength: 40 }) },
      { weight: 2, arbitrary: fc.constantFrom(...markupFragments) },
      { weight: 1, arbitrary: fc.string({ unit: "grapheme", maxLength: 10 }) },
    ),
    { minLength: 1, maxLength: 6 },
  )
  .map((parts) => parts.join(""))
  .filter((s) => s.length > 0);

const FORBIDDEN_TAGS = "script, img, svg, iframe, a, b, style, object, embed, link, form, input";

function elementCount(root: Element): number {
  return root.querySelectorAll("*").length;
}

/**
 * Renders `build(text)` and `build("x")` (a string without markup) and checks:
 *  - the element structure is identical (the text created no elements),
 *  - no element of a dangerous type exists,
 *  - the element holding the text has exactly one text node equal to the input,
 *  - no script ran.
 */
function expectPlainText(
  build: (text: string) => ReactElement,
  text: string,
  textHolders: (container: HTMLElement) => Element[],
): void {
  const baseline = render(build("x"));
  const baselineCount = elementCount(baseline.container);
  baseline.unmount();

  const { container, unmount } = render(build(text));
  try {
    expect(elementCount(container)).toBe(baselineCount);
    expect(container.querySelectorAll(FORBIDDEN_TAGS)).toHaveLength(0);
    expect(container.querySelectorAll("[onerror], [onload], [onclick]")).toHaveLength(0);
    const holders = textHolders(container);
    expect(holders.length).toBeGreaterThan(0);
    for (const holder of holders) {
      expect(holder.childNodes).toHaveLength(1);
      expect(holder.firstChild?.nodeType).toBe(Node.TEXT_NODE);
      expect(holder.textContent).toBe(text);
    }
    expect((window as unknown as { __pwned?: boolean }).__pwned).toBeUndefined();
  } finally {
    unmount();
  }
}

function presented(message: string, unmatched: string[]): PresentedError {
  return {
    message,
    fieldErrors: {},
    unmatchedMessages: unmatched,
    retryAfterSeconds: null,
    kind: "generic",
  };
}

describe("Property 32: Plain-text rendering never interprets server-provided text as markup", () => {
  it("Citations renders file name and snippet as a single text node", () => {
    fc.assert(
      fc.property(serverTextArb, serverTextArb, (fileName, snippet) => {
        expectPlainText(
          (t) => (
            <Citations
              citations={[
                { document_id: "d1", chunk_index: 0, file_name: t === "x" ? "x" : fileName, snippet: t === "x" ? "x" : snippet },
              ]}
            />
          ),
          fileName,
          (c) => [c.querySelector('[data-testid="citation-file"]') as Element],
        );
        expectPlainText(
          (t) => (
            <Citations
              citations={[
                { document_id: "d1", chunk_index: 0, file_name: t === "x" ? "x" : fileName, snippet: t === "x" ? "x" : snippet },
              ]}
            />
          ),
          snippet,
          (c) => [c.querySelector('[data-testid="citation-snippet"]') as Element],
        );
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("ErrorBanner renders the message and unmatched messages as text", () => {
    fc.assert(
      fc.property(serverTextArb, serverTextArb, (message, unmatched) => {
        const unmatchedTexts = [unmatched, unmatched];
        const build = (t: string) => (
          <ErrorBanner error={presented(t === "x" ? "x" : message, t === "x" ? ["x", "x"] : unmatchedTexts)} />
        );
        expectPlainText(build, message, (c) => [c.querySelector('[data-testid="error-banner"] > p') as Element]);
        expectPlainText(build, unmatched, (c) =>
          Array.from(c.querySelectorAll('[data-testid="error-banner-messages"] > li')),
        );
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("FieldError renders its message as a single text node", () => {
    fc.assert(
      fc.property(serverTextArb, (message) => {
        expectPlainText(
          (t) => <FieldError controlId="f" message={t === "x" ? "x" : message} />,
          message,
          (c) => [c.querySelector('[data-testid="field-error-f"]') as Element],
        );
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("ForbiddenNotice (through ErrorBanner) ignores server text and creates no markup", () => {
    fc.assert(
      fc.property(serverTextArb, (message) => {
        const error: PresentedError = { ...presented(message, [message]), kind: "forbidden" };
        const { container, unmount } = render(<ForbiddenNotice error={error} />);
        try {
          expect(container.querySelectorAll(FORBIDDEN_TAGS)).toHaveLength(0);
          const p = container.querySelector('[data-testid="error-banner"] > p');
          expect(p?.childNodes).toHaveLength(1);
          expect(p?.textContent).toBe(message);
        } finally {
          unmount();
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });

  it("LevelBadge shows a fixed label for any server-provided level string", () => {
    fc.assert(
      fc.property(serverTextArb, (level) => {
        const { container, unmount } = render(<LevelBadge level={level} />);
        try {
          expect(elementCount(container)).toBe(1);
          expect(container.querySelectorAll(FORBIDDEN_TAGS)).toHaveLength(0);
          expect(container.textContent).not.toContain("<");
        } finally {
          unmount();
        }
      }),
      { numRuns: NUM_RUNS },
    );
  });
});
