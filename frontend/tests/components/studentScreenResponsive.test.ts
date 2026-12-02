/**
 * Responsive contract of the redesigned student screens (task 30.4), checked on the stylesheet
 * source because jsdom does not apply imported CSS. The tests assert semantic breakpoints and
 * layout rules, not pixels: which compositions are single column by default, where a second
 * column or the assistant session pane appears, and that the composer never overlays the thread.
 *
 * Validates: Requirements 13.1-13.12, 17.6, 19.5-19.10
 */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const HERE = dirname(fileURLToPath(import.meta.url));
const screensCss = readFileSync(resolve(HERE, "../../src/styles/screens.css"), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");

interface MediaBlock {
  query: string;
  body: string;
}

/** Splits a stylesheet into the rules outside `@media` and the `@media` blocks (brace matched). */
function splitMedia(css: string): { base: string; media: MediaBlock[] } {
  const media: MediaBlock[] = [];
  let base = "";
  let index = 0;
  while (index < css.length) {
    const at = css.indexOf("@media", index);
    if (at === -1) {
      base += css.slice(index);
      break;
    }
    base += css.slice(index, at);
    const open = css.indexOf("{", at);
    const query = css.slice(at + "@media".length, open).trim();
    let depth = 1;
    let cursor = open + 1;
    while (cursor < css.length && depth > 0) {
      if (css[cursor] === "{") depth += 1;
      else if (css[cursor] === "}") depth -= 1;
      cursor += 1;
    }
    media.push({ query, body: css.slice(open + 1, cursor - 1) });
    index = cursor;
  }
  return { base, media };
}

/** Declarations of every rule whose selector list contains `selector` exactly. */
function declarationsOf(css: string, selector: string): string {
  const bodies: string[] = [];
  for (const match of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const selectors = (match[1] ?? "").split(",").map((part) => part.trim());
    if (selectors.includes(selector)) bodies.push(match[2] ?? "");
  }
  return bodies.join("\n");
}

/** Number of grid tracks in a `grid-template-columns` value (top-level tokens only). */
function trackCount(declarations: string): number {
  const value = /grid-template-columns:\s*([^;]+);/.exec(declarations)?.[1];
  if (value === undefined) return 1;
  const repeat = /^repeat\(\s*(\d+)\s*,/.exec(value.trim());
  if (repeat?.[1]) return Number(repeat[1]);
  let depth = 0;
  let tokens = 0;
  let inToken = false;
  for (const char of value.trim()) {
    if (char === "(") depth += 1;
    if (char === ")") depth -= 1;
    if (/\s/.test(char) && depth === 0) inToken = false;
    else if (!inToken) {
      inToken = true;
      tokens += 1;
    }
  }
  return tokens;
}

const { base, media } = splitMedia(screensCss);

function mediaFor(query: string): string {
  return media
    .filter((block) => block.query.replace(/\s+/g, " ") === query)
    .map((block) => block.body)
    .join("\n");
}

const DESKTOP = "(min-width: 64rem)";
const TABLET = "(min-width: 45rem)";

describe("assistant chat composition (Req 13.4-13.12, 17.6)", () => {
  it("is one reading flow by default and a session pane beside the conversation at the desktop breakpoint", () => {
    expect(trackCount(declarationsOf(base, ".assistant-chat"))).toBe(1);
    expect(trackCount(declarationsOf(mediaFor(DESKTOP), ".assistant-chat"))).toBe(2);
  });

  it("hides only the duplicate session pane on small screens and shows it from the desktop breakpoint", () => {
    expect(declarationsOf(base, ".assistant-chat__session-pane")).toMatch(/display:\s*none/);
    expect(declarationsOf(mediaFor(DESKTOP), ".assistant-chat__session-pane")).toMatch(/display:\s*flex/);
    // The conversation pane itself is never hidden, so the thread and composer exist at every width.
    for (const selector of [".assistant-chat__conversation", ".assistant-chat__thread", ".assistant-chat__composer"]) {
      expect(declarationsOf(base, selector), selector).not.toMatch(/display:\s*none/);
    }
  });

  it("keeps the composer in the flow so it never overlays or hides the newest message", () => {
    const composer = declarationsOf(base, ".assistant-chat__composer");
    expect(composer).toMatch(/position:\s*relative/);
    expect(screensCss).not.toMatch(/\.assistant-chat__composer[^{}]*\{[^}]*position:\s*(fixed|sticky)/);
    expect(media.map((block) => declarationsOf(block.body, ".assistant-chat__composer")).join("\n")).not.toMatch(
      /position:\s*(fixed|sticky)/,
    );
  });

  it("breaks long message text instead of widening the page", () => {
    expect(declarationsOf(base, ".assistant-message__content")).toMatch(/overflow-wrap:\s*anywhere/);
    expect(declarationsOf(base, ".assistant-message__surface")).toMatch(/min-width:\s*0/);
    expect(declarationsOf(base, ".assistant-chat__conversation")).toMatch(/min-width:\s*0/);
  });

  it("scrolls the desktop session pane inside itself", () => {
    const pane = declarationsOf(mediaFor(DESKTOP), ".assistant-chat__session-pane");
    expect(pane).toMatch(/overflow-y:\s*auto/);
    expect(pane).toMatch(/max-height:/);
  });
});

describe("assistant session list composition (Req 13.1-13.3)", () => {
  it("stacks the new-session form above the session rows by default and splits them from 45rem", () => {
    expect(trackCount(declarationsOf(base, ".assistant-session-list__layout"))).toBe(1);
    expect(trackCount(declarationsOf(mediaFor(TABLET), ".assistant-session-list__layout"))).toBe(2);
  });

  it("lets long topic names wrap inside a session row", () => {
    expect(declarationsOf(base, ".assistant-session-row__link")).toMatch(/overflow-wrap:\s*anywhere/);
  });
});

describe("gap report and topic detail composition (Req 10.1-11.10)", () => {
  it("shows topic detail sections in one column and two columns from the desktop breakpoint", () => {
    expect(trackCount(declarationsOf(base, ".topic-detail__sections"))).toBe(1);
    expect(trackCount(declarationsOf(mediaFor(DESKTOP), ".topic-detail__sections"))).toBe(2);
  });
});

describe("revision plan composition (Req 12.1-12.16)", () => {
  it("wraps summary metrics, change records and form fields with auto-fit tracks that fit a 360px screen", () => {
    for (const selector of [".plan-summary-grid", ".plan-change-record", ".plan-form-fields"]) {
      expect(declarationsOf(base, selector), selector).toMatch(/repeat\(auto-fit,\s*minmax\(min\(100%,/);
    }
  });

  it("stacks the plan row facts below 720px without hiding any of them", () => {
    const narrow = mediaFor("(max-width: 44.99rem)");
    expect(narrow).toMatch(/\.plan-list__details/);
    expect(narrow).not.toMatch(/display:\s*none/);
    expect(declarationsOf(narrow, ".plan-list__details")).toMatch(/grid-template-columns:\s*1fr/);
  });
});
