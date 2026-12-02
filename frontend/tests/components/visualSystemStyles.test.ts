/**
 * Stylesheet checks for the visual system (task 27.4). jsdom does not compute cascaded styles
 * from imported CSS, so these tests read the CSS source and check the rules that the components
 * depend on: reduced motion, the 44px touch-target classes, the keyboard focus style hook, the
 * token values, short color/border/opacity/transform transitions and the responsive data-list
 * rules. They also check that no shared component source sets an inline `style` attribute.
 *
 * Validates: Requirements 17.8, 17.9, 19.1, 19.2, 19.5, 19.6, 19.9, 19.11
 */
import { readFileSync, readdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const HERE = dirname(fileURLToPath(import.meta.url));

function sourcePath(relative: string): string {
  return resolve(HERE, relative);
}

function readSource(relative: string): string {
  return readFileSync(sourcePath(relative), "utf8");
}

const stripComments = (css: string): string => css.replace(/\/\*[\s\S]*?\*\//g, "");

const tokensCss = stripComments(readSource("../../src/styles/tokens.css"));
const globalsCss = stripComments(readSource("../../src/styles/globals.css"));
const layoutCss = stripComments(readSource("../../src/styles/layout.css"));
const componentsCss = stripComments(readSource("../../src/styles/components.css"));
const screensCss = stripComments(readSource("../../src/styles/screens.css"));
const indexCss = stripComments(readSource("../../src/styles/index.css"));
const allCss = [tokensCss, globalsCss, layoutCss, componentsCss, stripComments(readSource("../../src/styles/reset.css"))].join(
  "\n",
);

interface Rule {
  selectors: string[];
  body: string;
}

/** Flat list of the innermost `selector { declarations }` blocks, including those inside @media. */
function parseRules(css: string): Rule[] {
  const rules: Rule[] = [];
  const pattern = /([^{}]+)\{([^{}]*)\}/g;
  for (const match of css.matchAll(pattern)) {
    const selectors = (match[1] ?? "")
      .split(",")
      .map((selector) => selector.trim())
      .filter(Boolean);
    rules.push({ selectors, body: match[2] ?? "" });
  }
  return rules;
}

/** Declarations of every rule whose selector list contains `selector` exactly. */
function declarationsOf(css: string, selector: string): string {
  return parseRules(css)
    .filter((rule) => rule.selectors.includes(selector))
    .map((rule) => rule.body)
    .join("\n");
}

function tokenValue(name: string): string {
  const match = new RegExp(`${name}:\\s*([^;]+);`).exec(tokensCss);
  if (!match?.[1]) throw new Error(`Token ${name} is not defined`);
  return match[1].trim();
}

/** Converts `Nrem` or `Npx` to CSS pixels at the 16px root size. */
function toPx(value: string): number {
  const match = /^(-?[\d.]+)(rem|px)$/.exec(value);
  if (!match?.[1]) throw new Error(`Not a length: ${value}`);
  return match[2] === "rem" ? Number(match[1]) * 16 : Number(match[1]);
}

function luminance(hex: string): number {
  const channels = [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16) / 255);
  const [r, g, b] = channels.map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)) as [
    number,
    number,
    number,
  ];
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(foreground: string, background: string): number {
  const [light, dark] = [luminance(foreground), luminance(background)].sort((a, b) => b - a) as [number, number];
  return (light + 0.05) / (dark + 0.05);
}

describe("reduced motion (Req 19.11)", () => {
  const start = globalsCss.search(/@media\s*\(prefers-reduced-motion:\s*reduce\)/);
  // The block is the last rule of globals.css.
  const block = start === -1 ? null : globalsCss.slice(start);

  it("has a prefers-reduced-motion: reduce block in the global stylesheet", () => {
    expect(block).not.toBeNull();
  });

  it("removes animation, transition and smooth-scroll motion for every element", () => {
    const body = block ?? "";
    expect(body).toMatch(/\*,\s*\*::before,\s*\*::after\s*\{/);
    expect(body).toMatch(/animation-duration:\s*0\.01ms\s*!important/);
    expect(body).toMatch(/animation-iteration-count:\s*1\s*!important/);
    expect(body).toMatch(/transition-duration:\s*0\.01ms\s*!important/);
    expect(body).toMatch(/scroll-behavior:\s*auto/);
  });

  it("is imported by the style entry point after the tokens and reset", () => {
    const imports = Array.from(indexCss.matchAll(/@import\s+"\.\/([\w-]+\.css)"/g)).map((match) => match[1]);
    expect(imports).toEqual(["tokens.css", "reset.css", "globals.css", "layout.css", "components.css", "screens.css"]);
  });

  it("is loaded by the application entry point", () => {
    expect(readSource("../../src/main.tsx")).toMatch(/import\s+"\.\/styles\/index\.css"/);
  });

  it("limits transitions to color, border, background, opacity and transform feedback", () => {
    const allowed = new Set([
      "background-color",
      "border-color",
      "color",
      "opacity",
      "transform",
      "stroke",
      "fill",
    ]);
    const declarations = Array.from(allCss.matchAll(/transition:\s*([^;]+);/g)).map((match) => match[1] ?? "");
    expect(declarations.length).toBeGreaterThan(0);
    for (const declaration of declarations) {
      const properties = declaration
        .split(",")
        .map((part) => part.trim().split(/\s+/)[0] ?? "")
        .filter(Boolean);
      for (const property of properties) expect(allowed.has(property), `transition of ${property}`).toBe(true);
    }
    expect(allCss).not.toMatch(/transition:\s*all\b/);
  });

  it("animates only opacity and transform in keyframes, with no required animation", () => {
    const keyframes = Array.from(allCss.matchAll(/@keyframes\s+([\w-]+)\s*\{([\s\S]*?\n\})/g));
    expect(keyframes.map((match) => match[1]).sort()).toEqual(["pending-spin", "skeleton-pulse"]);
    for (const frame of keyframes) {
      const properties = Array.from((frame[2] ?? "").matchAll(/([\w-]+)\s*:/g)).map((match) => match[1]);
      for (const property of properties) expect(["opacity", "transform"]).toContain(property);
    }
  });
});

describe("touch targets (Req 19.6)", () => {
  it("defines the control target and height tokens as 44px", () => {
    expect(toPx(tokenValue("--control-min-target"))).toBe(44);
    expect(toPx(tokenValue("--control-height"))).toBeGreaterThanOrEqual(44);
  });

  it("gives every button variant the 44px minimum height and width through the shared .btn class", () => {
    const btn = declarationsOf(componentsCss, ".btn");
    expect(btn).toMatch(/min-height:\s*var\(--control-min-target\)/);
    expect(btn).toMatch(/min-width:\s*var\(--control-min-target\)/);
    for (const variant of ["primary", "secondary", "quiet", "destructive"]) {
      const rule = declarationsOf(componentsCss, `.btn--${variant}`);
      expect(rule, `.btn--${variant}`).not.toMatch(/min-height|height:/);
    }
  });

  it("lets only the compact size go below 44px, and restores 44px for coarse pointers", () => {
    const compact = declarationsOf(componentsCss, ".btn--compact");
    expect(compact).toMatch(/min-height:\s*2rem/);
    expect(compact).toMatch(/min-height:\s*var\(--control-min-target\)/);
    const coarse = /@media\s*\(pointer:\s*coarse\)\s*\{\s*\.btn--compact\s*\{([^}]*)\}/.exec(componentsCss);
    expect(coarse?.[1]).toMatch(/min-height:\s*var\(--control-min-target\)/);
  });

  it("makes whole choice rows (checkbox and radio) 44px targets and keeps text fields at control height", () => {
    expect(declarationsOf(componentsCss, ".choice")).toMatch(/min-height:\s*var\(--control-min-target\)/);
    expect(declarationsOf(componentsCss, ".input")).toMatch(/min-height:\s*var\(--control-height\)/);
    expect(declarationsOf(componentsCss, ".select")).toMatch(/min-height:\s*var\(--control-height\)/);
  });

  it("stretches block buttons to the full container width", () => {
    expect(declarationsOf(componentsCss, ".btn--block")).toMatch(/width:\s*100%/);
  });
});

describe("keyboard focus style hook (Req 17.9)", () => {
  it("draws the focus ring on every :focus-visible element from the shared token", () => {
    const rule = declarationsOf(globalsCss, ":focus-visible");
    expect(rule).toMatch(/outline:\s*var\(--focus-ring\)/);
    expect(rule).toMatch(/outline-offset:\s*var\(--focus-ring-offset\)/);
    expect(toPx(tokenValue("--focus-ring-width"))).toBeGreaterThanOrEqual(2);
  });

  it("never removes the outline of a keyboard-focused control", () => {
    expect(declarationsOf(globalsCss, ":focus-visible")).not.toMatch(/outline:\s*(none|0)/);
    // Outlines may only be dropped for pointer focus and for the programmatic heading focus.
    const removals = parseRules(allCss)
      .filter((rule) => /outline:\s*(none|0)\b/.test(rule.body))
      .flatMap((rule) => rule.selectors)
      .sort();
    expect(removals).toEqual([":focus:not(:focus-visible)", 'h1[tabindex="-1"]:focus']);
  });

  it("sets no component-level outline removal", () => {
    expect(componentsCss).not.toMatch(/outline:\s*(none|0)\b/);
  });

  it("keeps the focus color at 3:1 or more against the canvas, the surface and the muted surface", () => {
    const focus = tokenValue("--color-focus");
    for (const background of ["--color-canvas", "--color-surface", "--color-surface-muted"]) {
      expect(contrast(focus, tokenValue(background)), background).toBeGreaterThanOrEqual(3);
    }
  });
});

describe("contrast of the token palette (Req 17.8)", () => {
  const surface = () => tokenValue("--color-surface");

  it("meets 4.5:1 for text colors on the surface and the canvas", () => {
    for (const color of ["--color-text", "--color-text-muted", "--color-success", "--color-warning", "--color-danger"]) {
      expect(contrast(tokenValue(color), surface()), color).toBeGreaterThanOrEqual(4.5);
      expect(contrast(tokenValue(color), tokenValue("--color-canvas")), `${color} on canvas`).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("meets 4.5:1 for muted text on the muted surface and for action text on the action color", () => {
    expect(contrast(tokenValue("--color-text-muted"), tokenValue("--color-surface-muted"))).toBeGreaterThanOrEqual(4.5);
    expect(contrast(tokenValue("--color-on-action"), tokenValue("--color-action"))).toBeGreaterThanOrEqual(4.5);
    expect(contrast(tokenValue("--color-on-action"), tokenValue("--color-danger"))).toBeGreaterThanOrEqual(4.5);
  });

  it("meets 3:1 for control borders that convey information", () => {
    expect(contrast(tokenValue("--color-border-strong"), surface())).toBeGreaterThanOrEqual(3);
  });
});

describe("typography, measure and widths (Req 19.2, 19.5)", () => {
  it("uses a system sans-serif stack, a 16px base size and a 1.5 body line height", () => {
    expect(tokenValue("--font-sans")).toMatch(/system-ui/);
    expect(tokenValue("--font-sans")).toMatch(/sans-serif\s*$/);
    expect(toPx(tokenValue("--text-md"))).toBeGreaterThanOrEqual(16);
    expect(Number(tokenValue("--line-height-body"))).toBeGreaterThanOrEqual(1.5);
    const body = declarationsOf(globalsCss, "body");
    expect(body).toMatch(/font-size:\s*var\(--text-md\)/);
    expect(body).toMatch(/line-height:\s*var\(--line-height-body\)/);
    expect(body).toMatch(/font-family:\s*var\(--font-sans\)/);
  });

  it("limits long-form text to 75 characters", () => {
    const measure = /^(\d+)ch$/.exec(tokenValue("--measure"));
    expect(Number(measure?.[1])).toBeLessThanOrEqual(75);
    expect(declarationsOf(globalsCss, "p")).toMatch(/max-width:\s*var\(--measure\)/);
  });

  it("constrains ordinary content to 1200px and form content to 720px", () => {
    expect(toPx(tokenValue("--content-width"))).toBe(1200);
    expect(toPx(tokenValue("--form-width"))).toBe(720);
    expect(declarationsOf(layoutCss, ".page-shell")).toMatch(/max-width:\s*var\(--content-width\)/);
    expect(declarationsOf(layoutCss, ".page-shell--form")).toMatch(/max-width:\s*var\(--form-width\)/);
    expect(declarationsOf(layoutCss, ".page-shell--wide")).toMatch(/max-width:\s*none/);
  });

  it("uses no decorative gradients in any stylesheet", () => {
    expect(allCss).not.toMatch(/gradient\(/);
    expect(screensCss).not.toMatch(/gradient\(/);
  });

  it("limits shadows to the one raised token and flat zero-blur indicators (Req 17.6, 19.1)", () => {
    // The token system defines exactly one shadow. Components may use it, remove it, or draw a
    // flat zero-blur stroke (a focus ring or a current-item bar). No other blurred shadow exists.
    const defined = Array.from(tokensCss.matchAll(/--shadow-[\w-]+:/g)).map((match) => match[0]);
    expect(defined).toEqual(["--shadow-raised:"]);

    const declarations = [layoutCss, componentsCss, screensCss, globalsCss].flatMap((css) =>
      Array.from(css.matchAll(/box-shadow:\s*([^;]+);/g)).map((match) => (match[1] ?? "").trim()),
    );
    expect(declarations.length).toBeGreaterThan(0);
    // offset-x offset-y blur(0) [spread] color, with an optional leading `inset`.
    const flatStroke = /^(inset\s+)?(0|-?\d+px)\s+(0|-?\d+px)\s+0\s/;
    for (const declaration of declarations) {
      const allowed = declaration === "var(--shadow-raised)" || declaration === "none" || flatStroke.test(declaration);
      expect(allowed, `box-shadow: ${declaration}`).toBe(true);
    }
  });
});

describe("responsive data lists and tables (Req 19.9, 17.6)", () => {
  it("scrolls wide tables inside their own wrapper", () => {
    const wrap = declarationsOf(componentsCss, ".table-wrap");
    expect(wrap).toMatch(/max-width:\s*100%/);
    expect(wrap).toMatch(/overflow-x:\s*auto/);
  });

  it("stacks rows below 720px with the column heading printed from data-label", () => {
    const stacked = /@media\s*\(max-width:\s*44\.99rem\)\s*\{([\s\S]*?)\n\}\n/.exec(componentsCss)?.[1] ?? "";
    expect(stacked).toMatch(/\.data-table--stacked\s+td/);
    expect(stacked).toMatch(/content:\s*attr\(data-label\)/);
    expect(stacked).toMatch(/display:\s*block/);
  });

  it("hides no value or action by viewport width: display:none only on [hidden] and two non-action duplicates", () => {
    expect(componentsCss).not.toMatch(/display:\s*none/);
    expect(componentsCss).not.toMatch(/visibility:\s*hidden/);
    expect(screensCss).not.toMatch(/visibility:\s*hidden/);

    const hiders = [layoutCss, screensCss]
      .flatMap((css) => parseRules(css))
      .filter((rule) => /display:\s*none/.test(rule.body))
      .flatMap((rule) => rule.selectors)
      .sort();
    // - `.app-sidebar[hidden]`: the closed mobile drawer, opened again from the top bar.
    // - `.app-backdrop`: the non-interactive scrim, hidden once the persistent sidebar replaces the drawer.
    // - `.assistant-chat__session-pane`: the mobile default of a desktop-only copy of the session list.
    //   The chat header keeps "All sessions" at every width, so no action depends on the pane.
    expect(hiders).toEqual([".app-backdrop", ".app-sidebar[hidden]", ".assistant-chat__session-pane"]);

    // The assistant pane is shown again from the desktop breakpoint.
    const desktop = /@media\s*\(min-width:\s*64rem\)\s*\{([\s\S]*?)\n\}\n/.exec(screensCss.slice(screensCss.indexOf(".assistant-chat__session-pane")))?.[1] ?? "";
    expect(desktop).toMatch(/\.assistant-chat__session-pane\s*\{[^}]*display:\s*flex/);
  });

  it("lets data-list rows wrap and break long values", () => {
    expect(declarationsOf(componentsCss, ".data-list__row")).toMatch(/flex-wrap:\s*wrap/);
    expect(declarationsOf(componentsCss, ".data-list__primary")).toMatch(/overflow-wrap:\s*anywhere/);
  });

  it("provides the screen-reader-only helper used by ProgressSteps", () => {
    const hidden = declarationsOf(layoutCss, ".visually-hidden");
    expect(hidden).toMatch(/position:\s*absolute/);
    expect(hidden).toMatch(/clip:\s*rect\(0,\s*0,\s*0,\s*0\)/);
  });
});

describe("status and level styling (Req 17.7, 19.10)", () => {
  it("defines a color class for every status badge and every Level badge", () => {
    for (const key of ["completed", "processing", "failed", "unavailable"]) {
      expect(declarationsOf(componentsCss, `.badge--${key}`), `.badge--${key}`).toMatch(/--badge-color:/);
    }
    for (const key of ["weak", "medium", "strong", "insufficient_data"]) {
      expect(declarationsOf(componentsCss, `.badge--level-${key}`), `.badge--level-${key}`).toMatch(/--badge-color:/);
    }
  });

  it("defines a notice color class for every notice variant", () => {
    for (const key of ["success", "warning", "error", "neutral"]) {
      expect(declarationsOf(componentsCss, `.notice--${key}`), `.notice--${key}`).not.toBe("");
    }
  });
});

describe("shared component sources carry no obsolete inline styles", () => {
  const COMPONENTS = [
    "Button",
    "Card",
    "Citations",
    "EmptyState",
    "ErrorBanner",
    "FieldError",
    "FilterPanel",
    "LevelBadge",
    "LineChart",
    "ManualTopicForm",
    "Notice",
    "PageHeader",
    "PendingIndicator",
    "ProgressSteps",
    "Skeleton",
    "StatusBadge",
  ];

  it.each(COMPONENTS)("%s has no style prop", (name) => {
    const directory = sourcePath(`../../src/components/${name}`);
    const sources = readdirSync(directory).filter((file) => file.endsWith(".tsx"));
    expect(sources.length).toBeGreaterThan(0);
    for (const file of sources) {
      const source = readFileSync(resolve(directory, file), "utf8");
      expect(source, `${name}/${file}`).not.toMatch(/\bstyle=\{/);
      expect(source, `${name}/${file}`).not.toMatch(/\bstyle="/);
    }
  });
});
