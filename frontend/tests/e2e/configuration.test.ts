// @vitest-environment node
/**
 * Configuration checks: the default API base URL, the dev server port, the environment variable
 * prefix, the `.env.example` contents and the absence of hard-coded secrets in `src`.
 *
 * Validates: Requirements 18.1, 18.2, 18.10
 */
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

import { afterEach, describe, expect, it, vi } from "vitest";

import viteConfig from "../../vite.config";

const FRONTEND_DIR = fileURLToPath(new URL("../../", import.meta.url));
const SRC_DIR = join(FRONTEND_DIR, "src");

function sourceFiles(directory: string): string[] {
  const files: string[] = [];
  for (const entry of readdirSync(directory)) {
    const path = join(directory, entry);
    if (statSync(path).isDirectory()) files.push(...sourceFiles(path));
    else if (/\.(ts|tsx|js|jsx|json|html|css)$/.test(entry)) files.push(path);
  }
  return files;
}

// ---------------------------------------------------------------------------
// Default API base URL (Req 18.1)
// ---------------------------------------------------------------------------

afterEach(() => {
  vi.unstubAllEnvs();
  vi.resetModules();
});

async function loadConfigWith(value: string | undefined) {
  vi.resetModules();
  vi.unstubAllEnvs();
  if (value === undefined) {
    delete (import.meta.env as Record<string, unknown>).VITE_API_BASE_URL;
  } else {
    vi.stubEnv("VITE_API_BASE_URL", value);
  }
  return import("../../src/config");
}

describe("API base URL (Req 18.1)", () => {
  it("defaults to http://localhost:8000 when VITE_API_BASE_URL is unset", async () => {
    const config = await loadConfigWith(undefined);
    expect(config.API_BASE_URL).toBe("http://localhost:8000");
    expect(config.DEFAULT_API_BASE_URL).toBe("http://localhost:8000");
  });

  it("defaults to http://localhost:8000 when VITE_API_BASE_URL is empty", async () => {
    const config = await loadConfigWith("");
    expect(config.API_BASE_URL).toBe("http://localhost:8000");
  });

  it("uses VITE_API_BASE_URL when it is set", async () => {
    const config = await loadConfigWith("https://api.example.test");
    expect(config.API_BASE_URL).toBe("https://api.example.test");
  });

  it("sends every request of a default client to the default base URL", async () => {
    await loadConfigWith("");
    const { createGapFinderClient } = await import("../../src/api/client");
    const requested: string[] = [];
    const original = globalThis.fetch;
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      requested.push(String(input));
      return new Response(JSON.stringify({ status: "ok" }), { status: 200, headers: { "Content-Type": "application/json" } });
    }) as typeof fetch;
    try {
      await createGapFinderClient().health();
    } finally {
      globalThis.fetch = original;
    }
    expect(requested).toEqual(["http://localhost:8000/health"]);
  });
});

// ---------------------------------------------------------------------------
// Vite configuration (Req 18.2, 18.10)
// ---------------------------------------------------------------------------

describe("vite.config.ts", () => {
  it("serves the dev server on port 3000 (Req 18.2)", () => {
    expect(viteConfig.server?.port).toBe(3000);
  });

  it("exposes only VITE_-prefixed variables to the bundle (Req 18.10)", () => {
    expect(viteConfig.envPrefix).toBe("VITE_");
  });

  it("does not inject other values into the bundle with `define`", () => {
    expect(viteConfig.define).toBeUndefined();
  });

  it("uses the same env prefix in the Vitest configuration", async () => {
    const vitestConfig = (await import("../../vitest.config")).default;
    expect(vitestConfig.envPrefix).toBe("VITE_");
  });
});

// ---------------------------------------------------------------------------
// .env.example (Req 18.1, 18.10)
// ---------------------------------------------------------------------------

describe(".env.example", () => {
  const text = readFileSync(join(FRONTEND_DIR, ".env.example"), "utf8");
  const assignments = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line !== "" && !line.startsWith("#"));

  it("lists only VITE_API_BASE_URL", () => {
    expect(assignments.map((line) => line.split("=", 1)[0])).toEqual(["VITE_API_BASE_URL"]);
  });

  it("gives VITE_API_BASE_URL the default backend address", () => {
    expect(assignments).toEqual(["VITE_API_BASE_URL=http://localhost:8000"]);
  });
});

// ---------------------------------------------------------------------------
// No secrets in the bundle (Req 18.10)
// ---------------------------------------------------------------------------

describe("src contains no hard-coded secrets", () => {
  const files = sourceFiles(SRC_DIR).map((path) => ({ name: relative(FRONTEND_DIR, path), text: readFileSync(path, "utf8") }));

  it("scans a meaningful set of files", () => {
    expect(files.length).toBeGreaterThan(50);
  });

  const secretPatterns: Array<[string, RegExp]> = [
    ["private key block", /-----BEGIN [A-Z ]*PRIVATE KEY-----/],
    ["AWS access key id", /\bAKIA[0-9A-Z]{16}\b/],
    ["OpenAI or Stripe style key", /\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b|\bsk-[A-Za-z0-9]{20,}\b/],
    ["GitHub token", /\bgh[pousr]_[A-Za-z0-9]{30,}\b/],
    ["Slack token", /\bxox[abprs]-[A-Za-z0-9-]{10,}\b/],
    ["Google API key", /\bAIza[0-9A-Za-z_-]{35}\b/],
    ["JSON web token", /\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]*/],
    ["credentials inside a URL", /\b[a-z][a-z0-9+.-]*:\/\/[^\s/:@'"`]+:[^\s/@'"`]+@/i],
    [
      "secret assigned a string literal",
      /\b(?:api[_-]?key|secret|client[_-]?secret|private[_-]?key|access[_-]?token|auth[_-]?token|password)\w*\s*[:=]\s*(?:"[^"\s]{8,}"|'[^'\s]{8,}')/i,
    ],
  ];

  it.each(secretPatterns)("has no %s", (_label, pattern) => {
    const hits = files.filter((file) => pattern.test(file.text)).map((file) => file.name);
    expect(hits).toEqual([]);
  });

  it("reads only VITE_API_BASE_URL from the environment", () => {
    const variables = new Set<string>();
    for (const file of files) {
      for (const match of file.text.matchAll(/import\.meta\.env\.([A-Za-z0-9_]+)/g)) variables.add(match[1] as string);
      expect(file.text, `${file.name} reads process.env`).not.toMatch(/\bprocess\.env\b/);
    }
    expect(Array.from(variables)).toEqual(["VITE_API_BASE_URL"]);
  });

  it("does not read the whole environment object", () => {
    const hits = files.filter((file) => /import\.meta\.env(?!\.[A-Za-z_])/.test(file.text)).map((file) => file.name);
    expect(hits).toEqual([]);
  });

  it("keeps real environment files out of version control", () => {
    const ignore = readFileSync(join(FRONTEND_DIR, ".gitignore"), "utf8").split(/\r?\n/);
    expect(ignore).toContain(".env");
    expect(ignore).toContain(".env.local");
  });
});
