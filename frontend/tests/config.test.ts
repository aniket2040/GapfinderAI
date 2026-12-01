import { describe, expect, it } from "vitest";
import { DEFAULT_API_BASE_URL, resolveApiBaseUrl } from "../src/config";

describe("resolveApiBaseUrl", () => {
  it("defaults to http://localhost:8000 when unset", () => {
    expect(resolveApiBaseUrl(undefined)).toBe("http://localhost:8000");
    expect(DEFAULT_API_BASE_URL).toBe("http://localhost:8000");
  });

  it("defaults when empty or whitespace", () => {
    expect(resolveApiBaseUrl("")).toBe(DEFAULT_API_BASE_URL);
    expect(resolveApiBaseUrl("   ")).toBe(DEFAULT_API_BASE_URL);
  });

  it("uses the configured value when present", () => {
    expect(resolveApiBaseUrl("https://api.example.com")).toBe("https://api.example.com");
  });
});
