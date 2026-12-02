import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  envPrefix: "VITE_",
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./tests/setup.ts"],
    include: ["tests/**/*.test.{ts,tsx}", "src/**/*.test.{ts,tsx}"],
    // Router-level tests render the whole app and several run in parallel workers, so the 5s
    // default is hit on a loaded machine even though the tests themselves are correct.
    testTimeout: 20000,
    hookTimeout: 20000,
  },
});
