/**
 * Responsive application-shell and authentication-layout integration tests.
 *
 * These tests exercise the semantic contracts at the shell breakpoint rather than taking
 * pixel snapshots: persistent desktop navigation, the labelled mobile drawer, keyboard
 * dismissal/focus restoration, role-specific destinations, and the standalone auth frame.
 *
 * Validates: Requirements 3.4-3.8, 17.1-17.11, 19.3, 19.4, 19.12
 */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { axe } from "jest-axe";
import { afterEach, describe, expect, it, vi } from "vitest";

import { navigationFor } from "../../src/routing/paths";
import { FakeApi, currentAddress, emailFor, installE2eSetup, renderApp } from "./harness";

installE2eSetup();

const HERE = dirname(fileURLToPath(import.meta.url));
const DESKTOP_QUERY = "(min-width: 64rem)";

/** Set the single content-driven breakpoint used by the responsive shell. */
function useShellViewport(desktop: boolean): void {
  vi.stubGlobal(
    "matchMedia",
    ((query: string): MediaQueryList =>
      ({
        matches: query === DESKTOP_QUERY ? desktop : false,
        media: query,
        onchange: null,
        addEventListener: () => undefined,
        removeEventListener: () => undefined,
        addListener: () => undefined,
        removeListener: () => undefined,
        dispatchEvent: () => true,
      }) as MediaQueryList) as typeof window.matchMedia,
  );
}

function navigationLabels(): string[] {
  return within(screen.getByRole("navigation", { name: "Main navigation" }))
    .getAllByRole("link")
    .map((link) => link.textContent?.trim() ?? "");
}

afterEach(() => {
  vi.unstubAllGlobals();
  document.body.classList.remove("is-scroll-locked");
});

describe("responsive signed-in shell", () => {
  it("keeps persistent student navigation on desktop, exposes the active destination, and passes axe", async () => {
    useShellViewport(true);
    const { container } = await renderApp(new FakeApi(), "/materials", { signedInAs: "student" });

    await screen.findByRole("heading", { level: 1, name: "Materials" });
    expect(screen.queryByRole("button", { name: "Menu" })).not.toBeInTheDocument();
    expect(screen.queryByRole("dialog", { name: "Navigation menu" })).not.toBeInTheDocument();
    expect(navigationLabels()).toEqual(navigationFor("student").map((entry) => entry.label));
    expect(screen.getByRole("link", { name: "Materials" })).toHaveAttribute("aria-current", "page");
    expect(screen.queryByRole("link", { name: "Classes" })).not.toBeInTheDocument();
    expect(screen.getByTestId("current-user-name")).toHaveTextContent(emailFor("student"));
    expect(screen.getByTestId("current-user-role")).toHaveTextContent("Student");

    expect(await axe(container)).toHaveNoViolations();
  });

  it("shows the teacher-only Classes destination in the desktop navigation and passes axe", async () => {
    useShellViewport(true);
    const { container } = await renderApp(new FakeApi(), "/classes", { signedInAs: "teacher" });

    await screen.findByRole("heading", { level: 1, name: "Classes" });
    expect(navigationLabels()).toEqual(navigationFor("teacher").map((entry) => entry.label));
    expect(screen.getByRole("link", { name: "Classes" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByTestId("current-user-name")).toHaveTextContent(emailFor("teacher"));
    expect(screen.getByTestId("current-user-role")).toHaveTextContent("Teacher");
    expect(await axe(container)).toHaveNoViolations();
  });

  it("uses a labelled mobile drawer that Escape closes and restores focus to its menu control", async () => {
    useShellViewport(false);
    const user = userEvent.setup();
    const { container } = await renderApp(new FakeApi(), "/dashboard", { signedInAs: "student" });

    await screen.findByRole("heading", { level: 1, name: "Dashboard" });
    const menu = screen.getByRole("button", { name: "Menu" });
    expect(menu).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("navigation", { name: "Main navigation" })).not.toBeInTheDocument();

    await user.click(menu);
    const drawer = screen.getByRole("dialog", { name: "Navigation menu" });
    expect(menu).toHaveAttribute("aria-expanded", "true");
    expect(drawer).toHaveAttribute("aria-modal", "true");
    expect(document.body).toHaveClass("is-scroll-locked");
    expect(screen.getByRole("button", { name: "Close menu" })).toHaveFocus();
    expect(navigationLabels()).toEqual(navigationFor("student").map((entry) => entry.label));

    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Navigation menu" })).not.toBeInTheDocument());
    expect(menu).toHaveAttribute("aria-expanded", "false");
    expect(menu).toHaveFocus();
    expect(document.body).not.toHaveClass("is-scroll-locked");
    expect(await axe(container)).toHaveNoViolations();
  });

  it("closes the mobile drawer after navigation and places focus on the destination heading", async () => {
    useShellViewport(false);
    const user = userEvent.setup();
    const { router } = await renderApp(new FakeApi(), "/dashboard", { signedInAs: "student" });

    await screen.findByRole("heading", { level: 1, name: "Dashboard" });
    await user.click(screen.getByRole("button", { name: "Menu" }));
    await user.click(screen.getByRole("link", { name: "Materials" }));

    await waitFor(() => expect(currentAddress(router)).toBe("/materials"));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Navigation menu" })).not.toBeInTheDocument());
    await waitFor(() => expect(screen.getByRole("heading", { level: 1, name: "Materials" })).toHaveFocus());
    expect(document.body).not.toHaveClass("is-scroll-locked");
  });
});

describe("focused authentication layouts at semantic breakpoints", () => {
  it.each([
    ["compact", false, "/signin", "Sign in", "Create an account"],
    ["desktop", true, "/register", "Create an account", "Sign in"],
  ] as const)("keeps the %s authentication screen standalone, semantically complete, and accessible", async (_name, desktop, address, title, switchLink) => {
    useShellViewport(desktop);
    const { container } = await renderApp(new FakeApi(), address);

    const heading = await screen.findByRole("heading", { level: 1, name: title });
    const layout = screen.getByTestId(address === "/signin" ? "sign-in-screen" : "register-screen");
    expect(layout).toHaveAttribute("aria-labelledby", heading.id);
    expect(within(layout).getByText("GapFinder AI")).toBeInTheDocument();
    expect(within(layout).getByText("Find the topics you have not mastered yet and get a plan to close the gaps.")).toBeInTheDocument();
    expect(within(layout).getByRole("form", { name: title })).toBeInTheDocument();
    expect(within(layout).getByRole("link", { name: switchLink })).toBeInTheDocument();
    expect(screen.queryByRole("navigation", { name: "Main navigation" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Menu" })).not.toBeInTheDocument();
    expect(await axe(container)).toHaveNoViolations();
  });

  it("uses a single-column auth frame below the shell breakpoint and two semantic regions from it upward", () => {
    const screensCss = readFileSync(resolve(HERE, "../../src/styles/screens.css"), "utf8");
    const baseLayout = /\.auth-layout\s*\{([\s\S]*?)\n\}/.exec(screensCss)?.[1] ?? "";
    const desktopLayout = /@media\s*\(min-width:\s*64rem\)\s*\{[\s\S]*?\.auth-layout\s*\{([\s\S]*?)\n\s*\}/.exec(screensCss)?.[1] ?? "";

    expect(baseLayout).toMatch(/display:\s*grid/);
    expect(baseLayout).not.toMatch(/grid-template-columns/);
    expect(desktopLayout).toMatch(/grid-template-columns:\s*minmax\(0,\s*5fr\)\s+minmax\(0,\s*6fr\)/);
    expect(screensCss).toMatch(/\.auth-brand/);
    expect(screensCss).toMatch(/\.auth-card/);
  });
});
