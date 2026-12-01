/**
 * SafeLogger: the only way application code writes to the browser console (Req 18.5, 18.6).
 *
 * Every argument, including request bodies, response bodies and ApiError objects, passes
 * through `redact` before it reaches `console`. Secrets known at runtime (access token,
 * refresh token, password) can be registered so that they are removed even when they sit
 * under a non-sensitive key or inside a longer string.
 */
import { redact } from "./redactor";

export type LogLevel = "debug" | "info" | "log" | "warn" | "error";

const secrets = new Set<string>();

/** Registers a secret string to be removed from all later log output. Empty values are ignored. */
export function registerSecret(value: string | null | undefined): void {
  if (typeof value === "string" && value.length > 0) secrets.add(value);
}

/** Forgets one secret, or all secrets when called without an argument. */
export function unregisterSecret(value?: string | null): void {
  if (value === undefined) secrets.clear();
  else if (value !== null) secrets.delete(value);
}

/** Redacts every argument with the currently registered secrets. */
export function redactForLog(args: readonly unknown[]): unknown[] {
  return args.map((arg) => redact(arg, secrets));
}

function write(level: LogLevel, args: readonly unknown[]): void {
  let safeArgs: unknown[];
  try {
    safeArgs = redactForLog(args);
  } catch {
    // Never fall back to the raw values: log nothing but a notice.
    safeArgs = ["[unloggable value]"];
  }
  const sink = typeof console !== "undefined" ? console[level] : undefined;
  if (typeof sink === "function") sink.apply(console, safeArgs);
}

export const SafeLogger = {
  debug: (...args: unknown[]): void => write("debug", args),
  info: (...args: unknown[]): void => write("info", args),
  log: (...args: unknown[]): void => write("log", args),
  warn: (...args: unknown[]): void => write("warn", args),
  error: (...args: unknown[]): void => write("error", args),
  registerSecret,
  unregisterSecret,
};

export type SafeLoggerType = typeof SafeLogger;
