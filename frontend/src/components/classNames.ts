/** Joins class names, skipping falsy values. Presentation helper shared by the primitives. */
export function cx(...parts: ReadonlyArray<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}
