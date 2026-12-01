/**
 * Citations (Req 18.3): file name and snippet of each `CitationPreview`, rendered as
 * plain text so HTML in server-provided text is shown literally. Renders nothing for
 * an empty or missing list.
 */
import type { CitationPreview } from "@gapfinder/api-client";

export interface CitationsProps {
  citations: readonly CitationPreview[] | null | undefined;
}

export function Citations({ citations }: CitationsProps) {
  if (!citations || citations.length === 0) return null;
  return (
    <section aria-label="Sources" data-testid="citations">
      <h4 style={{ margin: "0.5rem 0 0.25rem" }}>Sources</h4>
      <ul style={{ margin: 0, paddingLeft: "1.25rem" }}>
        {citations.map((citation, index) => (
          <li key={`${citation.document_id ?? "doc"}-${citation.chunk_index ?? index}-${index}`}>
            <span data-testid="citation-file">{citation.file_name || "Unknown source"}</span>
            {citation.snippet ? (
              <>
                {": "}
                <span data-testid="citation-snippet">{citation.snippet}</span>
              </>
            ) : null}
          </li>
        ))}
      </ul>
    </section>
  );
}
