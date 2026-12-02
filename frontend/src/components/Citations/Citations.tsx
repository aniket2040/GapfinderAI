/**
 * Citations (Req 18.3): file name and snippet of each `CitationPreview`, rendered as
 * plain text so HTML in server-provided text is shown literally. Renders nothing for
 * an empty or missing list.
 *
 * The list is a labelled group, not a landmark region or a heading: a screen can show many
 * source lists (one per message, recommendation or activity), and repeated regions with the same
 * name or a fixed heading level that skips levels would break landmark and heading navigation.
 */
import { useId } from "react";
import type { CitationPreview } from "@gapfinder/api-client";

export interface CitationsProps {
  citations: readonly CitationPreview[] | null | undefined;
}

export function Citations({ citations }: CitationsProps) {
  const titleId = useId();
  if (!citations || citations.length === 0) return null;
  return (
    <div role="group" aria-labelledby={titleId} data-testid="citations" className="citations">
      <p id={titleId} className="citations__title">
        Sources
      </p>
      <ul className="citations__list">
        {citations.map((citation, index) => (
          <li
            key={`${citation.document_id ?? "doc"}-${citation.chunk_index ?? index}-${index}`}
            className="citations__item"
          >
            <span data-testid="citation-file" className="citations__file">
              {citation.file_name || "Unknown source"}
            </span>
            {citation.snippet ? (
              <>
                {": "}
                <span data-testid="citation-snippet" className="citations__snippet">
                  {citation.snippet}
                </span>
              </>
            ) : null}
          </li>
        ))}
      </ul>
    </div>
  );
}
