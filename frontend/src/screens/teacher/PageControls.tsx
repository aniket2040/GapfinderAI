/**
 * Total count and previous/next controls of a paged list (Req 15.1, 15.9).
 * Each control is disabled when no further page exists in its direction, and while a
 * page request is in flight.
 */
import { buttonClassName } from "../../components/Button";

export interface PageControlsProps {
  /** Noun used in the labels, for example "classes" or "students". */
  noun: string;
  total: number;
  offset: number;
  /** Number of items on the current page. */
  count: number;
  disabled?: boolean;
  onPrevious: () => void;
  onNext: () => void;
}

export function hasPreviousPage(offset: number): boolean {
  return offset > 0;
}

export function hasNextPage(offset: number, count: number, total: number): boolean {
  return offset + count < total;
}

export function PageControls({ noun, total, offset, count, disabled = false, onPrevious, onNext }: PageControlsProps) {
  const from = count === 0 ? 0 : offset + 1;
  const to = offset + count;
  return (
    <nav className="pagination" aria-label={`${noun} pages`} data-testid={`${noun}-pager`}>
      <div className="pagination__summary">
        <p data-testid={`${noun}-total`}>{`Total ${noun}: ${total}`}</p>
        <p>{`Showing ${from} to ${to}`}</p>
      </div>
      <div className="action-cluster">
        <button
          type="button"
          className={buttonClassName({ variant: "secondary" })}
          onClick={onPrevious}
          disabled={disabled || !hasPreviousPage(offset)}
          data-testid={`${noun}-previous`}
        >
          Previous page
        </button>
        <button
          type="button"
          className={buttonClassName({ variant: "secondary" })}
          onClick={onNext}
          disabled={disabled || !hasNextPage(offset, count, total)}
          data-testid={`${noun}-next`}
        >
          Next page
        </button>
      </div>
    </nav>
  );
}
