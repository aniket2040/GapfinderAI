/**
 * Filters carried by the screen address (Req 11.6, 11.8, 11.9).
 *
 * Screens use this hook for the first data load so that the request uses exactly the
 * decoded address values. Invalid values are dropped and listed in `droppedKeys`.
 */
import { useMemo } from "react";
import { useSearchParams } from "react-router-dom";

import { decode, FILTER_KEYS, type DecodeResult } from "../../logic/filters/filterCodec";

export function useAddressFilters(): DecodeResult {
  const [searchParams] = useSearchParams();
  const text = searchParams.toString();
  return useMemo(() => decode(new URLSearchParams(text)), [text]);
}

/** Copy of `params` with every filter key removed. Other keys are kept. */
export function withoutFilterKeys(params: URLSearchParams): URLSearchParams {
  const next = new URLSearchParams(params);
  for (const key of Object.values(FILTER_KEYS)) next.delete(key);
  return next;
}
