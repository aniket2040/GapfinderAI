/**
 * `useRequest`: React binding for `RequestRunner`.
 *
 * `key` identifies the form or section. It scopes single-flight, the error (one per key,
 * Req 4.10), the retry input and the optional cache entry. Use one `useRequest` per key at
 * a time: leaving the screen (unmount) aborts the request in flight and clears the error.
 */
import { useCallback, useEffect, useRef, useSyncExternalStore } from "react";

import {
  defaultRequestRunner,
  deriveFlags,
  type RequestFlags,
  type RequestState,
  type RunOptions,
} from "./RequestRunner";

export type UseRequestOptions = RunOptions;

export type UseRequestResult<T> = RequestState<T> &
  RequestFlags & {
    /** Sends the request with the current `fn`. Ignored while one is in flight or a 429 countdown runs. */
    run: () => Promise<T | undefined>;
    /** Resends the last request with the input of that run. Ignored while `retryDisabled`. */
    retry: () => Promise<T | undefined>;
    /** Removes the shown error and countdown. */
    clearError: () => void;
  };

export function useRequest<T>(
  key: string,
  fn: (signal: AbortSignal) => Promise<T>,
  opts?: UseRequestOptions,
): UseRequestResult<T> {
  const cache = opts?.cache === true;
  const fnRef = useRef(fn);
  const optsRef = useRef(opts);
  fnRef.current = fn;
  optsRef.current = opts;

  const subscribe = useCallback((listener: () => void) => defaultRequestRunner.subscribe(key, listener), [key]);
  const getSnapshot = useCallback(() => defaultRequestRunner.getState<T>(key, { cache }), [key, cache]);
  const state = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);

  useEffect(() => {
    return () => defaultRequestRunner.leave(key);
  }, [key]);

  const run = useCallback(
    () => defaultRequestRunner.run<T>(key, fnRef.current, optsRef.current),
    [key],
  );
  const retry = useCallback(() => defaultRequestRunner.retry<T>(key), [key]);
  const clearError = useCallback(() => defaultRequestRunner.clearError(key), [key]);

  return { ...state, ...deriveFlags(state), run, retry, clearError };
}
