import { useEffect, useState } from 'react';

/** Follows a value only once it has stopped changing for `ms`, so wording doesn't flicker. */
export function useSteady<T>(value: T, ms: number): T {
  const [steady, setSteady] = useState(value);

  useEffect(() => {
    const id = window.setTimeout(() => setSteady(value), ms);
    return () => window.clearTimeout(id);
  }, [value, ms]);

  return steady;
}
