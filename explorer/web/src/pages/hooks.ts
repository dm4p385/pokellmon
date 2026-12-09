import { useEffect, useState } from "react";
import type { Overview } from "../types";
import { apiGet, paths } from "../lib/api";

/** The plain title of a source, for breadcrumbs. */
export function useSourceTitle(sid: string): string | null {
  const [t, setT] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    apiGet<Overview>(paths.overview()).then((o) => live && setT(o.sources.find((s) => s.id === sid)?.title ?? null), () => {});
    return () => { live = false; };
  }, [sid]);
  return t;
}
