import { useEffect, useState } from "react";

export const FIXTURES = import.meta.env.VITE_FIXTURES === "1";
// relative, so the static export works from any folder (the server serves the same paths under /api/)
const BASE = FIXTURES ? "/__fixtures__/api" : "api";

export class ApiError extends Error {
  constructor(public url: string, public status: number, message: string) {
    super(message);
  }
}

const cache = new Map<string, Promise<unknown>>();

export function enc(s: string | number): string {
  return encodeURIComponent(String(s));
}

export function apiGet<T>(path: string): Promise<T> {
  const url = `${BASE}/${path}.json`;
  let p = cache.get(url) as Promise<T> | undefined;
  if (!p) {
    p = fetch(url)
      .then(async (r) => {
        const text = await r.text();
        let body: unknown = null;
        try {
          body = JSON.parse(text);
        } catch {
          /* not json */
        }
        if (!r.ok) {
          const msg = (body as { error?: string } | null)?.error ?? text.slice(0, 300);
          throw new ApiError(url, r.status, msg || `HTTP ${r.status}`);
        }
        if (body === null) throw new ApiError(url, r.status, `The server answered ${r.status} but not with JSON: ${text.slice(0, 120)}`);
        return body as T;
      })
      .catch((e) => {
        cache.delete(url);
        if (e instanceof ApiError) throw e;
        throw new ApiError(url, 0, `Could not reach ${url}: ${(e as Error).message}`);
      });
    cache.set(url, p);
  }
  return p;
}

export type Loaded<T> = { state: "loading" } | { state: "error"; error: ApiError } | { state: "ok"; data: T };

/** Fetch `path` (null = nothing to fetch). */
export function useApi<T>(path: string | null): Loaded<T> {
  const [res, setRes] = useState<Loaded<T>>({ state: "loading" });
  useEffect(() => {
    if (path === null) return;
    let live = true;
    setRes({ state: "loading" });
    apiGet<T>(path).then(
      (data) => live && setRes({ state: "ok", data }),
      (error) => live && setRes({ state: "error", error }),
    );
    return () => {
      live = false;
    };
  }, [path]);
  return res;
}

export const paths = {
  overview: () => "overview",
  source: (sid: string) => `source/${enc(sid)}`,
  caseDetail: (sid: string, c: string) => `case/${enc(sid)}/${enc(c)}`,
  timeline: (sid: string, c: string, arm: string) => `timeline/${enc(sid)}/${enc(c)}/${enc(arm)}`,
  compare: (sid: string, c: string, a: string, b: string) => `compare/${enc(sid)}/${enc(c)}/${enc(a)}/${enc(b)}`,
  world: (sid: string, version: number | string, seed: number | string) => `world/${enc(sid)}/${version}/${seed}`,
};
