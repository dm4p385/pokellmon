import { useEffect, useState } from "react";

export interface Loc {
  path: string[];
  query: Record<string, string>;
  raw: string;
}

export function parseHash(hash: string): Loc {
  const raw = hash.replace(/^#/, "") || "/";
  const [p, q = ""] = raw.split("?");
  const path = p.split("/").filter(Boolean).map((s) => decodeURIComponent(s));
  const query: Record<string, string> = {};
  for (const kv of q.split("&")) {
    if (!kv) continue;
    const [k, v = ""] = kv.split("=");
    query[decodeURIComponent(k)] = decodeURIComponent(v);
  }
  return { path, query, raw };
}

export function useLoc(): Loc {
  const [loc, setLoc] = useState(() => parseHash(window.location.hash));
  useEffect(() => {
    const on = () => setLoc(parseHash(window.location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return loc;
}

/** Go to a hash route. `replace` keeps the back button useful while stepping through a replay. */
export function go(hash: string, replace = false): void {
  const target = hash.startsWith("#") ? hash : "#" + hash;
  if (replace) {
    history.replaceState(null, "", target);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  } else {
    window.location.hash = target;
  }
}

const e = encodeURIComponent;
export const href = {
  home: () => "#/",
  list: (group: string) => `#/${group}`,
  source: (sid: string) => `#/s/${e(sid)}`,
  replay: (sid: string, c: string, arm: string, step = 0) => `#/s/${e(sid)}/c/${e(c)}/a/${e(arm)}/step/${step}`,
  compare: (sid: string, c: string, a: string, b: string, at?: number) =>
    `#/s/${e(sid)}/c/${e(c)}/compare/${e(a)}/${e(b)}${at != null ? `?at=${at}` : ""}`,
};
