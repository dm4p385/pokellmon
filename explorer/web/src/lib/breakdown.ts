import type { CaseRow } from "../types";

/** A clicked cell of a breakdown table: the cases in that row, for that arm. */
export interface Focus {
  by: string;
  key: string;
  rowLabel: string;
  arm: string;
  armLabel: string;
}

/** Does case `c` belong to breakdown row `key` of `by`? null = the case table does not carry that grouping. */
export function inRow(by: string, key: string, arm: string, c: CaseRow): boolean | null {
  switch (by) {
    case "situation":
      return c.situation === key;
    case "screen situation":
      return c.tags.includes(key);
    case "stop cause":
      return c.per_arm[arm]?.outcome === key;
    case "quest step reached": {
      const need = /^step(\d+)$/.exec(key);
      const total = /(\d+) quest steps/.exec(c.tags.join(" "));
      const score = c.per_arm[arm]?.score;
      if (!need || !total || score == null) return null;
      return Math.round(score * parseInt(total[1], 10)) >= parseInt(need[1], 10);
    }
    default:
      return null;
  }
}

/** Groupings whose rows can be opened in the case table (the others are computed from per-step rows). */
export const FILTERABLE = new Set(["situation", "screen situation", "stop cause", "quest step reached"]);
