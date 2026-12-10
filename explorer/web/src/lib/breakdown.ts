import type { CaseRow } from "../types";

/** A clicked cell of a breakdown table: the cases in that row, for that arm. */
export interface Focus {
  by: string;
  key: string;
  rowLabel: string;
  arm: string;
  armLabel: string;
}

type Rule = (key: string, arm: string, c: CaseRow) => boolean | null;

const tag = (prefix: string): Rule => (key, _arm, c) => c.tags.includes(`${prefix}${key.replace(/^[pe]/, "")}`);

/** How a breakdown grouping maps back onto the case table. Only groupings that count CASES can be opened: the
 *  ones that count decisions or per-step rows (tool called, trigger, label action ...) have no case-level field. */
const RULES: [RegExp, Rule][] = [
  [/^situation$/, (key, _a, c) => c.situation === key],
  [/^screen situation$/, (key, _a, c) => c.tags.includes(key)],
  [/^stop cause$/, (key, arm, c) => c.per_arm[arm]?.outcome === key],
  [
    /^quest step reached$/,
    (key, arm, c) => {
      const need = /^step(\d+)$/.exec(key);
      const total = /(\d+) quest steps/.exec(c.tags.join(" "));
      const score = c.per_arm[arm]?.score;
      if (!need || !total || score == null) return null;
      return Math.round(score * parseInt(total[1], 10)) >= parseInt(need[1], 10);
    },
  ],
  [/^battle type$/, (key, _a, c) => c.tags.includes(key)],
  [/^your party size$/, (key, a, c) => tag("your party ")(key, a, c)],
  [/^foe party size$/, (key, a, c) => tag("foe team ")(key, a, c)],
  [/^strategy split$/, (key, _a, c) => c.tags.includes("strategy split") === (key === "split")],
  [
    /battles ended \(cause\)$/,
    (key, arm, c) => {
      const a = c.per_arm[arm];
      if (!a) return false;
      return a.outcome === key || (key === "ran away" && a.outcome === "ran") || a.flags.some((f) => f.startsWith(key)) || (!!a.error && key.startsWith("other error") && a.error.startsWith(key.slice("other error: ".length, 40 + 13)));
    },
  ],
  [/^why the battle's labelling stopped$/, (key, arm, c) => !!c.per_arm[arm]?.outcome.includes(`stopped: ${key}`)],
];

/** Does case `c` belong to breakdown row `key` of `by`? null = the case table does not carry that grouping. */
export function inRow(by: string, key: string, arm: string, c: CaseRow): boolean | null {
  const r = RULES.find(([re]) => re.test(by));
  return r ? r[1](key, arm, c) : null;
}

/** Can a cell of this grouping be opened as a list of cases? */
export function canFilter(by: string): boolean {
  return RULES.some(([re]) => re.test(by));
}
