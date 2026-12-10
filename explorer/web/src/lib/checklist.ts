import type { Step } from "../types";

/** One line of the CHECKLIST section of a planner/executor prompt: a label the model may name as a target. */
export interface CheckItem {
  label: string;          // "N1", "D2", "EW", "XS" ...
  what: string;           // "person", "door", "sign", "unseen area west", "edge"
  x: number | null;       // null for lines the prompt gives without coordinates (a crossed edge)
  y: number | null;
  note: string;           // the rest of the line: "not entered yet", "-> Player's house 1F ..."
  tiles?: number;         // walking distance for unseen areas
}

const WITH_XY = /^(\w+)\s+(.+?)\s+(?:(\d+) tiles?\s+)?\((\d+),\s*(\d+)\)\s*(.*)$/;
const NO_XY = /^(\w+)\s+(.+?)\s*$/;

/** Parse the CHECKLIST of a prompt exactly as the model read it. Returns [] if the prompt has none. */
export function parseChecklist(prompt: string | null | undefined): CheckItem[] {
  if (!prompt) return [];
  const m = /== CHECKLIST ==\n([\s\S]*?)(?:\n\n|\n==|$)/.exec(prompt);
  if (!m) return [];
  const out: CheckItem[] = [];
  for (const line of m[1].split("\n")) {
    const a = WITH_XY.exec(line);
    if (a) {
      out.push({ label: a[1], what: a[2].trim(), tiles: a[3] ? parseInt(a[3], 10) : undefined, x: parseInt(a[4], 10), y: parseInt(a[5], 10), note: a[6].trim() });
      continue;
    }
    const b = NO_XY.exec(line);
    if (b) out.push({ label: b[1], what: b[2].trim().split(/\s{2,}/)[0], x: null, y: null, note: b[2].trim().split(/\s{2,}/).slice(1).join(" ") });
  }
  return out;
}

/** The checklist for the map shown at step `n` (the state AFTER the step). Prefer the prompt the arm saw at the
 *  latest decision at or before `n` on this same map visit (what it chose from); otherwise the next prompt on the
 *  same visit. A prompt from another visit of the same map is never used: labels are renumbered per visit. */
export function checklistAt(steps: Step[], n: number): { items: CheckItem[]; from: number | null } {
  const cur = steps[n];
  if (!cur || cur.state.kind !== "world") return { items: [], from: null };
  const here = cur.state;
  const matches = (i: number): CheckItem[] => {
    const prompt = steps[i].seen.prompt;
    if (!prompt) return [];
    const loc = /^Location: (.*?) \(\d+, \d+\)/m.exec(prompt);
    return loc && loc[1] === here.map_name ? parseChecklist(prompt) : [];
  };
  for (let i = n; i >= 0; i--) {
    const s = steps[i].state;
    if (i < n && (s.kind !== "world" || s.map !== here.map)) break;
    const items = matches(i);
    if (items.length) return { items, from: i };
  }
  for (let i = n + 1; i < steps.length; i++) {
    const before = steps[i - 1].state;
    if (before.kind !== "world" || before.map !== here.map) break;
    const items = matches(i);
    if (items.length) return { items, from: i };
  }
  return { items: [], from: null };
}

/** "N1 (npc)" -> "N1" */
export function targetLabel(target: string | undefined): string | null {
  if (!target) return null;
  const m = /^(\w+)/.exec(target);
  return m ? m[1] : null;
}
