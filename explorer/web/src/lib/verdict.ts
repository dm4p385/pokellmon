import type { Judgement, Step, Timeline } from "../types";

export type Verdict = "best" | "ok" | "wrong" | "unknown";

/** The per-decision verdict the strip shows. Rules (also printed in the legend):
 *  solver: its own verdict (honest overlay never changes it, it adds a warning);
 *  oracle: rejected by the harness = wrong; chose the top-scoring target = best; any other accepted target = ok;
 *  candidates: correct = best, accepted but not correct = ok, refused = wrong. */
export function stepVerdict(step: Step): Verdict | null {
  if (!step.decision) return null;
  const j: Judgement | undefined = step.judgement;
  if (!j) return step.reply.valid === false ? "wrong" : "unknown";
  if (j.kind === "solver") return j.verdict;
  if (j.kind === "oracle") {
    if (j.accepted === false || step.reply.valid === false) return "wrong";
    if (j.chosen == null) return "unknown";
    const s = j.scores.find((x) => x.label === j.chosen);
    const top = Math.max(...j.scores.map((x) => x.score), -Infinity);
    if (!s) return "unknown";
    return s.score >= top ? "best" : "ok";
  }
  if (j.correct == null) return "unknown";
  if (j.correct) return "best";
  const c = j.candidates.find((x) => x.call === j.chosen);
  return c && c.accepted ? "ok" : "wrong";
}

export function isBad(step: Step): boolean {
  if (step.reply.valid === false) return true;
  const j = step.judgement;
  if (!j) return false;
  if (j.kind === "solver") return j.verdict === "wrong" || j.honest?.significantly_worse === true;
  if (j.kind === "oracle") return j.accepted === false;
  return j.correct === false;
}

export function badSteps(t: Timeline): number[] {
  return t.steps.filter(isBad).map((s) => s.i);
}

export function decisionSteps(t: Timeline): number[] {
  return t.steps.filter((s) => s.decision).map((s) => s.i);
}

export const verdictWords: Record<Verdict, string> = {
  best: "Best",
  ok: "Fine",
  wrong: "Wrong",
  unknown: "No reference",
};
