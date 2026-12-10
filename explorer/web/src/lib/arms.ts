import type { ArmRole, ArmSummary } from "../types";

const KNOWN: Record<string, string> = {
  qwen: "var(--arm-model)",
  qwen_sft: "var(--arm-sft)",
  subq: "var(--arm-teacher)",
  subq_http: "var(--arm-teacher)",
  solver: "var(--arm-ref)",
  oracle: "var(--arm-ref)",
  label: "var(--arm-ref)",
  honest: "var(--arm-ref)",
  stored: "var(--arm-teacher)",
  scripted: "var(--arm-ref)",
};
const ROLE: Record<ArmRole, string> = {
  model: "var(--arm-model)",
  teacher: "var(--arm-teacher)",
  reference: "var(--arm-ref)",
  baseline: "var(--arm-base)",
  label_source: "var(--arm-teacher)",
};

export function armColor(id: string, role?: ArmRole): string {
  return KNOWN[id] ?? (role ? ROLE[role] : "var(--arm-base)");
}

export function armLabel(arms: ArmSummary[] | undefined, id: string): string {
  return arms?.find((a) => a.id === id)?.label ?? id;
}

export const roleWords: Record<ArmRole, string> = {
  model: "model under study",
  teacher: "teacher",
  reference: "reference (ceiling)",
  baseline: "baseline",
  label_source: "label source",
};
