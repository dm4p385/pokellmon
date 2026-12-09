import type { Stat } from "../types";
import { statText } from "../lib/format";
import { Src } from "./common";

/** A dot with a 95% interval on a fixed 0..max axis. Hand-written SVG in percent units so the dot stays round at any width. */
export function IntervalBar({ stat, color, max = 1, height = 18 }: { stat: Stat; color: string; max?: number; width?: number; height?: number }) {
  const x = (v: number) => `${(Math.max(0, Math.min(max, v)) / max) * 100}%`;
  const mid = height / 2;
  return (
    <div style={{ padding: "0 6px" }}>
      <svg width="100%" height={height} role="img" aria-label={statText(stat)} style={{ display: "block", overflow: "visible" }}>
        <line x1="0" x2="100%" y1={mid} y2={mid} stroke="var(--line)" strokeWidth={1} />
        <line x1="0" x2="0" y1={mid - 4} y2={mid + 4} stroke="var(--line-strong)" />
        {stat.lo != null && stat.hi != null && (
          <>
            <line x1={x(stat.lo)} x2={x(stat.hi)} y1={mid} y2={mid} stroke={color} strokeWidth={3} strokeLinecap="round" opacity={0.45} />
            <line x1={x(stat.lo)} x2={x(stat.lo)} y1={mid - 4} y2={mid + 4} stroke={color} strokeWidth={1.5} />
            <line x1={x(stat.hi)} x2={x(stat.hi)} y1={mid - 4} y2={mid + 4} stroke={color} strokeWidth={1.5} />
          </>
        )}
        <circle cx={x(stat.value)} cy={mid} r={4.5} fill={color} />
      </svg>
    </div>
  );
}

export function StatText({ stat, title }: { stat: Stat; title?: string }) {
  return (
    <Src s={stat.source} title={title}>
      {statText(stat)}
    </Src>
  );
}
