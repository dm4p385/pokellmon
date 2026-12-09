export function pct(x: number, digits = 0): string {
  return `${(x * 100).toFixed(digits)}%`;
}

export function num(x: number, digits = 1): string {
  return Number.isInteger(x) ? String(x) : x.toFixed(digits);
}

export function signed(x: number, digits = 1): string {
  const s = Math.abs(x).toFixed(digits);
  return (x > 0 ? "+" : x < 0 ? "−" : "") + s;
}

export function plural(n: number, one: string, many?: string): string {
  return `${n} ${n === 1 ? one : many ?? one + "s"}`;
}

export function cap(s: string): string {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

export function statText(s: { value: number; lo?: number; hi?: number; unit: string; n: number }): string {
  const fmt = (v: number) => (s.unit === "rate" || s.unit === "fraction" ? pct(v) : s.unit === "points" ? num(v) : num(v, 2));
  const core = fmt(s.value);
  return s.lo != null && s.hi != null ? `${core} (${fmt(s.lo)} to ${fmt(s.hi)})` : core;
}
