import type { WorldData, WorldMap as WM, WorldState } from "../types";

const TILE: Record<string, string> = {
  "#": "var(--tile-wall)",
  ".": "var(--tile-floor)",
  G: "var(--tile-grass)",
  W: "var(--tile-water)",
  D: "var(--tile-door)",
};

const KIND_COLOR: Record<string, string> = { trainer: "var(--wrong)", flavour: "var(--arm-teacher)", person: "var(--arm-teacher)" };

export function WorldMapView({ world, st, trail, full }: { world: WorldData; st: WorldState; trail: [number, number][][]; full: [number, number][][] }) {
  const map: WM | undefined = world.maps[st.map];
  if (!map)
    return <div className="note warn">The map <code>{st.map}</code> is not in this world's data (not recorded).</div>;
  const T = Math.max(8, Math.min(18, Math.floor(560 / map.width)));
  const w = map.width * T, h = map.height * T;
  const c = (v: number) => v * T + T / 2;
  const roles = Array.from(new Set(map.objects.map((o) => o.kind)));
  const conn = world.connections.filter((x) => x.from === st.map);
  const pts = (arr: [number, number][]) => arr.map(([x, y]) => `${c(x)},${c(y)}`).join(" ");
  return (
    <div>
      <div className="mapwrap">
        <svg width={w + 200} height={h + 36} viewBox={`-100 -18 ${w + 200} ${h + 36}`} role="img" aria-label={`Map of ${map.name}. The player is at ${st.x}, ${st.y}.`}>
          {map.terrain.map((row, y) =>
            Array.from(row).map((ch, x) => <rect key={`${x},${y}`} x={x * T} y={y * T} width={T} height={T} fill={TILE[ch] ?? "var(--tile-other)"} stroke={ch === "#" ? "none" : "rgba(0,0,0,0.06)"} strokeWidth={0.5} />),
          )}
          {map.warps.map((wp, i) => (
            <g key={`w${i}`}>
              <title>{`Door to ${world.maps[wp.to]?.name ?? wp.to}`}</title>
              <rect x={wp.x * T + 1} y={wp.y * T + 1} width={T - 2} height={T - 2} fill="var(--tile-door)" stroke="var(--ink)" strokeWidth={1.2} />
            </g>
          ))}
          {map.signs.map((s, i) => (
            <g key={`s${i}`}>
              <title>{s.text ? `Sign: ${s.text}` : "Sign"}</title>
              <rect x={s.x * T + T * 0.25} y={s.y * T + T * 0.2} width={T * 0.5} height={T * 0.45} fill="var(--surface)" stroke="var(--ink)" strokeWidth={1} />
              <line x1={c(s.x)} x2={c(s.x)} y1={s.y * T + T * 0.65} y2={s.y * T + T * 0.9} stroke="var(--ink)" strokeWidth={1.2} />
            </g>
          ))}
          {map.objects.map((o, i) => (
            <g key={`o${i}`}>
              <title>{`${o.kind}${o.name ? ": " + o.name : ""}`}</title>
              <circle cx={c(o.x)} cy={c(o.y)} r={T * 0.33} fill={KIND_COLOR[o.kind] ?? "var(--arm-teacher)"} stroke="var(--surface)" strokeWidth={1.2} />
            </g>
          ))}
          {full.map((seg, i) => <polyline key={`f${i}`} points={pts(seg)} fill="none" stroke="var(--accent)" strokeWidth={1.4} opacity={0.25} strokeLinejoin="round" />)}
          {trail.map((seg, i) => <polyline key={`t${i}`} points={pts(seg)} fill="none" stroke="var(--accent)" strokeWidth={2} opacity={0.6} strokeDasharray="1 3" strokeLinecap="round" />)}
          {st.path.length > 1 && <polyline points={pts(st.path)} fill="none" stroke="var(--accent)" strokeWidth={Math.max(2.5, T * 0.28)} strokeLinecap="round" strokeLinejoin="round" />}
          <g>
            <title>{`Player at (${st.x}, ${st.y})${st.facing ? ", facing " + st.facing : ""}`}</title>
            <circle cx={c(st.x)} cy={c(st.y)} r={T * 0.62} fill="var(--surface)" stroke="var(--accent)" strokeWidth={2.4} />
            <circle cx={c(st.x)} cy={c(st.y)} r={T * 0.28} fill="var(--accent)" />
          </g>
          {conn.map((x, i) => {
            const to = world.maps[x.to]?.name ?? x.to;
            const t = `${to}`;
            const pos = x.direction === "left" ? { x: -4, y: h / 2, a: "end" } : x.direction === "right" ? { x: w + 4, y: h / 2, a: "start" } : x.direction === "up" ? { x: w / 2, y: -5, a: "middle" } : { x: w / 2, y: h + 12, a: "middle" };
            return <text key={i} x={pos.x} y={pos.y} textAnchor={pos.a as "start"} fontSize={10} fill="var(--muted)">{x.direction === "left" ? "← " : x.direction === "right" ? "" : ""}{t}{x.direction === "right" ? " →" : ""}</text>;
          })}
        </svg>
      </div>
      <div className="maplegend">
        <span><i style={{ background: "var(--tile-wall)" }} /> wall</span>
        <span><i style={{ background: "var(--tile-floor)" }} /> floor</span>
        <span><i style={{ background: "var(--tile-grass)" }} /> grass (wild battles)</span>
        <span><i style={{ background: "var(--tile-door)", borderColor: "var(--ink)" }} /> door</span>
        {map.signs.length > 0 && <span>▭ sign</span>}
        {roles.map((r) => <span key={r}><i style={{ background: KIND_COLOR[r] ?? "var(--arm-teacher)", borderRadius: "50%" }} /> {r}</span>)}
        <span><svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="var(--accent)" strokeWidth="3" strokeLinecap="round" /></svg> walked this step</span>
        <span><svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="var(--accent)" strokeWidth="2" strokeDasharray="1 3" strokeLinecap="round" /></svg> recent steps</span>
      </div>
    </div>
  );
}
