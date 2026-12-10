import { useEffect, useMemo, useRef, useState } from "react";
import type { WorldData, WorldMap as WM, WorldState } from "../types";
import type { CheckItem } from "../lib/checklist";

const TILE: Record<string, string> = {
  "#": "var(--tile-wall)",
  ".": "var(--tile-floor)",
  G: "var(--tile-grass)",
  W: "var(--tile-water)",
  D: "var(--tile-door)",
};

// The generator's quest role of a person. A player cannot see it; the colour is for the auditor.
const ROLE_COLOR: Record<string, string> = {
  leader: "var(--wrong)",
  gate: "var(--wrong)",
  giver: "var(--best)",
  receiver: "var(--best)",
  nurse: "var(--ok)",
  flavour: "var(--arm-teacher)",
};

const T = 20; // map pixels per tile
const PAD_X = 110; // room left and right of the map for the names of the neighbouring maps
const PAD_Y = 34;
const FACING: Record<string, [number, number]> = { up: [0, -1], down: [0, 1], left: [-1, 0], right: [1, 0] };

export interface MapPaths {
  past: [number, number][][];     // earlier steps on this map
  recent: [number, number][][];   // the last few of those
  future: [number, number][][];   // later steps of the same run on this map
}

interface View { k: number; cx: number; cy: number }

function checkKind(what: string): "person" | "sign" | "door" | "area" | "other" {
  if (what.startsWith("person")) return "person";
  if (what.startsWith("sign")) return "sign";
  if (what.startsWith("door")) return "door";
  if (what.startsWith("unseen")) return "area";
  return "other";
}

export function WorldMapView({ world, st, paths, checklist, checklistFrom, target }: { world: WorldData; st: WorldState; paths: MapPaths; checklist: CheckItem[]; checklistFrom: number | null; target: string | null }) {
  const map: WM | undefined = world.maps[st.map];
  const wrap = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [view, setView] = useState<View | null>(null);
  const drag = useRef<{ x: number; y: number; cx: number; cy: number; moved: boolean } | null>(null);
  const [box, setBox] = useState({ w: 640, h: 500 });

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setBox({ w: Math.max(260, el.clientWidth), h: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const mw = map ? map.width * T : 0, mh = map ? map.height * T : 0;
  // zoom level 1 = the whole map (plus the label margin) fits in the box
  const fit = Math.min(box.w / (mw + 2 * PAD_X), box.h / (mh + 2 * PAD_Y));
  const px = st.x * T + T / 2, py = st.y * T + T / 2;
  const v: View = view && view.k > 1 ? view : { k: 1, cx: mw / 2, cy: mh / 2 };
  const scale = fit * v.k;
  const vw = box.w / scale, vh = box.h / scale;

  // a new map or a new step: when zoomed in, keep the player in view
  useEffect(() => {
    setView((cur) => (cur && cur.k > 1 ? { ...cur, cx: px, cy: py } : cur));
  }, [st.map, st.x, st.y, px, py]);
  useEffect(() => setView(null), [st.map]);

  // ctrl/cmd + wheel (or a pinch) zooms; a plain wheel scrolls the page
  const viewRef = useRef(v);
  viewRef.current = v;
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const on = (e: WheelEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      e.preventDefault();
      const cur = viewRef.current;
      const k = Math.max(1, Math.min(8, cur.k * Math.exp(-e.deltaY * 0.01)));
      setView(k === 1 ? null : { k, cx: cur.cx, cy: cur.cy });
    };
    el.addEventListener("wheel", on, { passive: false });
    return () => el.removeEventListener("wheel", on);
  }, []);

  const byXY = useMemo(() => {
    const m = new Map<string, CheckItem>();
    checklist.forEach((c) => c.x != null && c.y != null && m.set(`${c.x},${c.y}`, c));
    return m;
  }, [checklist]);

  if (!map) return <div className="note warn">The map <code>{st.map}</code> is not in this world's data (not recorded).</div>;

  const c = (n: number) => n * T + T / 2;
  const pts = (arr: [number, number][]) => arr.map(([x, y]) => `${c(x)},${c(y)}`).join(" ");
  const conn = world.connections.filter((x) => x.from === st.map);
  const people = map.objects;
  const roles = Array.from(new Set(people.map((o) => o.role ?? o.kind)));
  const tgt = target ? checklist.find((i) => i.label === target) : undefined;
  const set = (k: number) => setView(k <= 1 ? null : { k, cx: v.cx, cy: v.cy });
  const objAt = (x: number, y: number) => people.find((o) => o.x === x && o.y === y);
  const dir = FACING[st.facing ?? ""] ?? null;
  const labelBox = (x: number, y: number, text: string, strong: boolean, anchor: "start" | "middle" = "middle") => (
    <text x={x} y={y} textAnchor={anchor} fontSize={strong ? 13 : 11.5} fontWeight={strong ? 800 : 700} fill="var(--ink)" stroke="var(--surface)" strokeWidth={3.2} paintOrder="stroke" style={{ pointerEvents: "none" }}>{text}</text>
  );

  const onDown = (e: React.PointerEvent) => {
    drag.current = { x: e.clientX, y: e.clientY, cx: v.cx, cy: v.cy, moved: false };
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
  };
  const onMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const dx = (e.clientX - d.x) / scale, dy = (e.clientY - d.y) / scale;
    if (Math.abs(dx) + Math.abs(dy) > 2) d.moved = true;
    if (v.k > 1) setView({ k: v.k, cx: d.cx - dx, cy: d.cy - dy });
  };
  const onUp = () => { drag.current = null; };

  return (
    <div>
      <div className="mapbar">
        <span className="muted small">Zoom</span>
        <button className="btn sm" onClick={() => set(Math.max(1, v.k / 1.5))} aria-label="Zoom out" disabled={v.k <= 1}>−</button>
        <button className="btn sm" onClick={() => set(Math.min(8, v.k * 1.5))} aria-label="Zoom in">+</button>
        <button className="btn sm" onClick={() => setView(null)} disabled={v.k <= 1}>Whole map</button>
        <button className="btn sm" onClick={() => setView({ k: Math.max(2.4, v.k), cx: px, cy: py })}>Follow the player</button>
        <span className="muted small">{map.width}×{map.height} tiles{map.kind ? `, ${map.kind}` : ""} · drag to pan when zoomed · ⌘/Ctrl + wheel zooms</span>
      </div>
      <div className="mapwrap" ref={wrap} style={{ height: 500, overflow: "hidden", cursor: v.k > 1 ? "grab" : "default", touchAction: "none" }}>
        <svg width="100%" height="100%" viewBox={`${v.cx - vw / 2} ${v.cy - vh / 2} ${vw} ${vh}`} role="img"
          aria-label={`Map of ${map.name}. The player is at ${st.x}, ${st.y}${st.facing ? ", facing " + st.facing : ""}.`}
          onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp}>
          {map.terrain.map((row, y) =>
            Array.from(row).map((ch, x) => <rect key={`${x},${y}`} x={x * T} y={y * T} width={T} height={T} fill={TILE[ch] ?? "var(--tile-other)"} stroke={ch === "#" ? "none" : "rgba(0,0,0,0.07)"} strokeWidth={0.5} />),
          )}
          <rect x={0} y={0} width={mw} height={mh} fill="none" stroke="var(--line-strong)" strokeWidth={1.2} />

          {paths.future.map((seg, i) => <polyline key={`u${i}`} points={pts(seg)} fill="none" stroke="var(--muted)" strokeWidth={2} opacity={0.3} strokeLinejoin="round" strokeDasharray="1 4" strokeLinecap="round" />)}
          {paths.past.map((seg, i) => <polyline key={`f${i}`} points={pts(seg)} fill="none" stroke="var(--accent)" strokeWidth={2.2} opacity={0.3} strokeLinejoin="round" />)}
          {paths.recent.map((seg, i) => <polyline key={`t${i}`} points={pts(seg)} fill="none" stroke="var(--accent)" strokeWidth={2.6} opacity={0.65} strokeDasharray="1 4" strokeLinecap="round" />)}

          {map.warps.map((wp, i) => {
            const dest = world.maps[wp.to]?.name ?? wp.to;
            const item = byXY.get(`${wp.x},${wp.y}`);
            return (
              <g key={`w${i}`}>
                <title>{`${item ? item.label + ": " : ""}door to ${dest}`}</title>
                <rect x={wp.x * T + 2} y={wp.y * T + 2} width={T - 4} height={T - 4} fill="var(--tile-door)" stroke="var(--ink)" strokeWidth={1.4} />
                <path d={`M${wp.x * T + 6} ${wp.y * T + T - 6} h${T - 12} v-${T - 14}`} fill="none" stroke="var(--ink)" strokeWidth={1} opacity={0.5} />
                {(v.k >= 2 || (item && (item.label === target || item.label === hover))) && (
                  <text x={c(wp.x)} y={wp.y * T + T + 11} textAnchor="middle" fontSize={9.5} fontWeight={600} fill="var(--ink)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke" style={{ pointerEvents: "none" }}>→ {dest}</text>
                )}
              </g>
            );
          })}
          {map.signs.map((s, i) => (
            <g key={`s${i}`}>
              <title>{`${byXY.get(`${s.x},${s.y}`)?.label ?? "sign"}: ${s.text ?? ""}`}</title>
              <rect x={s.x * T + T * 0.2} y={s.y * T + T * 0.15} width={T * 0.6} height={T * 0.45} fill="var(--surface)" stroke="var(--ink)" strokeWidth={1.2} />
              <line x1={c(s.x)} x2={c(s.x)} y1={s.y * T + T * 0.6} y2={s.y * T + T * 0.88} stroke="var(--ink)" strokeWidth={1.6} />
            </g>
          ))}
          {people.map((o, i) => {
            const col = ROLE_COLOR[o.role ?? ""] ?? ROLE_COLOR.flavour;
            const lines = [`${byXY.get(`${o.x},${o.y}`)?.label ?? o.label ?? "person"}: ${o.name ?? "?"}${o.role ? ` (${o.role}, generator's role, not shown to the player)` : ""}`];
            if (o.says) lines.push(`says: ${o.says}`);
            if (o.gives) lines.push(`gives: ${o.gives}`);
            if (o.asks) lines.push(`asks for: ${o.asks}`);
            if (o.blocks) lines.push(`blocks tile (${o.blocks[0]}, ${o.blocks[1]})`);
            return (
              <g key={`o${i}`}>
                <title>{lines.join("\n")}</title>
                <circle cx={c(o.x)} cy={c(o.y)} r={T * 0.38} fill={col} stroke="var(--surface)" strokeWidth={1.6} />
                {o.kind === "trainer" && <path d={`M${c(o.x) - 4} ${c(o.y) - 1} h8 M${c(o.x)} ${c(o.y) - 5} v8`} stroke="var(--surface)" strokeWidth={1.6} />}
              </g>
            );
          })}

          {/* the checklist, labelled the way the prompt names it */}
          {checklist.map((it) => {
            if (it.x == null || it.y == null) return null;
            const kind = checkKind(it.what);
            const isT = it.label === target, isH = it.label === hover;
            const lx = c(it.x), ly = it.y * T - 4;
            return (
              <g key={it.label} onMouseEnter={() => setHover(it.label)} onMouseLeave={() => setHover(null)}>
                {kind === "area" && (
                  <g>
                    <title>{`${it.label}: ${it.what}, ${it.tiles ?? "?"} tiles away, nearest unseen tile (${it.x}, ${it.y})`}</title>
                    <path d={`M${lx} ${c(it.y) - 8} l8 8 l-8 8 l-8 -8 z`} fill="var(--surface)" stroke="var(--ink)" strokeWidth={1.6} strokeDasharray="2 2" />
                  </g>
                )}
                {(isT || isH) && <circle cx={lx} cy={c(it.y)} r={T * 0.95} fill="none" stroke={isT ? "var(--accent)" : "var(--ink-2)"} strokeWidth={isT ? 3 : 2} strokeDasharray={isT ? undefined : "3 2"} />}
                {labelBox(lx, ly, it.label, isT || isH)}
              </g>
            );
          })}
          {/* unlabelled people: the model had no label for them (not seen yet, or already done) */}
          {people.filter((o) => !byXY.has(`${o.x},${o.y}`) && o.label).map((o, i) => (
            <text key={`ol${i}`} x={c(o.x)} y={o.y * T - 4} textAnchor="middle" fontSize={10} fontWeight={600} fill="var(--muted)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke" style={{ pointerEvents: "none" }}>{o.label}</text>
          ))}

          {st.path.length > 1 && <polyline points={pts(st.path)} fill="none" stroke="var(--accent)" strokeWidth={5} strokeLinecap="round" strokeLinejoin="round" />}
          {st.path.length > 1 && (
            <g>
              <title>{`This step started here, at (${st.path[0][0]}, ${st.path[0][1]}), the position in the prompt`}</title>
              <circle cx={c(st.path[0][0])} cy={c(st.path[0][1])} r={5} fill="var(--surface)" stroke="var(--accent)" strokeWidth={2.4} />
            </g>
          )}
          <g>
            <title>{`Player at (${st.x}, ${st.y})${st.facing ? ", facing " + st.facing : ""}`}</title>
            <circle cx={px} cy={py} r={T * 0.6} fill="var(--surface)" stroke="var(--accent)" strokeWidth={2.6} />
            <circle cx={px} cy={py} r={T * 0.26} fill="var(--accent)" />
            {dir && <path d={`M${px + dir[0] * T * 0.95 - dir[1] * 5} ${py + dir[1] * T * 0.95 - dir[0] * 5} L${px + dir[0] * T * 1.45} ${py + dir[1] * T * 1.45} L${px + dir[0] * T * 0.95 + dir[1] * 5} ${py + dir[1] * T * 0.95 + dir[0] * 5} z`} fill="var(--accent)" />}
          </g>

          {conn.map((x, i) => {
            const to = world.maps[x.to]?.name ?? x.to;
            const pos = x.direction === "left" ? { x: -6, y: mh / 2, a: "end" } : x.direction === "right" ? { x: mw + 6, y: mh / 2, a: "start" } : x.direction === "up" ? { x: mw / 2, y: -8, a: "middle" } : { x: mw / 2, y: mh + 18, a: "middle" };
            return <text key={i} x={pos.x} y={pos.y} textAnchor={pos.a as "start"} fontSize={12} fill="var(--muted)">{x.direction === "left" ? "← " : x.direction === "up" ? "↑ " : x.direction === "down" ? "↓ " : ""}{to}{x.direction === "right" ? " →" : ""}</text>;
          })}
        </svg>
      </div>

      <div className="maplegend">
        <span><i style={{ background: "var(--tile-wall)" }} /> wall</span>
        <span><i style={{ background: "var(--tile-floor)" }} /> floor</span>
        <span><i style={{ background: "var(--tile-grass)" }} /> grass (wild battles)</span>
        <span><i style={{ background: "var(--tile-door)", borderColor: "var(--ink)" }} /> door</span>
        {map.signs.length > 0 && <span>▭ sign</span>}
        {roles.map((r) => <span key={r}><i style={{ background: ROLE_COLOR[r] ?? ROLE_COLOR.flavour, borderRadius: "50%" }} /> {r}</span>)}
        <span><svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="var(--accent)" strokeWidth="4" strokeLinecap="round" /></svg> walked this step (○ = where it started)</span>
        <span><svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="var(--accent)" strokeWidth="2" strokeDasharray="1 4" strokeLinecap="round" /></svg> last few steps</span>
        <span><svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="var(--accent)" strokeWidth="2" opacity="0.3" /></svg> earlier</span>
        <span><svg width="22" height="8"><line x1="0" x2="22" y1="4" y2="4" stroke="var(--muted)" strokeWidth="2" opacity="0.5" strokeDasharray="1 4" strokeLinecap="round" /></svg> later in this run</span>
        <span>◇ unseen area the model could target</span>
      </div>
      <p className="muted small" style={{ margin: "4px 0 0" }}>
        The whole map is drawn, including parts the player has not seen yet. Person colours are the generator's quest roles, which a player cannot see. Labels are the ones the prompt names
        {checklistFrom != null ? <> (the CHECKLIST at step {checklistFrom})</> : <>; none could be read for this map at this step</>}.
      </p>

      {checklist.length > 0 && (
        <table className="checktable">
          <thead><tr><th>Label</th><th>What</th><th>Where</th><th>Detail</th></tr></thead>
          <tbody>
            {checklist.map((it) => {
              const o = it.x != null && it.y != null ? objAt(it.x, it.y) : undefined;
              const warp = it.x != null && it.y != null ? map.warps.find((w) => w.x === it.x && w.y === it.y) : undefined;
              const sign = it.x != null && it.y != null ? map.signs.find((s) => s.x === it.x && s.y === it.y) : undefined;
              const detail = o ? `${o.name ?? "?"}${o.role ? ` (${o.role})` : ""}${o.says ? `: “${o.says}”` : ""}` : warp ? `leads to ${world.maps[warp.to]?.name ?? warp.to}` : sign?.text ? `“${sign.text}”` : "";
              return (
                <tr key={it.label} className={`${it.label === target ? "tgt" : ""} ${it.label === hover ? "hov" : ""}`} onMouseEnter={() => setHover(it.label)} onMouseLeave={() => setHover(null)}>
                  <td><b>{it.label}</b>{it.label === target && <span className="chip accent" style={{ marginLeft: 6 }}>target</span>}</td>
                  <td>{it.what}{it.tiles != null ? `, ${it.tiles} tiles` : ""}</td>
                  <td>{it.x != null ? `(${it.x}, ${it.y})` : <span className="muted">no position</span>}</td>
                  <td className="muted small">{it.note}{it.note && detail ? " · " : ""}{detail}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      {target && !tgt && <p className="muted small">The target <b>{target}</b> is not on the checklist read for this map (it was on the map the step started from).</p>}
    </div>
  );
}
