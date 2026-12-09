import type { BattleState, Mon } from "../types";

function hpColor(f: number): string {
  return f > 0.5 ? "var(--hp-hi)" : f > 0.2 ? "var(--hp-mid)" : "var(--hp-lo)";
}

function MonRow({ m, active, hideExact }: { m: Mon; active: boolean; hideExact?: boolean }) {
  const f = m.hp / Math.max(1, m.max_hp);
  return (
    <div className={`mon ${m.hp === 0 ? "faint" : ""}`} aria-current={active ? "true" : undefined}>
      <span className="mk" title={active ? "On the field" : "On the bench"}>{active ? "▶" : ""}</span>
      <div>
        <div className="nm">
          <b>{m.species}</b>
          <span className="muted small">Lv{m.level}</span>
          {m.status && m.status !== "OK" && <span className="chip wrong">{m.status}</span>}
          {m.hp === 0 && <span className="chip unknown">fainted</span>}
        </div>
        <div className="hpbar" role="img" aria-label={`${Math.round(f * 100)}% HP`}><i style={{ width: `${f * 100}%`, background: hpColor(f) }} /></div>
        <div className="hpnum">
          {m.hp}/{m.max_hp} HP ({Math.round(f * 100)}%)
          {hideExact && <span className="muted"> · the player sees only the bar</span>}
        </div>
        {active && m.moves.length > 0 && (
          <div className="moves">
            {m.moves.map((mv, i) => (
              <span key={i}>{i + 1}. {mv.name} <em>{mv.pp != null ? `${mv.pp}${mv.max_pp ? "/" + mv.max_pp : ""} PP` : ""}{mv.power ? ` · pow ${mv.power}` : ""}</em></span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export function BattlePanel({ st }: { st: BattleState }) {
  return (
    <div>
      <div className="battle-grid">
        <div className="teamcol">
          <h4>Your team</h4>
          {st.player.party.map((m, i) => <MonRow key={i} m={m} active={i === st.player.active} />)}
        </div>
        <div className="teamcol">
          <h4>Foe's team</h4>
          {st.enemy.party.map((m, i) => <MonRow key={i} m={m} active={i === st.enemy.active} hideExact />)}
        </div>
      </div>
      <div className="bag">
        <span className="muted">Bag:</span>
        {st.bag.length === 0 && <span className="muted">empty</span>}
        {st.bag.map((it) => <span className="chip" key={it.name}>{it.name} ×{it.count}</span>)}
        <span className="muted" style={{ marginLeft: "auto" }}>turn {st.turn}</span>
      </div>
      {st.log.length > 0 && (
        <div className="log" aria-label="Battle text since the previous step">
          {st.log.map((l, i) => <div key={i}>{l}</div>)}
        </div>
      )}
      {st.outcome && <div className="note good" style={{ marginTop: 8 }}>Battle outcome: <b>{st.outcome}</b></div>}
    </div>
  );
}
