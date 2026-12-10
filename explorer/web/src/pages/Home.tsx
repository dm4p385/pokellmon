import { useEffect, useState } from "react";
import type { ArmSummary, Overview, SourcePage, SourceSummary } from "../types";
import { apiGet, paths, useApi } from "../lib/api";
import { armColor } from "../lib/arms";
import { href } from "../lib/router";
import { Await, Term } from "../components/common";
import { IntervalBar, StatText } from "../components/Interval";
import { Pipeline } from "../components/Pipeline";

export function Home() {
  const res = useApi<Overview>(paths.overview());
  return <Await res={res}>{(o) => <HomeBody o={o} />}</Await>;
}

interface Featured {
  sid: string;
  case_id: string;
  arm: string;
  step: number;
  why: string;
}

/** The case behind "Watch one case". Rule (shown on the page): take the first eval, in the order of the overview, that has
 *  a model arm and a reference arm. Among its cases where the reference arm passed and the model arm failed with at
 *  least one bad step, take the one where the model arm has the fewest steps (the shortest replay), lowest case id on
 *  a tie. Open it at the model arm's first bad step. Everything comes from the source page JSON, nothing is typed in. */
function useFeatured(o: Overview): Featured | null {
  const [f, setF] = useState<Featured | null>(o.featured ?? null);
  useEffect(() => {
    if (o.featured) return;
    let live = true;
    (async () => {
      for (const s of o.sources.filter((x) => x.group === "eval" && x.n_cases > 0)) {
        const model = s.arms.find((a) => a.role === "model");
        const ref = s.arms.find((a) => a.role === "reference");
        if (!model || !ref) continue;
        try {
          const page = await apiGet<SourcePage>(paths.source(s.id));
          const hits = page.cases.filter((c) => {
            const a = c.per_arm[model.id], r = c.per_arm[ref.id];
            return a && r && r.ok === true && a.ok === false && a.bad_steps > 0 && a.first_bad_step != null && a.steps > 0;
          });
          hits.sort((x, y) => x.per_arm[model.id].steps - y.per_arm[model.id].steps || (x.case_id < y.case_id ? -1 : 1));
          const hit = hits[0];
          if (hit && live) {
            const a = hit.per_arm[model.id];
            setF({
              sid: s.id, case_id: hit.case_id, arm: model.id, step: a.first_bad_step ?? 0,
              why: `Chosen by a fixed rule: in “${s.title}”, of the ${hits.length} cases where ${ref.label} passed and ${model.label} failed with a bad step, the one with the fewest steps (${a.steps}). It opens at ${model.label}'s first bad step.`,
            });
            return;
          }
        } catch {
          /* try the next source */
        }
      }
    })();
    return () => {
      live = false;
    };
  }, [o]);
  return f;
}

function HomeBody({ o }: { o: Overview }) {
  const featured = useFeatured(o);
  const evals = o.sources.filter((s) => s.group === "eval");
  const datasets = o.sources.filter((s) => s.group === "dataset");
  const audits = o.sources.filter((s) => s.group === "audit");
  return (
    <>
      <section className="hero">
        <div>
          <h1>Can a small model play a Pokémon-style game, and how do we know?</h1>
          {o.project.blurb.map((t, i) => (
            <p key={i}>{t}</p>
          ))}
          <div className="cta">
            {featured ? (
              <a className="btn primary" href={href.replay(featured.sid, featured.case_id, featured.arm, featured.step)}>
                Watch one case
              </a>
            ) : (
              <span className="muted small">Looking for a case to watch…</span>
            )}
            <a className="btn" href={href.list("evals")}>See all evals</a>
          </div>
          {featured && <p className="muted small" style={{ marginTop: 8 }}>{featured.why}</p>}
        </div>
        <Pipeline />
      </section>

      <div className="section-title">
        <h2>Evals</h2>
        <p>Each eval is one question, asked of every arm on the same cases. Dot = result, bar = 95% interval.</p>
      </div>
      <div className="evals">
        {evals.map((s) => (
          <EvalCard key={s.id} s={s} />
        ))}
      </div>

      <div className="section-title">
        <h2>Datasets</h2>
        <p>The training data, and how it was made.</p>
      </div>
      <div className="mini-list">
        {datasets.map((s) => (
          <Mini key={s.id} s={s} />
        ))}
      </div>

      <div className="section-title">
        <h2>Audits</h2>
        <p>Checks on the references themselves: is the <Term k="solver" /> right?</p>
      </div>
      <div className="mini-list">
        {audits.map((s) => (
          <Mini key={s.id} s={s} />
        ))}
        {audits.length === 0 && <p className="muted small">No audit source is served by this build of the backend yet (the solver audit comes with the battle sources).</p>}
      </div>
    </>
  );
}

function Mini({ s }: { s: SourceSummary }) {
  return (
    <div className="mini">
      <h3>
        <a href={href.source(s.id)}>{s.title}</a>
      </h3>
      <p>{s.question}</p>
      <p className="muted small">{s.n_cases.toLocaleString()} cases{s.public ? "" : " · private (not exported)"}</p>
    </div>
  );
}

function EvalCard({ s }: { s: SourceSummary }) {
  const scored = s.arms.filter((a): a is ArmSummary & { score: NonNullable<ArmSummary["score"]> } => !!a.score);
  const rates = scored.filter((a) => a.score.unit === "rate" || a.score.unit === "fraction");
  // Sources scored in another unit (e.g. E6: mean new checkpoints) get their own 0..max axis.
  const bar = rates.length > 0 ? rates : scored;
  const isRate = rates.length > 0;
  const max = isRate ? 1 : Math.max(1, Math.ceil(Math.max(...bar.map((a) => a.score.hi ?? a.score.value))));
  const tick = (f: number) => (isRate ? `${Math.round(f * 100)}%` : `${+(f * max).toFixed(1)}`);
  return (
    <div className="eval-card">
      <div className="l">
        <h3>
          <a href={href.source(s.id)}>{s.title}</a>
        </h3>
        <p className="q">{s.question}</p>
        <div className="meta">{s.n_cases.toLocaleString()} cases{s.public ? "" : " · private"}</div>
      </div>
      <div className="r">
        {bar.length === 0 && <div className="muted small">No headline score recorded.</div>}
        {bar.length > 0 && (
          <>
            {bar.map((a) => (
              <div className="ivrow" key={a.id}>
                <div className="name" title={a.gloss}>
                  <i className="sw" style={{ background: armColor(a.id, a.role) }} />
                  {a.label}
                </div>
                <IntervalBar stat={a.score} color={armColor(a.id, a.role)} max={max} />
                <div className="val">
                  <StatText stat={a.score} title={`${a.label}, ${s.title}`} /> <span className="muted">n={a.score.n}</span>
                </div>
              </div>
            ))}
            <div className="ivaxis">
              <span />
              <span style={{ display: "flex", justifyContent: "space-between" }}>
                <span>{tick(0)}</span>
                <span>{tick(0.5)}</span>
                <span>{tick(1)}{isRate ? "" : ` (${bar[0]?.score.unit})`}</span>
              </span>
              <span />
            </div>
          </>
        )}
      </div>
    </div>
  );
}
