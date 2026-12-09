import type { Overview } from "../types";
import { paths, useApi } from "../lib/api";
import { href } from "../lib/router";
import { Await, Crumbs } from "../components/common";

const titles: Record<string, { title: string; group: string; blurb: string }> = {
  evals: { title: "Evals", group: "eval", blurb: "Each eval asks one question of every arm on the same cases." },
  datasets: { title: "Datasets", group: "dataset", blurb: "The training data: what each row is, who labelled it, and whether the labels are sound." },
  audits: { title: "Audits", group: "audit", blurb: "Checks on the references (solver, labels) themselves." },
};

export function SourceList({ group }: { group: string }) {
  const res = useApi<Overview>(paths.overview());
  const t = titles[group];
  return (
    <>
      <Crumbs items={[{ label: "Home", href: href.home() }, { label: t.title }]} />
      <h1>{t.title}</h1>
      <p className="muted">{t.blurb}</p>
      <Await res={res}>
        {(o) => {
          const items = o.sources.filter((s) => s.group === t.group);
          return (
            <div className="mini-list" style={{ marginTop: 14 }}>
              {items.length === 0 && <div className="stateview">Nothing here yet.</div>}
              {items.map((s) => (
                <div className="mini" key={s.id}>
                  <h3>
                    <a href={href.source(s.id)}>{s.title}</a>
                  </h3>
                  <p>{s.question}</p>
                  <p className="muted small">
                    {s.n_cases.toLocaleString()} cases · arms: {s.arms.map((a) => a.label).join(", ")}
                  </p>
                </div>
              ))}
            </div>
          );
        }}
      </Await>
    </>
  );
}
