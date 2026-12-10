import { Fragment, type ReactNode } from "react";
import { enc, useApi } from "../lib/api";

type WriteupData = {
  markdown: string;
  meta: { model?: string; written?: string; bad_steps?: number[]; bad_tags?: string[]; tags?: string[] };
};

/** "[step 23]" and "[steps 51-116]" become buttons that jump to that harness step. */
function withSteps(text: string, onStep: (i: number) => void): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /\[steps? ([\d,\s\-–and]+)\]|\*\*([^*]+)\*\*/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    out.push(text.slice(last, m.index));
    if (m[2]) {
      out.push(<b key={m.index}>{m[2]}</b>);
    } else {
      const nums: string[] = m[1].match(/\d+/g) ?? [];
      out.push(
        <span key={m.index}>
          [{m[1].split(/(\d+)/).map((part, k) =>
            /^\d+$/.test(part) && nums.includes(part)
              ? <a key={k} href="#" onClick={(e) => { e.preventDefault(); onStep(parseInt(part, 10)); }}>{k === 1 ? `step ${part}` : part}</a>
              : <Fragment key={k}>{part}</Fragment>)}]
        </span>,
      );
    }
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

/** The SubQ write-up of this run, if one exists (explorer/writeups.py). */
export function WriteupPanel({ sid, caseId, arm, onStep }: { sid: string; caseId: string; arm: string; onStep: (i: number) => void }) {
  const res = useApi<WriteupData>(`writeup/${enc(sid)}/${enc(caseId)}/${enc(arm)}`);
  if (res.state === "loading") return null;
  if (res.state === "error") {
    return <div className="muted small" style={{ marginBottom: 10 }}>No write-up of this run yet (explorer/writeups.py writes them as runs finish).</div>;
  }
  const { markdown, meta } = res.data;
  const lines = markdown.replace(/<!--[\s\S]*?-->/g, "").split("\n");
  const blocks: ReactNode[] = [];
  let items: ReactNode[] = [];
  const flush = () => {
    if (items.length) blocks.push(<ul key={`u${blocks.length}`} style={{ margin: "2px 0 6px", paddingLeft: 18 }}>{items}</ul>);
    items = [];
  };
  lines.forEach((line, i) => {
    const t = line.trim();
    if (!t) return flush();
    if (t.startsWith("#")) {
      flush();
      blocks.push(<h4 key={i} style={{ margin: "10px 0 2px" }}>{t.replace(/^#+\s*/, "")}</h4>);
    } else if (/^[-*]\s/.test(t)) {
      items.push(<li key={i}>{withSteps(t.slice(2), onStep)}</li>);
    } else {
      flush();
      blocks.push(<p key={i} style={{ margin: "2px 0 6px" }}>{withSteps(t, onStep)}</p>);
    }
  });
  flush();
  const bad = (meta.bad_steps?.length ?? 0) + (meta.bad_tags?.length ?? 0);
  return (
    <details className="panel" open style={{ marginBottom: 10 }}>
      <summary className="ph" style={{ cursor: "pointer" }}>
        <h3 style={{ display: "inline" }}>WRITE-UP</h3>
        <span className="muted small" style={{ marginLeft: 8 }}>
          by {meta.model ?? "SubQ"} from a code-built digest{meta.written ? `, ${meta.written}` : ""}. The prose is a model's: check the cited steps.
          {bad > 0 && <b style={{ color: "var(--bad, #c33)" }}> It cites {meta.bad_steps?.length ? `steps that do not exist (${meta.bad_steps.join(", ")})` : ""}{meta.bad_tags?.length ? ` unknown tags (${meta.bad_tags.join(", ")})` : ""}.</b>}
        </span>
      </summary>
      <div className="pb">{blocks}</div>
    </details>
  );
}
