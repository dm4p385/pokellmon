import { useState } from "react";

export interface Section {
  title: string;
  body: string;
}

export function splitPrompt(text: string): Section[] {
  const parts = text.split(/^== (.+?) ==$/m);
  const out: Section[] = [];
  if (parts[0].trim()) out.push({ title: "Instructions", body: parts[0].trim() });
  for (let i = 1; i < parts.length; i += 2) out.push({ title: parts[i], body: (parts[i + 1] ?? "").trim() });
  return out;
}

const OPEN = new Set(["SITUATION", "CHECKLIST", "TEXT READ", "TARGET", "PLAN"]);

/** The prompt exactly as the model saw it, split on its own `== X ==` headers; each section can be folded. */
export function PromptView({ text, label }: { text: string; label: string }) {
  const sections = splitPrompt(text);
  const [all, setAll] = useState<boolean | null>(null);
  if (sections.length <= 1) return <pre className="prompt" aria-label={label}>{text}</pre>;
  return (
    <div aria-label={label}>
      <div style={{ display: "flex", gap: 6, marginBottom: 6 }}>
        <button className="btn sm" onClick={() => setAll(true)}>Open all</button>
        <button className="btn sm" onClick={() => setAll(false)}>Close all</button>
        <span className="muted small" style={{ marginLeft: "auto" }}>{text.length.toLocaleString()} characters</span>
      </div>
      {sections.map((s, i) => (
        <details className="psec" key={`${i}-${all}`} open={all ?? OPEN.has(s.title)}>
          <summary>{s.title}<span className="len">{s.body.split("\n").length} lines</span></summary>
          <pre className="prompt">{s.body || "(empty)"}</pre>
        </details>
      ))}
    </div>
  );
}
