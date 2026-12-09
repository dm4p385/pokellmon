/** The project in one picture: how a case gets made, played and scored, and how the same machinery makes training data. */
export function Pipeline() {
  const B = ({ x, y, w, h, title, sub, hot }: { x: number; y: number; w: number; h: number; title: string; sub: string[]; hot?: boolean }) => (
    <g>
      <rect className={`box ${hot ? "hot" : ""}`} x={x} y={y} width={w} height={h} rx={5} />
      <text className="lab" x={x + 10} y={y + 20}>{title}</text>
      {sub.map((s, i) => (
        <text key={i} className="sub" x={x + 10} y={y + 36 + i * 13}>{s}</text>
      ))}
    </g>
  );
  return (
    <svg className="pipe" viewBox="0 0 640 262" role="img" aria-label="Pipeline: a world generator feeds a simulator, the simulator and a harness run each arm, and the results are scored by evals. Teacher and solver outputs become training data for fine-tuning the model.">
      <defs>
        <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0 L10 5 L0 10 z" fill="var(--muted)" />
        </marker>
      </defs>
      <text className="sub" x={0} y={12}>How a case is made, played and scored</text>
      <B x={0} y={22} w={118} h={62} title="World generator" sub={["a seed makes a map,", "a quest, trainers"]} />
      <B x={138} y={22} w={118} h={62} title="Simulator" sub={["Python, exact replay", "of the game rules"]} />
      <B x={276} y={22} w={118} h={62} title="Harness" sub={["game state as text,", "tools as replies"]} hot />
      <B x={414} y={22} w={110} h={62} title="Arms" sub={["model, teacher,", "solver, rules, random"]} />
      <B x={544} y={22} w={96} h={62} title="Evals" sub={["same cases,", "pre-set scoring"]} />
      <path className="arrow" d="M118 53 H136" />
      <path className="arrow" d="M256 53 H274" />
      <path className="arrow" d="M394 53 H412" />
      <path className="arrow" d="M524 53 H542" />
      <text className="sub" x={0} y={168}>How the same machinery</text>
      <text className="sub" x={0} y={181}>makes training data</text>
      <B x={138} y={142} w={118} h={62} title="Teacher / solver" sub={["play the same cases,", "label each decision"]} />
      <B x={276} y={142} w={118} h={62} title="Training data" sub={["filtered, audited", "(the datasets)"]} />
      <B x={414} y={142} w={110} h={62} title="Fine-tuning (SFT)" sub={["small model learns", "the labelled moves"]} />
      <B x={544} y={142} w={96} h={62} title="Model arm" sub={["scored again", "on the evals"]} hot />
      <path className="arrow" d="M256 173 H274" />
      <path className="arrow" d="M394 173 H412" />
      <path className="arrow" d="M524 173 H542" />
      <path className="arrow dash" d="M197 84 V140" />
      <path className="arrow dash" d="M592 142 V86" />
      <text className="sub" x={0} y={246}>Dashed: the simulator also runs the teacher and solver; the retrained model returns as one of the arms.</text>
    </svg>
  );
}
