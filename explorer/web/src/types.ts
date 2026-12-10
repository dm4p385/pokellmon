// The explorer's data contract. Source of truth for the JSON served by
// explorer/server.py (mirrored in explorer/schema.py). Every displayed number
// carries a SourceRef; every missing field carries a *_missing explanation.

export interface SourceRef {
  file: string;            // repo-relative path, e.g. states/eval/battle_whole/results_qwen.jsonl
  rows?: string;           // e.g. "line 1203" or "seed=910042, kind=battle"
  rule?: string;           // quoted rule text, e.g. from docs/eval-v3.md
  commit?: string;
  note?: string;
}

export interface Stat {
  value: number;
  lo?: number;             // 95% CI
  hi?: number;
  n: number;
  unit: "rate" | "points" | "count" | "fraction" | "seconds";
  source: SourceRef;
}

export type ArmRole = "model" | "teacher" | "reference" | "baseline" | "label_source";

export interface ArmSummary {
  id: string;              // qwen, subq, solver, rule, heal, random, oracle, explorer, scripted
  label: string;           // "Qwen 3.5 9B (prompted)"
  role: ArmRole;
  gloss: string;           // one plain sentence
  n: number;
  score?: Stat;
}

export type SourceKind = "battle" | "battle_point" | "world" | "executor_point";

export interface SourceSummary {
  id: string;              // e5, e5h, e3, e7, sft_battle_solver, ...
  title: string;           // plain title: "Whole battles"
  group: "eval" | "dataset" | "audit";
  kind: SourceKind;
  question: string;        // the plain question this source answers
  public: boolean;         // false for FireRed-derived sources
  n_cases: number;
  arms: ArmSummary[];
}

export interface Overview {
  project: { title: string; blurb: string[] };
  sources: SourceSummary[];
  // OPTIONAL addition (not in the original contract): a case worth watching first. The UI picks one by a
  // stated rule from the source pages when absent.
  featured?: { sid: string; case_id: string; arm: string; step: number; why: string };
}

export interface Comparison {
  a: string; b: string;    // arm ids
  metric: string;          // "won", "correct", "progress"
  n: number;
  both: number; only_a: number; only_b: number; neither: number;  // paired 2x2 (binary metrics)
  diff: Stat;              // a - b with paired bootstrap CI
  verdict: string;         // plain words: "SubQ wins more often; the interval excludes 0"
}

export interface Breakdown {
  by: string;              // "situation", "trainer", "party size", ...
  rows: { key: string; label: string; per_arm: Record<string, Stat> }[];
}

export interface ArmCaseSummary {
  outcome: string;         // won / lost / ran / unfinished / badge / cap / correct / wrong ...
  ok: boolean | null;      // the headline pass/fail for this arm on this case
  score?: number;          // e.g. progress fraction, fought-HP
  steps: number;
  bad_steps: number;       // steps judged wrong / rejected / invalid
  first_bad_step?: number;
  error?: string;          // refusal / harness error text
  flags: string[];         // "duplicate battle row", "replay mismatch", "whiteout", ...
}

export interface CaseRow {
  case_id: string;
  title: string;           // plain words: "Lv6 BULBASAUR vs Foe Lv7 PIDGEY (trainer)"
  tags: string[];
  situation?: string;
  per_arm: Record<string, ArmCaseSummary>;
  first_divergence?: Record<string, number>;   // "qwen|subq" -> step index
}

export interface SourcePage {
  summary: SourceSummary;
  explain: {
    what: string;
    scoring_rule: string;
    rule_source: SourceRef;
    cannot_show: string[];
  };
  comparisons: Comparison[];
  breakdowns: Breakdown[];
  cases: CaseRow[];
}

export interface Move { name: string; pp?: number; max_pp?: number; type?: string; power?: number }
export interface Mon {
  species: string; level: number; hp: number; max_hp: number;
  status?: string; moves: Move[];
}
export interface Item { name: string; count: number }

export interface BattleSetup { kind: "battle"; seed: number; trainer: string | null; player: Mon[]; enemy: Mon[]; bag: Item[]; bag_missing?: string }
export interface WorldSetup { kind: "world"; seed: number; worldgen_version: number; quest_steps: string[]; start_map: string }
export interface PointSetup { kind: "point"; seed: number; note: string }

export interface CaseDetail {
  sid: string;
  case_id: string;
  title: string;
  setup: BattleSetup | WorldSetup | PointSetup;
  arms: string[];
  world_ref?: string;      // "/api/world/<sid>/<version>/<seed>.json"
}

export interface SideState { name: string; active: number; party: Mon[] }
export interface BattleState {
  kind: "battle";
  turn: number;
  player: SideState;
  enemy: SideState;
  bag: Item[];
  log: string[];           // battle text since the previous step
  outcome?: string;
}
export interface WorldState {
  kind: "world";
  map: string;             // map key "g.n"
  map_name: string;
  x: number; y: number;
  facing?: string;
  path: [number, number][];      // tiles walked during this step
  flags: string[];
  quest_progress?: number;       // 0..1
  party: Mon[];
  target?: string;
  situation?: string;
}

export interface SolverAction { action: string; label: string; wins: number; draws: number; win_rate: number; lo: number; hi: number }
export interface SolverJudgement {
  kind: "solver";
  method: { name: string; clairvoyant: boolean; draws: number; depth: number; policies?: string[] };
  actions: SolverAction[];
  best: string;
  chosen: string | null;
  verdict: "best" | "ok" | "wrong" | "unknown";
  rule: string;
  honest?: { method: { name: string; clairvoyant: boolean; draws: number; depth: number }; actions: SolverAction[]; best: string; verdict: "best" | "ok" | "wrong" | "unknown"; significantly_worse: boolean;
    rule?: string;                       // how the honest check is judged
    actions_missing?: string;            // why `actions` is empty (explicit, never silent)
    regret?: number;                     // win-rate gap: honest best minus the label
    inflation?: Record<string, number> };// clairvoyant minus honest win rate, per action
}
export interface OracleJudgement {
  kind: "oracle";
  scores: { label: string; score: number }[];
  chosen: string | null;
  best: string | null;
  accepted: boolean | null;
  rejected_reason?: string;
}
export interface CandidateJudgement {
  kind: "candidates";
  candidates: { call: string; accepted: boolean; progress: boolean; correct: boolean; reason: string }[];
  chosen: string | null;
  correct: boolean | null;
}
export type Judgement = SolverJudgement | OracleJudgement | CandidateJudgement;

export interface Step {
  i: number;
  t_label: string;         // "decision 3", "turn 5", "step 41"
  role: "planner" | "executor" | "battle" | "scripted" | "auto";
  decision: boolean;       // true when the arm under study chose here
  seen: { prompt: string | null; prompt_missing?: string; screen_text?: string };
  reply: {
    raw: string | null;
    reasoning: string | null;
    reasoning_missing?: string;
    parsed: string | null;
    valid: boolean | null;
    error?: string;
  };
  result: { text: string; events: { type: string; text: string }[] };
  state: BattleState | WorldState;
  hidden: { label: string; value: string }[];
  judgement?: Judgement;
  source: SourceRef;
}

export interface Timeline {
  sid: string;
  case_id: string;
  arm: string;
  verified: { ok: boolean; checks: { name: string; recorded: string; replayed: string; ok: boolean }[] };
  commit: string | null;
  recorded: ArmCaseSummary;
  steps: Step[];
  notes: string[];
}

export interface WorldMap {
  name: string; width: number; height: number;
  terrain: string[];       // rows of chars: '#' wall, '.' floor, 'G' grass, 'D' door, ...
  warps: { x: number; y: number; to: string }[];
  // `label` is the checklist label the prompt uses for this person ("N1"); `role` is the quest role. The other
  // optional fields are what the generator knows about the person (not on screen for a player).
  objects: { x: number; y: number; kind: string; name?: string; label?: string; role?: string; says?: string; gives?: string; needs_flag?: string; sets_flag?: string; blocks?: [number, number]; asks?: string; heals?: boolean; party_size?: number }[];
  signs: { x: number; y: number; text?: string }[];
  kind?: string;           // town, route, house, gym ...
}
export interface WorldData {
  seed: number;
  worldgen_version: number;
  maps: Record<string, WorldMap>;
  connections: { from: string; to: string; direction: string; offset?: number }[];
  // `steps` are the flag ids that tick as the quest advances ("got:g0"); `steps_plain` the same steps in words.
  quest: { steps: string[]; steps_plain?: string[] };
  start?: { map: string; x: number; y: number };
  battle_gates?: boolean;
  start_party?: { species_id: number; level: number }[];
}

export interface CompareResult {
  sid: string; case_id: string; a: string; b: string;
  aligned: [number | null, number | null][];
  first_divergence: number | null;
  summary: string;
  outcome?: Record<string, ArmCaseSummary>;   // each arm's recorded result on this case
}
