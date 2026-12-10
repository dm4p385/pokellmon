# How to review the evals and datasets in the explorer

The explorer is a local web app for checking every eval and training set by hand.
Pick a source, open a case, and step through it. Each step shows what the model
saw, what it replied, what the harness did, and how the step was scored.

## 1. Open it

It is usually already running in screen `exp-main`:

    open http://127.0.0.1:8771/

If the page does not load, start it:

    cd <repo>
    screen -dmS exp-main .venv/bin/python -m explorer.server
    # only if the page says "web app not built":
    cd explorer/web && npm ci && npm run build

The server loads its sources at start-up. If a new run is missing, restart it:
`screen -S exp-main -X quit`, then run the start command again.

It only listens on 127.0.0.1, so you can open it only on this dev machine.

## 2. The four pages

| Page | How you get there | What it is for |
|---|---|---|
| Home | `#/` | Every source in three groups: **Evals**, **Datasets** and **Audits**. Each card shows the question it answers, its case count and its arms. |
| Source page | Click a card | The headline numbers (with confidence intervals), how a case is made and scored, a "Where does it fail?" breakdown, and the case table. |
| Replay | Click a case and an arm | One case played step by step. Most of your review happens here. |
| Compare | "Arm against arm" on a case | Two arms on the same case, lined up decision by decision. "Jump to first divergence" goes to the first place they differ. |

Every view has its own URL, so you can share a step or come back to it.
"Copy link to this step" copies the exact link.

## 3. Find the cases worth reading

On a source page, the case table has these filters:

- **Search**: title, id or tag.
- **Arm** and **Outcome**: for example qwen + lost.
- **Situation** and **Tag**.
- **Quick filters**: one click for the common tags. Click again to clear.

The fastest way in is "Where does it fail?". Each bar filters the table to
the cases behind it.

## 4. Reading a replay

The **lanes** strip at the top is the whole run. Markers: ◆ battle,
▲ whiteout, ▌ moved map, ✕ rejected reply. Red marks are bad steps.

Keys:

| Key | Does |
|---|---|
| ← / → | Previous / next step |
| Shift + ← / → | Previous / next decision (skips steps where nothing was decided) |
| J / K | Next / previous **bad** step |
| Space | Play / pause |
| Home / End | First / last step |
| Esc | Close a drawer |

For each step, read the panels in this order:

1. **What the player could see**: the map and the player's view. Anything marked
   "Not on screen" was hidden from the model. That is our rule: the model only
   sees what is on the screen.

   A step usually ends somewhere other than where it started. In a planner
   decision, the executor's call runs in the same step. On a decision whose
   call changed map (it went through a door or edge), the map panel has a
   toggle. **When it chose** (the default) shows where the model was and the
   CHECKLIST it chose from. **After the step** shows where the step ended. On
   other steps the map shows the state after the step. Labels such as D2 are
   per map: D2 in a house and D2 in the town are different doors.
2. **What the model got**: the exact prompt, byte for byte. If the prompt is
   wrong, the decision does not matter.
3. **Said / Reasoning**: the raw reply.
4. **What happened**: the tool call the harness ran and the result it returned,
   including any error line.
5. **Reference verdict**: what the oracle or solver would have done, and the
   score.

**Debug** in the header shows the raw step JSON.

**A red banner saying "This replay does NOT match the recorded run" is a real
problem.** It means we cannot reproduce what was recorded. Note the source,
case and step, and send them to me.

## 5. What each source answers

**Evals** (how good is each arm):

| Source | Question | Arms |
|---|---|---|
| E5, E5-hard | Whole battles: win rate | qwen, subq, solver, heal, rule, random |
| E2 | One battle decision: does the pick match the solver? | qwen, subq, rule, always_fight1, random |
| E3 | Planner episodes in unseen worlds: how far through the quest | oracle, explorer, random, qwen, subq |
| E7 | Executor: given a target, is the next tool call right? | qwen, subq, scripted, random |
| E6, E1, E4 | The same on real FireRed states | various (private) |

**Datasets** (what we would train on):

| Source | What to check |
|---|---|
| Battle labels from the solver (normal, hard) | Is the labelled action sensible for that battle? |
| Planner training worlds (SubQ v1–v3) | The teacher's whole run per world. Are its targets reasonable? Are the harness messages honest? |
| Executor training prompts (v1–v3) | The scripted call vs SubQ's call per prompt, and which one passes the replay check |
| SFT training mix (v1, v2) | The exact rows that go into fine-tuning. Each row links back to the case it came from. |

**Audits**: the Solver audit compares every stored solver label with an honest
check that cannot see hidden information.

E6, E1 and E4 are real FireRed states. They are marked private and the export
refuses them, so never share screenshots of them.

## 6. Before you start: what is out of date

To avoid spending time on problems already found:

- **The planner and executor training data (v1–v3, and mix v2) were made
  before the harness target fixes.** They show the old bugs:
  - stale area targets;
  - "did not fire" where the truth is "no known path";
  - repeated errors counted from the wrong step;
  - bans that never reset when the player leaves a map;
  - the misleading "empty reply" message;
  - runs that kept going after every target was used up.

  This data will be regenerated, and the counts are in
  `docs/writeup-notes.md`. Reviewing it now is still useful for spotting
  **other** problems. Anything not in this list is new.
- **E3 and E7 still show the runs from before the fixes.** The source pages
  read `states/eval/episodes_v4` and `states/eval/executor_v3b`. The new runs
  get wired in after the final harness re-run.
- **19 battle labels are known bad** and are dropped from the mix (listed in
  `spike/battle_label_drops.json`). They still appear in the battle label
  sources.

## 7. How to send me what you find

For each problem, paste the step link plus one line saying what is wrong. For
example:

    http://127.0.0.1:8771/#/s/e3/c/900052/a/oracle/step/41
    the person it needs is off screen and nothing lets it walk there

That is enough for me to reproduce it.
