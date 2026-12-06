# Handoff: harness fixes and experiments after the first base-Qwen runs

For the implementing agent. Written 2026-11-18 after Claude reviewed
`docs/base-qwen-analysis.md` with the user. Read that file, `STATUS.md`,
`docs/handoff-roadmap.md` (standing rules) and `docs/milestones.md`
(information rule) first. The standing rules in the roadmap apply to every part
here: buttons only, no ROM, saves, states or run logs in git, ask before
downloads and paid calls, evidence for every claim, `spike/check_all.py` at the
end of each part, one agent-log entry per part.

**Four parts, in order. Stop after each part and wait for the user.** Each part
changes one thing, so its effect can be measured against the part before.

## The rule for what the harness may do (agreed with the user)

Add this to `docs/harness-spec.md` section 6 in Part A.

The harness may:
- **show** what a player could see or has been told;
- **execute** a choice the model named, deciding only *how* (pathing, button
  sequences);
- **refuse** an illegal action, with the reason.

The harness may not choose between options, rank or recommend them, or add
knowledge the player does not have.

Test: every decision with more than one possible outcome comes from an argument
the model wrote. A tool that picks "nearest" or "best" by itself breaks the
rule. Record the tool set in every run manifest.

## Corrections to the analysis

- **Pallet Town's south edge is the sea, not the way on.** `maps.py:26` gives
  Pallet Town `up -> (3,19)` (Route 1) and `down -> (3,39)`; by the repo's
  route numbering `(3,39)` is Route 21, a water route. The model was not wrong
  to avoid south; it failed to explore north. The harness listed
  `down -> unvisited exit` because `exits_seen` (`world.py:173-179`) lists a
  connection when any edge tile is seen, without checking it can be walked.
  Do not treat "it never went south" as the target behaviour in any test.
- **All four runs used temperature 0.** At temperature 0 a two-tile loop is a
  fixed point: if the prompt at A yields "go to B" and the prompt at B yields
  "go to A", nothing can break it. Qwen's model card
  (https://huggingface.co/Qwen/Qwen3.5-4B, checked 2026-11-18) recommends, for
  non-thinking mode: temperature 0.7, top_p 0.8, top_k 20, min_p 0,
  presence_penalty 1.5, repetition_penalty 1.0.
- **Do not show checkpoint names to the model.** "C6 reached - left Oak's lab"
  is the experimenters' route ladder, which is walkthrough knowledge. Progress
  shown to the model must be facts a player would notice (Part C4).

---

## Part A: fixes and one log check (no experiment)

**A1. Truthful exits.** List a map-edge connection as an exit only when at
least one seen tile on that edge is walkable (or is a door, stairs or similar
the player can use). When the seen edge tiles are water or blocked, show the
fact instead, for example `south edge: water (can't cross)`. When no edge tile
is seen, show nothing (fog of war). Warps are unchanged.

**A2. Remember dead ends.** Once an edge has been seen as water or blocked,
keep it in the map's `KNOWN` section on later visits (for example
`Pallet Town: south edge water`). Store it in the harness memory so save and
load keep it. If a later state makes it passable (a future surf ability), it
becomes an exit again; do not build that now, just do not make it permanent.

**A3. Thinking is off.** Confirm every request sends
`chat_template_kwargs: {"enable_thinking": false}` (Qwen3.5 thinks by default).
Record the full sampling parameters and this flag in the run manifest. Evidence:
the request body from one call, and one raw response with no thinking text.

**A4. Frontier log check.** From the four run logs in `states/pilot/`, for
every executed `walk_to`, record whether its target was one of the tiles in
that step's `frontier:` line, and whether it was one of the player's last two
positions. Report per run: total `walk_to`, share in the frontier line, share
returning to a recent tile, and the distance distribution again. No code
change; this tells us whether the frontier line is driving the one-tile habit.

**A5. Housekeeping.** Remove the local secret file paths from
`docs/base-qwen-analysis.md` section 9 (replace with "see local notes, not in
the repo"). Never print or commit the token or key.

**A6.** Add the harness rule above to `docs/harness-spec.md` section 6.
Bump `prompt_version` to `0.5-provisional` (A1 and A2 change the prompt).

**Done when:**
- `observation_check` (or a new check) shows Pallet Town at `(7,14)` with no
  `down -> unvisited exit` and with the water fact; a map whose edge is
  walkable still lists its exit (Route 1 from Pallet Town north, Viridian).
- A2 shown on a save, load and revisit.
- A3 evidence, A4 table.

## Part B: sampling (experiment 1)

**User override (2026-11-18):** every run from now on starts in
`states/bedroom.state`. Mid-game starts are retired as the default. Baseline A
(`qwen_long4_rival_t0`) is still a reference point, but the direct bedroom
baseline is `qwen_long3_bedroom_t0` (0.3-provisional, temp 0, 223 steps, C0).

Harness `0.5-provisional`, unchanged executor and planner. Start `bedroom`,
same caps as the analysis section 8 (state any difference).

- Three runs at the model card settings above, seeds 1, 2 and 3. Send the seed
  in each request if vLLM supports it; record it in the manifest either way.
- The client must send the full model card set, not only temperature and
  top_p: `temperature 0.7`, `top_p 0.8`, `top_k 20`, `min_p 0`,
  `presence_penalty 1.5`, `repetition_penalty 1.0`. Add the missing fields to
  the request body and record all of them in the manifest. If vLLM rejects a
  field, record that and send the rest.

Report each run with the metrics in the analysis section 8, plus: maps visited,
unique tiles, percentage of each map seen, share of steps on the top two tiles,
whether it left the bedroom and the house, the furthest map reached, and
whether it reached Pallet Town north to Route 1 `(3,19)`. Put the three runs,
the 0.3 bedroom baseline and Baseline A in one table.

**Stop and report.** The user decides whether the sampling settings become the
default for later parts.

## Part C: information for planner and executor (experiment 2)

Everything in this part is information, not new actions. Bump
`prompt_version` to `0.6-provisional`.

**C1. Labelled points of interest.** Add a `POINTS` block to the observation
listing every visible point of interest with a short, stable label:

```
POINTS
EN  unseen area north   6 tiles
EE  unseen area east    3 tiles
S   south edge: water (can't cross)
D1  door -> Oak's lab           (16, 13)
N1  NPC                          (11, 9)
S1  sign                         (5, 14)
```

- Kinds: `N` NPCs and other object events, `S` signs, `D` doors and warps,
  `X<dir>` walkable map-edge exits, `E<dir>` unexplored regions.
- **Unexplored regions replace the `frontier:` line.** Group frontier tiles
  (seen, walkable, next to unseen) by the direction of the unseen side relative
  to the player. Show one entry per direction with the path distance to its
  nearest frontier tile. List only reachable regions.
- Labels are keyed by map and position (or object id), so the same thing keeps
  its label across steps. Show coordinates too, so `walk_to` still works.
- Listing is not choosing: list every point in the visible window, in a fixed
  order (kind, then position), never sorted by usefulness.

**C2. Visit marks.** On the local map, tiles the player has stood on 3 or more
times in this map visit get their own glyph (add it to the legend). It is a
fact, and it makes a loop visible on the map itself.

**C3. Planner sees what the executor sees.** `render_planner` gets the
`local_map` block, `POINTS`, `KNOWN` and the progress line. Plans may refer to
labels ("talk to N1", "explore EN"); a subgoal may carry an optional
`"target": "<label>"`. The validator rejects a label that is not in the current
`POINTS`, with an error naming the valid labels. The existing rule on place
names stays.

**C4. Stall revision.** On `stall` and `step failed twice` triggers, the
planner must fill a new `what_changed` field: what failed and what the new plan
does differently. Reject an empty field, and reject a plan whose subgoals and
steps are identical (after normalising whitespace and case) to the previous
plan.

**C5. Progress facts.** One line, facts only, no checkpoint names or ids:
`Progress: first visit Pallet Town (step 28) · maps visited 4 · new tiles this
step 12 · badges 0`.

**Run:** three seeds at the sampling settings the user chose after Part B, same
start and caps. Report the Part B metrics plus: planner adoption and rejection
counts with reasons, how often adopted plans reference a current label, how
often the executor's next 5 calls move towards the plan's target, and whether
`what_changed` actually changed the plan.

**Stop and report.**

## Part D: label verbs and `explore` (experiment 3)

Bump `prompt_version` to `0.7-provisional`. Keep `walk_to` and `walk_to_map`.

- `go_to(label)`: walk to the labelled point. An NPC or sign: the adjacent
  walkable tile, facing it. A door: onto the warp. An `X<dir>` exit: across the
  edge into the next map. An `E<dir>` region: to the nearest frontier tile in
  that region. The model chooses the label; the harness only paths.
- `talk_to(label)`: `go_to`, face, then `interact()`. NPCs and signs only.
- `explore(direction)`: walk straight in `up`, `down`, `left` or `right`
  until blocked, the map changes, a battle or dialogue interrupts, or 8 tiles.
- Validation: an unknown label, or a label of the wrong kind for the verb, is
  rejected with the list of valid labels. Results use the usual
  `ok:` / `error:` / `interrupted:` strings.
- No tool may pick a target by itself (see the harness rule). There is no
  `walk_to_exit()` without an argument.
- Add the verbs to the tool set in the manifest and to `check_all` with checks
  on recorded states: each verb on each label kind, the rejections, and one
  `explore` that stops at a wall and one that stops on a map change.

**Run:** three seeds, same settings, start and caps. Report the Part C metrics
plus verb usage counts and the steps it took to leave each map.

**Stop and report.**

## Later, not now

- Diagnostic: DeepSeek as planner with Qwen as executor, to see whether the
  bottleneck is planning or execution. A diagnostic, not a headline arm.
- All runs now start from `states/bedroom.state` (user override, 2026-11-18).
  Mid-game starts are kept only if a diagnostic needs them.

## Cost

About 10 live runs on Kaggle across Parts B to D. State the GPU time used per
part. No paid API calls in this handoff.
