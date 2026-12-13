"""Audit checks for an SFT mix (spike/build_sft_mix.py output).

    .venv/bin/python spike/sft_mix_check.py [--mix states/sft/mix/v1]

PASS/FAIL lines, exit 1 on any FAIL. Every check is green on the mix and red
on the same rows plus one planted bad row, so a check that stops working is
caught too:

- no_eval_seeds: no seed in worldgen.EVAL_SEEDS (900000-999999). Planted:
  seed 900001.
- no_real_names: sft_data_check's real-name and held-out-species scan (the
  same word lists as the planner check) over the prompt outside its system
  block and the reply. Planted: "BROCK" and "Pewter City" in a reply.
- replies_parse: every assistant reply is a valid call for its role: the
  planner's note/set_objective/set_target grammar (pokellmon.output's
  primitives), or the live executor's validate_tool_call with the situation's
  offered tools for a battle or executor turn. Planted: "fight(".
- not_eval_prompt: no prompt equals an eval v2 prompt (any variant), by hash,
  sft_data_check's comparison. Planted: the first eval v2 prompt.
- split_disjoint: no (source, seed) in both train and val. Planted: one row
  copied into the other split.
- executor_goto (with --max-goto-share): go_to is at most that share of the
  executor rows. Planted: enough go_to rows to pass the limit.
- prompt_switches: every row was rendered with the same prompt switches
  (facts_not_verdicts, show_status, show_move_types, field_items); a row with
  none recorded counts as all off. Planted: one row with show_status on.
- battle_strategic (with --battle-strategic-min-share): strategic battle rows
  (solver label beats fight:1 by --battle-strategic-gap points) are at least
  that share of the battle rows. Planted: enough non-strategic rows to drop
  under the limit.
- battle_buckets (with --battle-bucket-min): every named bucket (item, run,
  partial-0-pp, ...) holds its minimum.
- val_strategic / val_low_hp (with --val-min-strategic / --val-min-low-hp):
  val holds enough rows of each slice.

It also prints the counts the builder's report gives (per source, battle
buckets, strategic, planner HP bands, low HP, slices, prompt switches) and,
with --loss-per-row or --source-weights, the per-row loss-signal shares.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

from gen_sft_battle import prompt_body  # noqa: E402
from sft_data_check import (EVAL_POINTS, SYSTEM_TEXT, Scanner,  # noqa: E402
                            contamination, eval_prompts)
from sft_mix_stats import (battle_buckets, is_strategic,  # noqa: E402
                           low_hp, parse_minimums, parse_weights,
                           settings_key, settings_label, shares, signal_totals,
                           switch_settings)
from pokellmon.output import (NOTE_CALL, OBJECTIVE_CALL,  # noqa: E402
                              OutputError, _planner_lines, parse_tool_call,
                              validate_tool_call)
from pokellmon.prompts import TOOL_SETS  # noqa: E402
from pokellmon.sim.worldgen import EVAL_SEEDS  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


def load(mix: Path) -> list[dict]:
    """The mix rows with their meta, paired by (split, index)."""
    meta_rows = read_jsonl(mix / "meta.jsonl")
    metas = {(m["split"], m["index"]): m for m in meta_rows}
    if len(metas) != len(meta_rows):
        raise SystemExit(f"{mix}: duplicate (split, index) in meta.jsonl")
    rows = []
    for split in ("train", "val"):
        for index, example in enumerate(read_jsonl(mix / f"{split}.jsonl")):
            meta = metas.get((split, index))
            if meta is None:
                raise SystemExit(f"{mix}: no meta for {split} row {index}")
            messages = example["messages"]
            rows.append({"split": split, "index": index,
                         "source": meta["source"], "origin": meta["origin"],
                         "seed": meta["seed"],
                         "prompt": messages[0]["content"],
                         "reply": messages[1]["content"], "meta": meta})
    if len(rows) != len(meta_rows):
        raise SystemExit(f"{mix}: {len(meta_rows)} meta lines for {len(rows)} "
                         "rows")
    return rows


# -- one audit per rule: returns the violations ------------------------------

def seed_audit(rows: list[dict]) -> list:
    return [row["seed"] for row in rows if row["seed"] in EVAL_SEEDS]


def name_audit(rows: list[dict], scanner: Scanner) -> list:
    problems = []
    for row in rows:
        prompt = row["prompt"]
        if not prompt.startswith(SYSTEM_TEXT):
            prompt = prompt_body(prompt)
        hits = contamination(scanner, prompt, row["reply"])
        if hits:
            problems.append((row["source"], row["seed"], hits[:5]))
    return problems


def planner_grammar(reply: str) -> list[str]:
    """The planner reply grammar, as validate_planner_reply reads it: prose
    first, a note (kept out of the call count), then optionally one
    set_objective, then exactly one set_target of one to three labels."""
    calls = []
    for raw in _planner_lines(reply):
        text = raw.strip()
        while text and text[-1] in ";.":
            text = text[:-1].rstrip()
        if text.startswith(("set_target(", "set_objective(")) \
                or NOTE_CALL.match(text):
            calls.append(text)
    notes = [text for text in calls if NOTE_CALL.match(text)]
    calls = [text for text in calls if not NOTE_CALL.match(text)]
    errors = []
    if notes and not (NOTE_CALL.match(notes[0]).group(1)
                      or NOTE_CALL.match(notes[0]).group(2) or "").strip():
        errors.append("empty note")
    if not calls:
        return errors + ["no set_target line"]
    if len(calls) > 2:
        return errors + ["more than set_objective then set_target"]
    if len(calls) == 2 and not OBJECTIVE_CALL.match(calls[0]):
        errors.append(f"bad set_objective: {calls[0][:60]}")
    if not calls[-1].startswith("set_target("):
        return errors + ["the last call is not set_target"]
    try:
        call = parse_tool_call(calls[-1])
    except OutputError as exc:
        return errors + [str(exc)]
    if call.name != "set_target":
        errors.append(f"expected set_target, got {call.name}")
    if not 1 <= len(call.args) <= 3:
        errors.append(f"set_target takes 1-3 labels, got {len(call.args)}")
    if not all(isinstance(arg, str) and arg.strip() for arg in call.args):
        errors.append("set_target takes quoted labels")
    return errors


def tool_grammar(reply: str, situation: str) -> list[str]:
    offered = TOOL_SETS.get(situation)
    if offered is None:
        return [f"unknown situation {situation!r}"]
    _, error = validate_tool_call(reply, situation=situation,
                                  offered=offered)
    return [] if error is None else [error]


def grammar_audit(rows: list[dict]) -> list:
    problems = []
    for row in rows:
        if row["source"] == "planner":
            errors = planner_grammar(row["reply"])
        else:
            errors = tool_grammar(row["reply"],
                                  row["meta"].get("situation", ""))
        if errors:
            problems.append((row["source"], row["seed"], errors[:3]))
    return problems


def eval_audit(rows: list[dict]) -> list:
    evals = eval_prompts()
    return [(row["source"], row["seed"]) for row in rows
            if hashlib.sha256(row["prompt"].encode()).hexdigest() in evals]


def split_audit(rows: list[dict]) -> list:
    train = {(row["source"], row["seed"]) for row in rows
             if row["split"] == "train"}
    val = {(row["source"], row["seed"]) for row in rows
           if row["split"] == "val"}
    return sorted(train & val)


def goto_share_audit(rows: list[dict], limit: float = 0.5) -> list:
    """go_to executor rows when they exceed ``limit`` of the executor rows."""
    executor = [row for row in rows if row["source"] == "executor"]
    goto = [row for row in executor
            if row["meta"].get("label_kind") == "go_to"]
    if executor and len(goto) / len(executor) > limit:
        return goto
    return []


def row_settings(row: dict) -> dict[str, bool]:
    return switch_settings(row["meta"])


def switch_audit(rows: list[dict]) -> list:
    """Rows whose recorded prompt switches differ from the mix's majority.

    A row with no recorded settings counts as all off, so a switched prompt in
    an unswitched mix is caught. More than one setting in a mix is a failure
    whatever the majority: the trainer would see two prompt formats.
    """
    counts = Counter(settings_key(row_settings(row)) for row in rows)
    if len(counts) <= 1:
        return []
    main = counts.most_common(1)[0][0]
    return [row for row in rows if settings_key(row_settings(row)) != main]


def row_strategic(row: dict, threshold: float) -> bool | None:
    return is_strategic(row["meta"], threshold)


def strategic_audit(rows: list[dict], threshold: float,
                    limit: float) -> list:
    """Non-strategic battle rows when strategic rows are under ``limit`` of
    the battle rows (the same rule as --battle-strategic-min-share)."""
    battle = [row for row in rows if row["source"] == "battle"]
    if not battle:
        return []
    strategic = [row for row in battle
                 if row_strategic(row, threshold)]
    if len(strategic) / len(battle) >= limit:
        return []
    return [row for row in battle if not row_strategic(row, threshold)]


def row_buckets(row: dict, below: float) -> set[str]:
    return battle_buckets(row["meta"], row["prompt"],
                          row["meta"].get("action"), below)


def bucket_shortfall(rows: list[dict], minimums: dict[str, int],
                     below: float) -> dict[str, int]:
    """Bucket -> rows still missing against its minimum."""
    battle = [row for row in rows if row["source"] == "battle"]
    counts: dict[str, int] = {}
    for row in battle:
        for name in row_buckets(row, below):
            counts[name] = counts.get(name, 0) + 1
    return {name: minimum - counts.get(name, 0)
            for name, minimum in minimums.items()
            if counts.get(name, 0) < minimum}


def slice_counts(rows: list[dict]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for slice_name in ("strategic", "low_hp"):
        part = [row for row in rows if row["meta"].get("slice") == slice_name]
        out[slice_name] = {
            "all": len(part),
            "train": sum(row["split"] == "train" for row in part),
            "val": sum(row["split"] == "val" for row in part)}
    return out


def fight1_share_audit(rows: list[dict], limit: float = 0.5) -> list:
    """fight:1 battle rows when they exceed ``limit`` of the battle rows."""
    battle = [row for row in rows if row["source"] == "battle"]
    fight1 = [row for row in battle
              if row["meta"].get("action") == "fight:1"]
    if battle and len(fight1) / len(battle) > limit:
        return fight1
    return []


def high_hp_caution_audit(rows: list[dict], min_attack: float,
                          max_item: float) -> list:
    """Battle rows above half HP that are not an attack, when attacks are
    under ``min_attack`` or items over ``max_item`` of those rows: a guard
    against labels that teach the model to heal or flee when it need not."""
    high = [row for row in rows if row["source"] == "battle"
            and row["meta"].get("hp_band") == ">50%"]
    if not high:
        return []
    actions = [row["meta"].get("action") or "" for row in high]
    attack = sum(action.startswith("fight:") for action in actions)
    item = sum(action.startswith("item:") for action in actions)
    if attack / len(high) < min_attack or item / len(high) > max_item:
        return [row for row, action in zip(high, actions)
                if not action.startswith("fight:")]
    return []


def meta_audit(rows: list[dict]) -> list:
    """Meta rows missing split or source, or disagreeing with their file."""
    bad = []
    for row in rows:
        meta = row["meta"]
        if (meta.get("split") != row["split"]
                or meta.get("source") != row["source"]):
            bad.append((row["split"], row["index"]))
    return bad


# -- the check harness -------------------------------------------------------

class Check:
    def __init__(self) -> None:
        self.ok = True

    def add(self, label: str, good: bool, detail: str) -> None:
        self.ok = self.ok and good
        print(f"{label:16} {'PASS' if good else 'FAIL'} {detail}")


def planted(check: Check, label: str, audit, rows: list[dict],
            bad, say=lambda found: str(found[:3])) -> None:
    """The audit must find nothing in the mix and something in mix + bad."""
    extra = bad if isinstance(bad, list) else [bad]
    real = audit(rows)
    red = audit(rows + extra)
    check.add(label, not real and bool(red),
              f"{len(real)} in the mix"
              + (f" {say(real)}" if real else "")
              + f"; planted row(s): "
              + (say(red) if red else "MISSED (the check is broken)"))


def an_eval_prompt() -> str:
    for line in EVAL_POINTS.read_text().splitlines():
        for variant in json.loads(line)["variants"].values():
            if variant.get("prompt"):
                return variant["prompt"]
    raise SystemExit(f"no eval prompt in {EVAL_POINTS}")


def report(rows: list[dict], args) -> None:
    """The counts the builder's report gives, recomputed from the mix."""
    print(f"mix: {len(rows)} rows "
          f"({sum(row['split'] == 'train' for row in rows)} train, "
          f"{sum(row['split'] == 'val' for row in rows)} val)")
    print(f"{'source':9} {'rows':>6} {'train':>6} {'val':>5}")
    for source in ("planner", "battle", "executor"):
        part = [row for row in rows if row["source"] == source]
        if part:
            print(f"{source:9} {len(part):6} "
                  f"{sum(row['split'] == 'train' for row in part):6} "
                  f"{sum(row['split'] == 'val' for row in part):5}")
    battle = [row for row in rows if row["source"] == "battle"]
    if battle:
        buckets = Counter(name for row in battle
                          for name in row_buckets(row, args.planner_low_hp))
        print("battle buckets: "
              + ", ".join(f"{name} {count}"
                          for name, count in buckets.most_common()))
        tagged = [row for row in battle
                  if row_strategic(row, args.battle_strategic_gap) is not None]
        strategic = [row for row in battle
                     if row_strategic(row, args.battle_strategic_gap)]
        if tagged:
            print(f"battle strategic (gap >= {args.battle_strategic_gap:g} pts): "
                  f"{len(strategic)}/{len(battle)} "
                  f"({len(strategic) / len(battle):.1%}); val "
                  f"{sum(row['split'] == 'val' for row in strategic)}")
        else:
            print("battle strategic: not tagged in this mix (rebuild with "
                  "build_sft_mix.py to compute it from the solver scores)")
    planner = [row for row in rows if row["source"] == "planner"]
    if planner:
        low = [row for row in planner
               if low_hp(row["prompt"], row["meta"], args.planner_low_hp)]
        bands = Counter(row["meta"].get("hp_band") or "?"
                        for row in planner)
        print(f"planner HP bands: {dict(bands.most_common())}")
        print(f"planner low HP (<= {args.planner_low_hp:g}% or a recorded "
              f"flag): {len(low)}/{len(planner)} "
              f"({len(low) / len(planner):.1%}); val "
              f"{sum(row['split'] == 'val' for row in low)}")
    slices = slice_counts(rows)
    print("slices: " + ", ".join(
        f"{name} {counts['all']} (train {counts['train']}, "
        f"val {counts['val']})" for name, counts in slices.items()))
    switches = Counter(settings_label(row_settings(row)) for row in rows)
    print("prompt switches: " + "; ".join(
        f"{label}: {count}" for label, count in switches.most_common()))
    if args.loss_per_row or args.source_weights:
        items = [{"source": row["source"], "slice": row["meta"].get("slice"),
                  "tokens": 0} for row in rows if row["split"] == "train"]
        totals = signal_totals(items, parse_weights(args.source_weights),
                              per_row=True)
        share = shares(totals)
        print("loss signal (per-row mean): "
              + ", ".join(f"{name} {value:.1%}" for name, value in
                          share.items() if not name.startswith("slice:")))
        for name in ("strategic", "low_hp"):
            if f"slice:{name}" in share:
                print(f"  slice {name}: {share[f'slice:{name}']:.1%} of all")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mix", type=Path,
                        default=ROOT / "states" / "sft" / "mix" / "v1")
    parser.add_argument("--max-goto-share", type=float, default=None,
                        metavar="SHARE",
                        help="also audit go_to's share of executor rows")
    parser.add_argument("--battle-val-min", type=int, default=None,
                        metavar="N",
                        help="also audit that val holds at least N battle rows")
    parser.add_argument("--battle-max-fight1-share", type=float, default=None,
                        metavar="SHARE",
                        help="also audit fight:1's share of battle rows")
    parser.add_argument("--battle-high-hp-caution", type=float, nargs=2,
                        metavar=("MIN_ATTACK", "MAX_ITEM"), default=None,
                        help="battle rows above half HP: fail when attacks "
                             "are under MIN_ATTACK or items over MAX_ITEM "
                             "of them (e.g. 0.6 0.05)")
    parser.add_argument("--battle-strategic-gap", type=float, default=20.0,
                        metavar="PTS",
                        help="win-rate gap that makes a battle row strategic")
    parser.add_argument("--battle-strategic-min-share", type=float, default=None,
                        metavar="SHARE",
                        help="also audit strategic rows' share of battle rows")
    parser.add_argument("--battle-bucket-min", default="",
                        metavar="BUCKET=N,...",
                        help="also audit battle bucket minimums")
    parser.add_argument("--planner-low-hp", type=float, default=25.0,
                        metavar="PCT",
                        help="HP share at or under which a planner row is "
                             "low HP")
    parser.add_argument("--val-min-strategic", type=int, default=None,
                        metavar="N",
                        help="also audit that val holds N strategic rows")
    parser.add_argument("--val-min-low-hp", type=int, default=None,
                        metavar="N",
                        help="also audit that val holds N low-HP planner rows")
    parser.add_argument("--source-weights", default="",
                        help="comma list like battle=2 for the loss-share line")
    parser.add_argument("--loss-per-row", action="store_true",
                        help="print per-row loss-signal shares")
    args = parser.parse_args()
    rows = load(args.mix)
    report(rows, args)
    check = Check()
    scanner = Scanner()
    planted(check, "no_eval_seeds", seed_audit, rows,
            {"source": "planner", "seed": 900001},
            say=lambda found: f"seeds {found[:3]}")
    planted(check, "no_real_names", lambda rs: name_audit(rs, scanner), rows,
            {"source": "planner", "seed": 0, "prompt": "probe",
             "reply": "Head to BROCK in Pewter City."})
    planted(check, "replies_parse", grammar_audit, rows,
            {"source": "battle", "seed": 0, "reply": "fight(",
             "meta": {"situation": "battle_menu"}})
    planted(check, "not_eval_prompt", eval_audit, rows,
            {"source": "planner", "seed": 0, "prompt": an_eval_prompt()},
            say=lambda found: f"{found[:3]}")
    other = ("val" if rows and rows[0]["split"] == "train" else "train")
    planted(check, "split_disjoint", split_audit, rows,
            dict(rows[0], split=other) if rows else
            {"source": "planner", "seed": 0, "split": "train"})
    planted(check, "meta_fields", meta_audit, rows,
            dict(rows[0], meta={}) if rows else
            {"source": "planner", "seed": 0, "split": "train", "index": 0,
             "meta": {}},
            say=lambda found: f"{len(found)} bad meta rows")
    limit = args.max_goto_share
    if limit is not None and limit < 1:
        executor = [row for row in rows if row["source"] == "executor"]
        goto = [row for row in executor
                if row["meta"].get("label_kind") == "go_to"]
        others = len(executor) - len(goto)
        need = max(1, int(others * limit / (1 - limit)) - len(goto) + 1)
        bad = goto[0] if goto else {
            "source": "executor", "seed": 0, "split": "train",
            "prompt": "probe", "reply": 'go_to("N1")',
            "meta": {"label_kind": "go_to"}}
        planted(check, "executor_goto",
                lambda rs: goto_share_audit(rs, limit), rows, [bad] * need,
                say=lambda found: f"{len(found)} go_to rows")
    limit = args.battle_max_fight1_share
    if limit is not None and limit < 1:
        battle = [row for row in rows if row["source"] == "battle"]
        fight1 = [row for row in battle
                  if row["meta"].get("action") == "fight:1"]
        others = len(battle) - len(fight1)
        need = max(1, int(others * limit / (1 - limit)) - len(fight1) + 1)
        bad = {"source": "battle", "seed": 0, "split": "train",
               "meta": {"action": "fight:1"}}
        planted(check, "battle_fight1",
                lambda rs: fight1_share_audit(rs, limit), rows,
                [bad] * need, say=lambda found: f"{len(found)} fight:1 rows")
    if args.battle_high_hp_caution:
        min_attack, max_item = args.battle_high_hp_caution
        high = [row for row in rows if row["source"] == "battle"
                and row["meta"].get("hp_band") == ">50%"]
        items = sum((row["meta"].get("action") or "").startswith("item:")
                    for row in high)
        need = max(1, int((max_item * len(high) - items) / (1 - max_item)) + 1)
        bad = {"source": "battle", "seed": 0, "split": "train",
               "meta": {"action": "item:POTION", "hp_band": ">50%"}}
        attack = sum((row["meta"].get("action") or "").startswith("fight:")
                     for row in high)
        planted(check, "battle_high_hp",
                lambda rs: high_hp_caution_audit(rs, min_attack, max_item),
                rows, [bad] * need,
                say=lambda found: f"{len(found)} non-attack rows above half "
                                  f"HP")
        print(f"{'':16} above half HP: {attack}/{len(high)} attack, "
              f"{items} item (min attack {min_attack:.0%}, "
              f"max item {max_item:.0%})")
    if args.battle_val_min is not None:
        val = [row for row in rows
               if row["source"] == "battle" and row["split"] == "val"]
        seeds = len({row["seed"] for row in val})
        check.add("battle_val", len(val) >= args.battle_val_min,
                  f"{len(val)} val battle rows from {seeds} battles "
                  f"(min {args.battle_val_min})")
    planted(check, "prompt_switches", switch_audit, rows,
            {"source": "planner", "seed": 0, "prompt": "probe", "reply": "ok",
             "split": "train",
             "meta": {"switches": {"show_status": True}}},
            say=lambda found: f"{len(found)} rows differ")
    limit = args.battle_strategic_min_share
    if limit is not None and limit < 1:
        battle = [row for row in rows if row["source"] == "battle"]
        strategic = [row for row in battle
                     if row_strategic(row, args.battle_strategic_gap)]
        need = max(1, int(len(strategic) / limit) - len(battle) + 1)
        bad = {"source": "battle", "seed": 0, "split": "train",
               "prompt": "probe", "reply": 'fight("1")',
               "meta": {"action": "fight:1", "strategic": False}}
        planted(check, "battle_strategic",
                lambda rs: strategic_audit(rs, args.battle_strategic_gap,
                                           limit),
                rows, [bad] * max(1, need),
                say=lambda found: f"{len(found)} non-strategic rows")
    minimums = parse_minimums(args.battle_bucket_min)
    if minimums:
        short = bucket_shortfall(rows, minimums, args.planner_low_hp)
        check.add("battle_buckets", not short,
                  ", ".join(f"{name} >= {minimums[name]}"
                            for name in minimums)
                  + (f"; short {short}" if short else "; all met"))
    slices = slice_counts(rows)
    for name, minimum in (("strategic", args.val_min_strategic),
                          ("low_hp", args.val_min_low_hp)):
        if minimum is not None:
            count = slices[name]["val"]
            check.add(f"val_{name}", count >= minimum,
                      f"{count} val rows (min {minimum})")
    print(f"{len(rows)} rows: "
          f"{sum(row['split'] == 'train' for row in rows)} train, "
          f"{sum(row['split'] == 'val' for row in rows)} val")
    print("ALL PASS" if check.ok else "FAILURES")
    return 0 if check.ok else 1


if __name__ == "__main__":
    sys.exit(main())
