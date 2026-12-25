"""Verify H4/2b: plans, prompts and output validation.

Reads the 10 states used by the observation check, renders the executor prompt
(plan arm only; D3 parked the no-plan arm) and the planner prompt, prints token
counts per block (characters/4) and writes the full prompts to
`spike/prompt_samples.txt`. Then prints the malformed-output table with the
exact error string each case returns, checks the specific and advisory plan
shapes on real states, and checks the subgoal menu.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "spike"))

from observation_check import RECENT, SAMPLES  # noqa: E402  (same 10 states)
from pokellmon import shop  # noqa: E402
from pokellmon.emu import Emu  # noqa: E402
from pokellmon.journal import Journal  # noqa: E402
from pokellmon.navigation import Navigator  # noqa: E402
from pokellmon.observation import (CAPS, TOTAL_CAP, TOOLS,  # noqa: E402
                                   Observation)
from pokellmon.output import (parse_tool_call,  # noqa: E402
                              validate_planner_output, validate_tool_call)
from pokellmon.plan import (ADVISORY, CheckContext, Plan,  # noqa: E402
                            Subgoal, check_subgoal, named_places)
from pokellmon.prompts import (GOAL, MAX_PLAN_STEPS, PROMPT_VERSION,  # noqa: E402
                               STRATEGY_MAX_CHARS, TOOL_SPECS, signature)
from pokellmon.state import read_state  # noqa: E402
from pokellmon.tools import Tools  # noqa: E402
from pokellmon.world import WorldMemory  # noqa: E402

ROM = ROOT / "scratch/rom/Pokemon - FireRed Version (USA, Europe).gba"
STATES = ROOT / "states"
OUT = ROOT / "spike/prompt_samples.txt"
BLOCKS = ("system", "goal", "situation", "local_map", "known", "journal",
          "recent")


def plan_json(strategy, subgoals, steps) -> str:
    """Structured steps; plain strings get a harmless default done check."""
    plan = []
    for step in steps:
        if isinstance(step, dict):
            plan.append(step)
        else:
            plan.append({"do": step,
                         "done": {"check": "reach_new_map"}})
    return json.dumps({"strategy": strategy, "subgoals": subgoals,
                       "plan": plan})


SPECIFIC_PLAN = plan_json(
    "Deliver OAK'S PARCEL to PROF. OAK in OAK'S LAB, then head north.",
    [{"text": "Get OAK'S PARCEL", "check": "have_item", "arg": "OAK'S PARCEL"},
     {"text": "Deliver it to PROF. OAK", "check": "talked_to", "arg": "PROF. OAK"}],
    ["Talk to PROF. OAK.",
     "Hand over the parcel when he asks.",
     "Leave OAK'S LAB.",
     "Head north out of PALLET TOWN."])

ADVISORY_PLAN = plan_json(
    "Catch a Pidgey if one appears, then keep the party healthy.",
    [{"text": "Catch a Pidgey", "check": ADVISORY},
     {"text": "Reach a place you have not visited", "check": "reach_new_map"}],
    ["Walk into the grass.", "Throw a ball at a Pidgey."])

TEN_STEPS = ["Go north.", "Cross the grass.", "Heal at the centre.",
             "Talk to the guide.", "Check the sign.", "Enter the building.",
             "Climb the stairs.", "Open the bag.", "Use a potion.",
             "Follow the route."][:4]
TEN_STEP_PLAN = plan_json("Walk a long route and stay healthy.",
                          [{"text": "Reach a place you have not visited",
                            "check": "reach_new_map"}], TEN_STEPS)
ELEVEN_STEP_PLAN = plan_json("Walk a long route.",
                             [{"text": "Reach a place you have not visited",
                               "check": "reach_new_map"}],
                             TEN_STEPS + ["Rest.", "Wave."])

# Malformed executor replies: (label, situation, offered, text, expected error).
MALFORMED_CALLS = [
    ("empty reply", "free", ["walk_to", "walk_to_map", "interact", "face"], "",
     "error: empty reply; expected one tool call, for example walk_to(12, 27)"),
    ("not a call", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "walk left",
     "error: expected one tool call like walk_to(12, 27), got 'walk left'"),
    ("missing paren", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "walk_to 6, 6",
     "error: expected one tool call like walk_to(12, 27), got 'walk_to 6, 6'"),
    ("unknown tool", "free", ["walk_to", "walk_to_map", "interact", "face"],
     'note("hello")',
     "error: unknown tool 'note'; offered now: walk_to, walk_to_map, interact, face"),
    ("not offered", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "run()",
     "error: run is not offered in situation 'free'; offered now: walk_to, walk_to_map, interact, face"),
    ("no tools offered", "menu", [], "walk_to(1, 2)",
     "error: walk_to is not offered in situation 'menu'; no tools are offered now"),
    ("too few args", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "walk_to(13)",
     "error: walk_to expects 2 arguments (x, y), got 1"),
    ("wrong type", "free", ["walk_to", "walk_to_map", "interact", "face"],
     'walk_to(13, "30")',
     "error: walk_to argument 2 (y) must be an integer, got '30'"),
    ("non-numeric", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "walk_to(a, b)",
     "error: walk_to argument 1 (x) must be an integer, got 'a'"),
    ("bad token", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "walk_to(6, @)",
     "error: argument 2 must be a quoted string, an integer or a bare word, got '@'"),
    ("slot range", "battle_menu", ["fight", "switch", "use_item", "run"],
     "fight(5)",
     "error: fight argument 1 (slot) must be between 1 and 4, got 5"),
    ("bad direction", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "face(northeast)",
     "error: face argument 1 (direction) must be one of up, down, left, right, got 'northeast'"),
    ("bad target", "battle_menu", ["fight", "switch", "use_item", "run"],
     'use_item("POTION", "bench")',
     "error: use_item argument 2 (target) must be active, enemy or 1 to 6, got 'bench'"),
    ("unseen walk_to", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "walk_to(19, 0)",
     "error: walk_to target (19, 0) has not been seen"),
    ("two calls", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "walk_to(6, 6)\nwalk_to(5, 6)",
     "error: more than one tool call; reply with exactly one"),
    ("trailing text", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "walk_to(6, 6) please",
     "error: unexpected text after the tool call: 'please'"),
    ("missing close", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "walk_to(6, 6",
     "error: missing ')' in the tool call"),
    ("unterminated string", "free", ["walk_to", "walk_to_map", "interact", "face"],
     'walk_to_map("Route 1)',
     "error: unterminated string in the tool call"),
    ("empty argument", "free", ["walk_to", "walk_to_map", "interact", "face"],
     "walk_to(6, )",
     "error: empty argument 2 in the tool call"),
]

# Malformed planner replies: (label, JSON text, named places, expected error).
MALFORMED_PLANS = [
    ("not JSON", "plan please", {"Pallet Town"},
     "error: planner reply is not valid JSON (expected an object with strategy, subgoals and plan)"),
    ("not an object", '["a"]', {"Pallet Town"},
     "error: planner reply must be a JSON object with strategy, subgoals and plan"),
    ("unknown top key",
     '{"strategy":"s","subgoals":[{"text":"x","check":"reach_new_map"}],"plan":["a"],"note":"hi"}',
     {"Pallet Town"},
     "error: planner reply has unknown key 'note'; allowed keys are strategy, subgoals, plan, what_changed"),
    ("missing strategy",
     '{"subgoals":[{"text":"x","check":"reach_new_map"}],"plan":["a"]}',
     {"Pallet Town"}, "error: planner reply is missing 'strategy'"),
    ("strategy not text",
     '{"strategy":5,"subgoals":[{"text":"x","check":"reach_new_map"}],"plan":["a"]}',
     {"Pallet Town"},
     "error: planner reply strategy must be a non-empty string"),
    ("strategy too long",
     json.dumps({"strategy": "x" * (STRATEGY_MAX_CHARS + 100),
                 "subgoals": [{"text": "x", "check": "reach_new_map"}],
                 "plan": ["a"]}),
     {"Pallet Town"},
     f"error: planner reply strategy must be at most {STRATEGY_MAX_CHARS} characters, got {STRATEGY_MAX_CHARS + 100}"),
    ("missing subgoals", '{"strategy":"s","plan":["a"]}', {"Pallet Town"},
     "error: planner reply is missing 'subgoals'"),
    ("missing plan", '{"strategy":"s","subgoals":[{"text":"x","check":"reach_new_map"}]}',
     {"Pallet Town"}, "error: planner reply is missing 'plan'"),
    ("empty subgoals", '{"strategy":"s","subgoals":[],"plan":["a"]}',
     {"Pallet Town"}, "error: subgoals must have 1 to 5 entries, got 0"),
    ("too many subgoals",
     '{"strategy":"s","subgoals":[' + ",".join(
         '{"text":"s%d","check":"reach_new_map"}' % i for i in range(6)
     ) + '],"plan":["a"]}',
     {"Pallet Town"}, "error: subgoals must have 1 to 5 entries, got 6"),
    ("unknown check",
     '{"strategy":"s","subgoals":[{"text":"x","check":"note"}],"plan":["a"]}',
     {"Pallet Town"},
     "error: subgoal 1 check 'note' is not one of the allowed checks: reach_map, at, explored, reach_new_map, have_item, badge_count, talked_to, party_hp_full, battle_won, advisory"),
    ("call in check",
     '{"strategy":"s","subgoals":[{"text":"x","check":"reach_new_map()"}],"plan":["a"]}',
     {"Pallet Town"},
     "error: subgoal 1 check 'reach_new_map()' is not one of the allowed checks: reach_map, at, explored, reach_new_map, have_item, badge_count, talked_to, party_hp_full, battle_won, advisory"),
    ("arg inside check",
     '{"strategy":"s","subgoals":[{"text":"x","check":"reach_map(arg Viridian City)"}],"plan":["a"]}',
     {"Pallet Town"},
     "error: subgoal 1 check 'reach_map(arg Viridian City)' is not one of the allowed checks: reach_map, at, explored, reach_new_map, have_item, badge_count, talked_to, party_hp_full, battle_won, advisory"),
    ("note key in subgoal",
     '{"strategy":"s","subgoals":[{"text":"x","check":"reach_new_map","note":"hi"}],"plan":["a"]}',
     {"Pallet Town"},
     "error: subgoal 1 has unknown key 'note'; allowed keys are text, check, arg, target"),
    ("missing arg",
     '{"strategy":"s","subgoals":[{"text":"x","check":"have_item"}],"plan":["a"]}',
     {"Pallet Town"}, "error: subgoal 1 check have_item needs arg (item name)"),
    ("bad arg type",
     '{"strategy":"s","subgoals":[{"text":"x","check":"badge_count","arg":"two"}],"plan":["a"]}',
     {"Pallet Town"},
     "error: subgoal 1 check badge_count arg must be an integer, got 'two'"),
    ("extra arg",
     '{"strategy":"s","subgoals":[{"text":"x","check":"party_hp_full","arg":"now"}],"plan":["a"]}',
     {"Pallet Town"}, "error: subgoal 1 check party_hp_full takes no arg, got 'now'"),
    ("advisory with arg",
     '{"strategy":"s","subgoals":[{"text":"x","check":"advisory","arg":"now"}],"plan":["a"]}',
     {"Pallet Town"}, "error: subgoal 1 check advisory takes no arg, got 'now'"),
    ("unnamed reach_map",
     '{"strategy":"s","subgoals":[{"text":"x","check":"reach_map","arg":"Viridian City"}],"plan":["a"]}',
     {"Pallet Town"},
     "error: subgoal 1 check reach_map names 'Viridian City', but no in-game source has named it; use reach_new_map"),
    ("empty plan",
     '{"strategy":"s","subgoals":[{"text":"x","check":"reach_new_map"}],"plan":[]}',
     {"Pallet Town"}, "error: plan must have 1 to 5 entries, got 0"),
    ("six steps", ELEVEN_STEP_PLAN, {"Pallet Town"},
     "error: plan must have 1 to 5 entries, got 6"),
    ("bad plan step",
     '{"strategy":"s","subgoals":[{"text":"x","check":"reach_new_map"}],"plan":[3]}',
     {"Pallet Town"},
     "error: step 1 must be an object with do, optional target and done"),
    ("missing done",
     '{"strategy":"s","subgoals":[{"text":"x","check":"reach_new_map"}],'
     '"plan":[{"do":"walk north"}]}',
     {"Pallet Town"},
     "error: step 1 needs a done object like {\"check\": \"talked_to\", \"arg\": \"N1\"}"),
    ("bad step check",
     '{"strategy":"s","subgoals":[{"text":"x","check":"reach_new_map"}],'
     '"plan":[{"do":"walk north","done":{"check":"note"}}]}',
     {"Pallet Town"},
     "error: step 1 done check 'note' is not one of the allowed checks: reach_map, reach_new_map, have_item, talked_to, battle_won, at, explored"),
]

VALID_CALLS = [
    ("place walk", "free", "walk_to(6, 6)"),
    ("padded call", "free", "  \n walk_to (6, 6) \n"),
    ("named exit", "free", 'walk_to_map("Viridian City")'),
    ("bare exit", "free", "walk_to_map(Route 1)"),
    ("interact", "free", "interact()"),
    ("face", "free", "face(up)"),
    ("fight", "battle_menu", "fight(2)"),
    ("switch", "battle_menu", "switch(6)"),
    ("item named target", "battle_menu", 'use_item("POTION", "active")'),
    ("item default target", "battle_menu", 'use_item("POTION")'),
    ("item bare target", "battle_menu", "use_item(POTION, 2)"),
    ("run", "battle_menu", "run()"),
    ("advance", "dialogue", "advance()"),
    ("choose", "choice", "choose(no)"),
]

VALID_PLANS = [
    ("generic",
     plan_json("Explore safely and keep the party healthy.",
               [{"text": "Reach a place you have not visited",
                 "check": "reach_new_map"},
                {"text": "Have all party HP full", "check": "party_hp_full"}],
               ["Walk to the nearest unseen exit.",
                "Heal before the next battle."]),
     {"Pallet Town"}),
    ("named place",
     plan_json("Use the names the game has shown.",
               [{"text": "Reach the named town", "check": "reach_map",
                 "arg": "Pallet Town"},
                {"text": "Hold a potion", "check": "have_item", "arg": "POTION"},
                {"text": "Earn a badge", "check": "badge_count", "arg": 1},
                {"text": "Talk to the guide", "check": "talked_to",
                 "arg": "OLD MAN"},
                {"text": "Win a battle", "check": "battle_won"}],
               ["Explore.", "Fight."]),
     {"Pallet Town", "Viridian City"}),
    ("specific post-parcel", SPECIFIC_PLAN,
     {"Pallet Town", "Viridian City"}),
    ("advisory", ADVISORY_PLAN, {"Pallet Town"}),
    ("four steps", TEN_STEP_PLAN, {"Pallet Town"}),
]


def sample_plan(state: dict) -> Plan:
    plan = Plan(
        goal=GOAL,
        strategy=("Explore safely and keep the party healthy. Take the nearest "
                  "unseen exit and heal before a risky battle."),
        subgoals=[
            Subgoal("Reach a place you have not visited", "reach_new_map"),
            Subgoal("Earn a badge", "badge_count", 1),
            Subgoal("Have all party HP full", "party_hp_full"),
        ],
        steps=["Walk to the nearest unseen exit.", "Heal before the next battle."])
    plan.maps_at_plan = {state["map_name"]}
    return plan


def render_samples(emu: Emu) -> tuple[bool, list[str], list[str]]:
    ok = True
    chunks = []
    rows = []
    for name, kind in SAMPLES:
        emu.load_state(name)
        emu.step(4)
        state = read_state(emu)
        world = WorldMemory().update(state)
        journal = Journal()
        journal.add(state, 0)
        plan = sample_plan(state)
        ctx = CheckContext(state, world, maps_at_plan=plan.maps_at_plan)
        plan.refresh(ctx)
        obs = Observation.from_state(
            state, world, journal, 0, recent=RECENT,
            failures={"Viridian City": ["walk_to(0,0) blocked"]}, plan_obj=plan)
        rendered = obs.render()
        over = {block: tokens for block, tokens in rendered.block_tokens.items()
                if tokens > CAPS[block]}
        wanted = [signature(tool) for tool in obs.tools]
        schema_ok = all(sig in rendered.text for sig in wanted)
        good = (rendered.total_tokens <= TOTAL_CAP and not over
                and schema_ok and rendered.prompt_version == PROMPT_VERSION
                and "== CHECKLIST ==" in rendered.text)
        ok = ok and good
        rows.append((name, rendered))
        chunks.append(
            f"### {name} ({kind})\n"
            f"tokens {rendered.block_tokens} total {rendered.total_tokens}\n\n"
            f"{rendered.text}\n")
        print(f"{name:20} over={over} schema={schema_ok} good={good}")
        planner = obs.render_planner("start")
        over = {block: tokens for block, tokens in planner.block_tokens.items()
                if tokens > CAPS[block]}
        good = (planner.total_tokens <= TOTAL_CAP and not over
                and "Trigger: start" in planner.text
                and "== CHECKLIST ==" in planner.text
                and "set_target(" in planner.text
                and "== TARGET HISTORY ==" in planner.text
                and "what_changed" not in planner.text
                and "== REPLY SHAPE" not in planner.text)
        ok = ok and good
        chunks.append(
            f"### {name} ({kind}, planner, trigger start)\n"
            f"tokens {planner.block_tokens} total {planner.total_tokens}\n\n"
            f"{planner.text}\n")
        print(f"{name:20} planner over={over} good={good}")

    header = ["state                " + " ".join(
        f"{block:>9}" for block in BLOCKS) + "     total"]
    for name, rendered in rows:
        counts = [rendered.block_tokens.get(block, 0) for block in BLOCKS]
        header.append(f"{name:20} " + " ".join(
            f"{count:9d}" for count in counts)
            + f" {rendered.total_tokens:9d}")
    return ok, header, chunks


def check_schema() -> bool:
    ok = True
    print("tool schema against the callables:")
    for name, spec in TOOL_SPECS.items():
        function = (getattr(Navigator, name, None) or getattr(Tools, name, None)
                    or getattr(shop, name, None))
        if function is None:
            print(f"  {name:12} MISSING callable")
            ok = False
            continue
        params = [param for param in inspect.signature(function).parameters.values()
                  if param.name not in ("self", "emu")]
        required = [param for param in params
                    if param.default is inspect.Parameter.empty]
        spec_required = [param for param in spec["params"]
                         if not param.get("optional")]
        good = (len(params) == len(spec["params"])
                and len(required) == len(spec_required))
        ok = ok and good
        print(f"  {name:12} callable={len(params)} required={len(required)} "
              f"schema={len(spec['params'])}/{len(spec_required)} ok={good}")
    no_note = ("note" not in TOOL_SPECS and "note" not in TOOLS["free"]
               and not hasattr(Tools, "note") and not hasattr(Navigator, "note"))
    offered = set().union(*TOOLS.values())
    menu_ok = offered <= set(TOOL_SPECS)
    print(f"  no free-form note(): {no_note}; every offered tool has a spec: {menu_ok}")
    return ok and no_note and menu_ok


def check_calls(emu: Emu) -> bool:
    emu.load_state("route_00_bedroom")
    emu.step(4)
    state = read_state(emu)
    world = WorldMemory().update(state)
    print("\nvalid tool calls:")
    # The model executor chooses every free-movement call.
    ok = TOOLS["free"] == ["walk_to", "walk_to_map", "go_to", "talk_to",
                           "explore", "interact", "face", "close_menu",
                           "target_blocked"]
    for label, situation, text in VALID_CALLS:
        call, error = validate_tool_call(
            text, situation=situation, offered=TOOLS[situation],
            state=state if situation == "free" else None,
            world=world if situation == "free" else None)
        good = error is None and call is not None
        ok = ok and good
        shown = call.render() if call else ""
        print(f"  {label:20} {text.strip()!r:42} -> {shown!r} error={error!r} "
              f"ok={good}")
    print("\nmalformed tool calls (exact error strings):")
    print(f"  {'case':20} {'reply':34} {'error':<100} ok")
    for label, situation, offered, text, expected in MALFORMED_CALLS:
        call, error = validate_tool_call(
            text, situation=situation, offered=offered, state=state,
            world=world)
        good = call is None and error == expected
        ok = ok and good
        print(f"  {label:20} {text.strip()!r:34} {error!r:100} {good}")
        if not good:
            print(f"  {'':20} {'':34} expected {expected!r}")
    return ok


def check_plans() -> bool:
    ok = True
    print("\nvalid planner replies:")
    for label, text, named in VALID_PLANS:
        plan, error = validate_planner_output(text, named=named)
        good = error is None and plan is not None
        if good:
            if label == "specific post-parcel":
                good = (plan.strategy.startswith("Deliver OAK'S PARCEL")
                        and any(subgoal.check == "have_item"
                                and subgoal.arg == "OAK'S PARCEL"
                                for subgoal in plan.subgoals)
                        and any(subgoal.check == "talked_to"
                                and subgoal.arg == "PROF. OAK"
                                for subgoal in plan.subgoals))
            elif label == "advisory":
                good = any(subgoal.check == ADVISORY
                           for subgoal in plan.subgoals)
            elif label == "four steps":
                good = len(plan.steps) == 4
        ok = ok and good
        shown = (f"strategy={len(plan.strategy)}ch subgoals={len(plan.subgoals)} "
                 f"advisory={sum(1 for sg in plan.subgoals if sg.advisory)} "
                 f"steps={len(plan.steps)}" if plan else "no plan")
        print(f"  {label:22} {shown} error={error!r} ok={good}")
    print("\nmalformed planner replies (exact error strings):")
    print(f"  {'case':22} {'error':<120} ok")
    for label, text, named, expected in MALFORMED_PLANS:
        plan, error = validate_planner_output(text, named=named)
        good = plan is None and error == expected
        ok = ok and good
        print(f"  {label:22} {error!r:120} {good}")
        if not good:
            print(f"  {'':22} expected {expected!r}")
    return ok


def check_revisions() -> bool:
    """C3/C4: label targets and the stall revision fields."""
    print("\nplan labels and revisions:")
    labels = {"D1", "N1", "EN", "XS"}
    base = plan_json(
        "Reach the next area.",
        [{"text": "Explore the unseen north", "check": "reach_new_map",
          "target": "EN"}],
        [{"do": "go to the unseen north", "target": "EN",
          "done": {"check": "explored", "arg": "EN"}},
         {"do": "walk north", "done": {"check": "reach_new_map"}}])
    ok = True
    plan, error = validate_planner_output(base, named={"Pallet Town"},
                                          labels=labels)
    good = error is None and plan is not None and plan.subgoals[0].target == "EN"
    ok = ok and good
    print(f"  {'label target ok':22} {good} error={error!r}")
    bad = base.replace('"EN"', '"ZZ9"')
    plan, error = validate_planner_output(bad, named={"Pallet Town"},
                                          labels=labels)
    good = (plan is None and "not in POINTS" in error
            and "D1, EN, N1, XS" in error)
    ok = ok and good
    print(f"  {'unknown target':22} {good} {error!r}")
    stall = plan_json(
        "Reach the next area.",
        [{"text": "Explore the unseen north", "check": "reach_new_map"}],
        [{"do": "go to the unseen north", "target": "EN",
          "done": {"check": "explored", "arg": "EN"}},
         {"do": "walk north", "done": {"check": "reach_new_map"}}])
    plan, error = validate_planner_output(stall, named={"Pallet Town"},
                                          trigger="stall")
    good = plan is None and "what_changed" in error
    ok = ok and good
    print(f"  {'stall needs change':22} {good} {error!r}")
    changed = json.loads(stall)
    changed["what_changed"] = "go_to(EN) failed twice; walk north instead."
    changed["plan"] = [
        {"do": "talk to the person", "target": "N1",
         "done": {"check": "talked_to", "arg": "N1"}},
        {"do": "walk north", "done": {"check": "reach_new_map"}}]
    previous, _ = validate_planner_output(stall, named={"Pallet Town"})
    plan, error = validate_planner_output(json.dumps(changed),
                                          named={"Pallet Town"},
                                          trigger="stall", previous=previous)
    good = error is None and plan is not None and plan.what_changed
    ok = ok and good
    print(f"  {'stall with change':22} {good} error={error!r}")
    same = json.loads(stall)
    same["what_changed"] = "nothing really"
    plan, error = validate_planner_output(json.dumps(same),
                                          named={"Pallet Town"},
                                          trigger="stall", previous=previous)
    good = plan is None and "repeats the previous plan" in error
    ok = ok and good
    print(f"  {'stall unchanged':22} {good} {error!r}")
    return ok


def check_plan_shape(emu: Emu) -> tuple[bool, list[str]]:
    print("\nplan shape on real states:")
    ok = True
    chunks: list[str] = []

    emu.load_state("lab_parcel_received")
    emu.step(30)
    state = read_state(emu)
    world = WorldMemory().update(state)
    journal = Journal()
    journal.add(state, 0)
    plan, error = validate_planner_output(
        SPECIFIC_PLAN, named={"Pallet Town", "Viridian City"})
    plan.maps_at_plan = {state["map_name"]}
    plan.refresh(CheckContext(state, world, maps_at_plan=plan.maps_at_plan))
    obs = Observation.from_state(state, world, journal, 0, plan_obj=plan)
    rendered = obs.render()
    text = rendered.text
    parcel_done = "[done] Get OAK'S PARCEL" in text
    delivery = "[open] Deliver it to PROF. OAK" in text
    specific_ok = (error is None and "Deliver OAK'S PARCEL" in text
                   and parcel_done and delivery)
    ok = ok and specific_ok
    chunks.append(
        f"### lab_parcel_received (specific post-parcel plan)\n"
        f"tokens {rendered.block_tokens} total {rendered.total_tokens}\n\n"
        f"{rendered.text}\n")
    print(f"  specific post-parcel     strategy={len(plan.strategy)}ch "
          f"parcel done={parcel_done} delivery subgoal={delivery} "
          f"ok={specific_ok}")

    emu.load_state("debug_brock_done")
    emu.step(30)
    state = read_state(emu)
    world = WorldMemory().update(state)
    plan = Plan(goal=GOAL, strategy="Catch a Pidgey if one appears.",
                subgoals=[Subgoal("Catch a Pidgey", ADVISORY),
                          Subgoal("Earn a badge", "badge_count", 1)],
                steps=["Walk into the grass.", "Throw a ball."])
    ctx = CheckContext(state, world, maps_at_plan={state["map_name"]})
    newly = plan.refresh(ctx)
    advisory = plan.subgoals[0]
    hard = plan.subgoals[1]
    second = plan.refresh(ctx)
    obs = Observation.from_state(state, world, Journal(), 0, plan_obj=plan)
    rendered = obs.render()
    text = rendered.text
    advisory_ok = (
        not advisory.done
        and advisory.render() == "[advisory] Catch a Pidgey"
        and hard.done and newly == [hard] and second == []
        and "[advisory] Catch a Pidgey" in text
        and "[done] Earn a badge" in text
        and check_subgoal(advisory, ctx) is False)
    ok = ok and advisory_ok
    chunks.append(
        f"### debug_brock_done (advisory and hard subgoals)\n"
        f"tokens {rendered.block_tokens} total {rendered.total_tokens}\n\n"
        f"{rendered.text}\n")
    print(f"  advisory subgoal          never done={not advisory.done} "
          f"newly hard only={newly == [hard]} second refresh empty={not second} "
          f"ok={advisory_ok}")

    emu.load_state("route_00_bedroom")
    emu.step(4)
    state = read_state(emu)
    world = WorldMemory().update(state)
    plan10, error10 = validate_planner_output(TEN_STEP_PLAN,
                                              named={"Pallet Town"})
    plan10.maps_at_plan = {state["map_name"]}
    obs = Observation.from_state(state, world, Journal(), 0, plan_obj=plan10)
    text = obs.render().text
    all_rendered = all(step.do in text for step in plan10.steps)
    ten_ok = (error10 is None and len(plan10.steps) == 4 and all_rendered)
    ok = ok and ten_ok
    print(f"  four steps                steps="
          f"{len(plan10.steps) if plan10 else 0} "
          f"all rendered={all_rendered} ok={ten_ok}")

    _, error11 = validate_planner_output(ELEVEN_STEP_PLAN, named={"Pallet Town"})
    eleven_ok = error11 == "error: plan must have 1 to 5 entries, got 6"
    ok = ok and eleven_ok
    print(f"  six steps                 rejected={eleven_ok} error={error11!r}")
    return ok, chunks


def check_subgoals(emu: Emu) -> bool:
    print("\nsubgoal checks on real states:")
    ok = True

    emu.load_state("route_00_bedroom")
    emu.step(4)
    bedroom = read_state(emu)
    bedroom_world = WorldMemory().update(bedroom)
    bedroom_plan = sample_plan(bedroom)
    bedroom_ctx = CheckContext(bedroom, bedroom_world,
                               maps_at_plan=bedroom_plan.maps_at_plan)

    def run(label, state, world, check, arg, ctx, expected):
        subgoal = Subgoal(label, check, arg)
        result = check_subgoal(subgoal, ctx,
                               maps_at_plan=bedroom_plan.maps_at_plan)
        nonlocal ok
        good = result == expected
        ok = ok and good
        print(f"  {label:34} {check:16} arg={arg!r:18} -> {result} "
              f"(expected {expected}) ok={good}")

    run("start map is named", bedroom, bedroom_world, "reach_map",
        "Player's house 2F", bedroom_ctx, True)
    run("start map is not new", bedroom, bedroom_world, "reach_new_map",
        None, bedroom_ctx, False)
    run("no party yet", bedroom, bedroom_world, "party_hp_full",
        None, bedroom_ctx, False)
    run("no badge yet", bedroom, bedroom_world, "badge_count", 1,
        bedroom_ctx, False)
    run("no potion yet", bedroom, bedroom_world, "have_item", "POTION",
        bedroom_ctx, False)
    run("unmet guide", bedroom, bedroom_world, "talked_to", "GUIDE",
        bedroom_ctx, False)
    talked = CheckContext(bedroom, bedroom_world, talked_to={"GUIDE"},
                          maps_at_plan=bedroom_plan.maps_at_plan)
    run("met guide", bedroom, bedroom_world, "talked_to", "GUIDE", talked, True)
    won = CheckContext(bedroom, bedroom_world, battles_won=1,
                       maps_at_plan=bedroom_plan.maps_at_plan)
    run("one battle won", bedroom, bedroom_world, "battle_won", None, won, True)
    run("advisory never done", bedroom, bedroom_world, ADVISORY, None,
        bedroom_ctx, False)

    emu.load_state("pallet_town")
    emu.step(4)
    pallet = read_state(emu)
    pallet_world = WorldMemory().update(pallet)
    pallet_ctx = CheckContext(pallet, pallet_world,
                              maps_at_plan=bedroom_plan.maps_at_plan)
    run("new map reached", pallet, pallet_world, "reach_new_map", None,
        pallet_ctx, True)

    emu.load_state("debug_after_brock")
    emu.step(30)
    brock = read_state(emu)
    brock_world = WorldMemory().update(brock)
    brock_ctx = CheckContext(brock, brock_world,
                             maps_at_plan={brock["map_name"]})
    party_full = bool(brock["party"]) and all(
        mon["hp"] == mon["max_hp"] for mon in brock["party"])
    run("party HP state", brock, brock_world, "party_hp_full", None,
        brock_ctx, party_full)

    emu.load_state("debug_brock_done")
    emu.step(30)
    done = read_state(emu)
    done_world = WorldMemory().update(done)
    done_ctx = CheckContext(done, done_world,
                            maps_at_plan={done["map_name"]})
    run("one badge", done, done_world, "badge_count", 1, done_ctx, True)
    bag_names = [slot["name"] for pocket in done["bag"].values()
                 for slot in pocket if slot["quantity"] > 0]
    if bag_names:
        run("held item", done, done_world, "have_item", bag_names[0],
            done_ctx, True)
    done_full = bool(done["party"]) and all(
        mon["hp"] == mon["max_hp"] for mon in done["party"])
    run("battle-worn party", done, done_world, "party_hp_full", None,
        done_ctx, done_full)

    named = named_places(bedroom_world, None)
    print(f"  named places from visited maps: {sorted(named)}")
    emu.load_state("debug_after_brock")
    emu.step(30)
    state = read_state(emu)
    world = WorldMemory().update(state)
    journal = Journal()
    named = named_places(world, journal)
    named_ok = "Pewter City" in named or "Pewter Gym" in named
    ok = ok and named_ok
    print(f"  named places incl. visited: {sorted(named)} ok={named_ok}")
    return ok


class Tee:
    """Print to the terminal and keep a copy for the evidence file."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def main() -> None:
    emu = Emu(ROM, load_save=True, states_dir=STATES, strict=True)
    prompts_ok, table_lines, chunks = render_samples(emu)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(Tee(sys.stdout, buffer)):
        print("executor and planner token counts per block (characters/4):")
        for line in table_lines:
            print(line)
        print()
        schema_ok = check_schema()
        calls_ok = check_calls(emu)
        plans_ok = check_plans()
        shape_ok, shape_chunks = check_plan_shape(emu)
        subgoals_ok = check_subgoals(emu)
        revisions_ok = check_revisions()
        ok = (prompts_ok and schema_ok and calls_ok and plans_ok
              and shape_ok and subgoals_ok and revisions_ok)
        print(f"\nH4 prompts: {'PASS' if ok else 'FAIL'}")
    text = (f"prompt_version {PROMPT_VERSION}\ntotal cap {TOTAL_CAP}\n\n"
            + buffer.getvalue() + "\n\n"
            + "\n".join(chunks + shape_chunks))
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text)} chars)")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
