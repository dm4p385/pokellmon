"""Replay engine for synthetic battles: rebuild every step of a recorded battle.

Everything here reads and replays; it never calls a model, never writes under
states/ (except through explorer.cache by the callers) and never changes the
behaviour of spike/ or src/. The loops mirror the originals line for line so a
rebuilt battle reproduces the recorded outcome:

  replay_model_e5   spike/eval_battle_whole.py play_model, with the stored
                    actions and no provider (running out of stored actions is a
                    mismatch, not a model call)
  replay_policy     spike/battle_solver.py play_policy (random / rule / heal /
                    solver), one step per ``Battle.act``
  replay_sft        spike/gen_sft_battle.py replay_prompt: the stored replies
                    fed through the harness, prompts compared byte for byte

Each returns ``{"steps": [...], "result": {...}, "decisions": [...]}`` where the
steps are the data contract's ``Step`` dicts (without judgements), ``result`` is
the replayed aggregate (to verify against the recorded row) and ``decisions``
are sidecar records (step index, choices before, offered actions) that the
precompute and the judgement join use.

All replays run behind one lock: ``register(world)`` is a global registry and
the harness runs in a thread.
"""
from __future__ import annotations

import hashlib
import random
import threading
import time

from .. import paths  # noqa: F401  (sys.path for spike/ and src/)

import battle_solver as BS  # noqa: E402
import eval_battle_whole as EBW  # noqa: E402
import gen_sft_battle as GEN  # noqa: E402
from pokellmon.data import ITEMS, MOVES, SPECIES  # noqa: E402
from pokellmon.progress import OUTCOME_WORDS  # noqa: E402
from pokellmon.sim import battle as sim  # noqa: E402
from pokellmon.sim.game import SimEpisodeEnd, SimUnsupported  # noqa: E402
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402
from pokellmon.state import status_label  # noqa: E402

LOCK = threading.RLock()

MENU_SITUATIONS = ("battle_menu", "battle_moves")


# -- state snapshots (by value) -------------------------------------------------

def _status(mon, status1=None) -> str | None:
    label = status_label(mon.status if status1 is None else status1)
    return None if label == "OK" else label.lower()


def mon_json(mon, status1=None) -> dict:
    moves = []
    for slot, move in enumerate(mon.moves):
        data = MOVES[move]
        moves.append({"name": data["name"], "pp": mon.pp[slot],
                      "max_pp": sim.max_pp(mon, slot), "type": data["type"],
                      "power": data["power"]})
    out = {"species": mon.name, "level": mon.level, "hp": mon.hp,
           "max_hp": mon.stats["max_hp"], "moves": moves}
    status = _status(mon, status1)
    if status:
        out["status"] = status
    return out


def spec_json(spec: dict) -> dict:
    """A stored mon spec (scenario['player'][i]) as a Mon, no battle needed."""
    return mon_json(GEN.mon_from(spec))


def bag_json(bag: dict) -> list[dict]:
    return [{"name": ITEMS[int(item)], "count": count}
            for item, count in sorted(bag.items(), key=lambda kv: int(kv[0]))
            if count]


def battle_state(battle, scenario: dict, turn: int, log: list[str],
                 outcome: str | None = None) -> dict:
    def side(name, party, active, side_index):
        mons = []
        for i, mon in enumerate(party):
            status1 = battle.active[side_index].status1 if i == active else None
            mons.append(mon_json(mon, status1))
        return {"name": name, "active": active, "party": mons}

    foe = (f"{GEN.TRAINER_CLASS_NAME} {scenario['trainer_name']}"
           if scenario.get("trainer") else "wild")
    state = {"kind": "battle", "turn": turn,
             "player": side("you", battle.party, battle.active_index[0], 0),
             "enemy": side(foe, battle.enemy_party, battle.active_index[1], 1),
             "bag": bag_json(battle.bag), "log": list(log)}
    if outcome:
        state["outcome"] = outcome
    return state


# -- what the screen shows ---------------------------------------------------------

def screen_text(battle, game_state: dict | None, scenario: dict, page_text=None,
                kind: str = "menu") -> str:
    """What a human would see: the text box, both HUDs, the menu. The simulator
    has no pixel renderer, so this is composed from its state and text box."""
    lines = []
    text = page_text if page_text else (game_state or {}).get("text")
    if text:
        lines.append("TEXT BOX: " + str(text).replace("\n", " / "))
    me = battle.active[0].mon
    foe = battle.active[1].mon
    status = _status(me, battle.active[0].status1)
    lines.append(f"YOUR HUD: {me.name} Lv{me.level} HP {me.hp}/{me.stats['max_hp']}"
                 + (f" [{status.upper()}]" if status else ""))
    pct = 100 * foe.hp // max(1, foe.stats["max_hp"])
    fstatus = _status(foe, battle.active[1].status1)
    lines.append(f"FOE HUD: {foe.name} Lv{foe.level} (HP bar about {pct}%)"
                 + (f" [{fstatus.upper()}]" if fstatus else ""))
    if kind == "menu":
        lines.append("MENU: FIGHT / BAG / POKEMON / RUN"
                     + ("" if not scenario.get("trainer") else "  (trainer battle: RUN is refused)"))
        lines.append("MOVES (PP shown for the highlighted move): "
                     + ", ".join(MOVES[m]["name"] for m in me.moves))
    elif kind == "party":
        lines.append("PARTY SCREEN: " + "; ".join(
            f"{m.name} Lv{m.level} HP {m.hp}/{m.stats['max_hp']}" for m in battle.party))
    return "\n".join(lines)


def action_label(action: str, battle_like_party: list[dict]) -> str:
    """Plain words for an action id (fight:1, switch:2, item:POTION[:n], run)."""
    kind, _, rest = action.partition(":")
    mons = battle_like_party
    if kind == "fight":
        return f"fight({rest})"
    if kind == "switch":
        return f"switch({rest})"
    if kind == "item":
        name, _, target = rest.partition(":")
        return f"use_item {name}" + (f" on party slot {target}" if target else "")
    return action + ("()" if action == "run" else "")


# -- hidden inputs --------------------------------------------------------------------

HIDDEN_PROMPT_CONTEXT = {
    "label": "Prompt: overworld context",
    "value": "The prompt also carries Location, a map grid, a CHECKLIST and the goal. A standalone "
             "battle sits in a stub room ('Player's house 1F'), so this is filler: a real battle "
             "screen shows none of it and it does not bear on the decision."}


def hidden_for_model(battle, scenario: dict, prompt: str | None) -> list[dict]:
    foe = battle.active[1].mon
    pct = 100 * foe.hp // max(1, foe.stats["max_hp"])
    hidden = [
        {"label": "Prompt: foe HP as a whole percent",
         "value": f"The prompt gives 'HP {pct}%' (exact: {foe.hp}/{foe.stats['max_hp']}). "
                  "The screen shows a 48-pixel HP bar, so a player reads about the same."},
        dict(HIDDEN_PROMPT_CONTEXT),
        {"label": "Simulator knows, the model was not given",
         "value": "the foe's moves and PP"
                  + (f", its {len(battle.enemy_party) - 1} other party mon(s)"
                     if len(battle.enemy_party) > 1 else "")
                  + ", the foe's exact HP and the RNG stream."},
    ]
    return hidden


def hidden_for_solver(battle, draws: int, depth: int) -> list[dict]:
    return [
        {"label": "Solver: future RNG (clairvoyance)",
         "value": f"For each of {draws} paired RNG draws the solver plays the battle forward in the "
                  f"simulator (depth {depth}) and keeps the best leaf policy per draw, i.e. it picks "
                  "with knowledge of that draw's outcome. A player cannot do this: values are optimistic."},
        {"label": "Solver: full battle state",
         "value": "It sees the foe's exact HP, moves, PP and remaining party, which the screen does not show."},
    ]


def hidden_for_policy(arm: str, battle) -> list[dict]:
    if arm == "random":
        return [{"label": "Random arm", "value": "Picks uniformly among the offered actions; sees nothing."}]
    if arm == "heal":
        return [{"label": "Heal rule", "value": "Reads only your active mon's HP and the bag, then the "
                 "scripted move rule; nothing hidden."}]
    return [{"label": "Rule arm", "value": "oracle.rule_battle on the party and the foe's name, level "
             "and HP percent: what the screen shows; nothing hidden."}]


# -- shared bits ------------------------------------------------------------------------

class ActLog:
    """Wraps ``Battle.act`` to record each (choice, returned text lines)."""

    def __init__(self, battle) -> None:
        self.battle = battle
        self.calls: list[tuple[str, list[str]]] = []
        self._act = battle.act

    def __enter__(self) -> "ActLog":
        self.battle.act = self.act
        return self

    def __exit__(self, *exc) -> None:
        self.battle.act = self._act

    def act(self, choice: str):
        lines = self._act(choice)
        self.calls.append((choice, list(lines)))
        return lines

    @property
    def choices(self) -> list[str]:
        return [choice for choice, _ in self.calls]


def lines_text(lines: list[str]) -> str:
    return "\n".join(line.replace("\\p", "\n").replace("\\n", " ") for line in lines)


def situation_word(situation: str, battle) -> str:
    if situation in MENU_SITUATIONS:
        prompt = getattr(battle, "prompt", None)
        return {"next": "yes/no: use next mon?", "shift": "yes/no: change mon?",
                "send_out": "party screen"}.get(prompt, "text advance")
    return {"party_menu": "party screen (send-out)", "choice": "yes/no box"}.get(situation, situation)


def _step(i: int, t_label: str, role: str, decision: bool, prompt, prompt_missing,
          screen: str, reply: dict, result_text: str, events: list, state: dict,
          hidden: list, source: dict) -> dict:
    step = {"i": i, "t_label": t_label, "role": role, "decision": decision,
            "seen": {"prompt": prompt, "screen_text": screen}, "reply": reply,
            "result": {"text": result_text, "events": events}, "state": state,
            "hidden": hidden, "source": source}
    if prompt_missing:
        step["seen"]["prompt_missing"] = prompt_missing
    return step


def _reply(raw, parsed, valid, error=None, reasoning=None, reasoning_missing=None) -> dict:
    out = {"raw": raw, "reasoning": reasoning, "parsed": parsed, "valid": valid}
    if reasoning is None and reasoning_missing:
        out["reasoning_missing"] = reasoning_missing
    if error:
        out["error"] = error
    return out


def _page_text(game) -> str | None:
    """The full text of the page being typed (state()['text'] is the typed part)."""
    page = getattr(game, "battle_page", None)
    return getattr(page, "text", None) if page is not None else None


def sha16(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _fought_hp(game_or_battle_party, fought: set, hp_at_start: list[int]) -> float:
    hp = sum(game_or_battle_party[i].hp for i in fought if i < len(game_or_battle_party)) if fought else 0
    base = sum(hp_at_start[i] for i in fought if i < len(hp_at_start)) if fought else 0
    return round(min(1.0, hp / base), 6) if base else 0.0


# -- E5 model arms: the harness loop with stored actions ------------------------------------

def replay_model_e5(scenario: dict, stored: list[dict], source_file: str,
                    max_turns: int = EBW.MAX_MODEL_TURNS) -> dict:
    """Mirror of ``eval_battle_whole.play_model`` with the stored decision rows.

    ``stored`` are the kind=decision rows of this seed and sample, in order.
    Running out of rows is reported (``ran_out``), never answered by a model.
    """
    seed = scenario["seed"]
    with LOCK:
        world = generate_world(seed)
        register(world)
        sim_runner = game = None
        fought: set[int] = set()
        hp_at_start: list[int] = []
        items = invalid = turns = index = 0
        error, outcome = "", "unfinished"
        ran_out = False
        steps: list[dict] = []
        sidecar: list[dict] = []
        prompt_matches = [0, 0]
        battle_ref = None
        started = time.monotonic()
        log = ActLog.__new__(ActLog)
        try:
            sim_runner, game = GEN.open_runner(scenario, world, max_turns=max_turns, battle_stall=False)
            battle_ref = game.battle
            hp_at_start = [mon.hp for mon in game.mons]
            with ActLog(game.battle) as log:
                turn = sim_runner.next_turn()
                previous_lines: list[str] = list(battle_ref.opening_lines)
                while turn["kind"] == "executor":
                    st = game.state()
                    situation = st["situation"]
                    decision = GEN.normal_decision(game, situation)
                    action, row = None, None
                    raw_reply = parsed_note = None
                    if decision:
                        fought.add(game.battle.active_index[0])
                        if index >= len(stored):
                            ran_out = True
                            break
                        row = stored[index]
                        action = row["action"]
                        raw_reply = row.get("reply")
                        invalid += action is None
                    prefix = log.choices[:]
                    n_calls = len(log.calls)
                    prompt = turn["prompt"]
                    fallback = None
                    if action is None:
                        feed = GEN.scripted_reply(game, situation)
                        if decision:
                            fallback = ("the reply was not a valid offered action: the scripted rule "
                                        "answered instead (counted as invalid)")
                    else:
                        try:
                            feed = GEN.checked_label(action, situation)
                        except RuntimeError as exc:
                            feed = GEN.scripted_reply(game, situation)
                            invalid += 1
                            fallback = f"the action was not accepted now ({exc}); the scripted rule answered"
                    if feed.startswith("use_item"):
                        items += 1
                    state_before = battle_state(game.battle, scenario, len(log.calls), previous_lines)
                    page = _page_text(game)
                    kind = "party" if situation == "party_menu" else "menu"
                    screen = screen_text(game.battle, st, scenario, page, kind)
                    if decision:
                        sha_ok = row.get("prompt_sha") == sha16(prompt)
                        prompt_matches[0] += sha_ok
                        prompt_matches[1] += 1
                        events = []
                        if fallback:
                            events.append({"type": "fallback", "text": fallback})
                        events.append({"type": "harness", "text": f"harness executed: {feed}"})
                        reply = _reply(raw_reply, action, action is not None and fallback is None,
                                       error=fallback, reasoning_missing=
                                       "not recorded: this run had thinking off")
                        step = _step(len(steps), f"decision {index + 1}", "battle", True, prompt,
                                     None if sha_ok else
                                     "rebuilt at HEAD; its hash differs from the recorded prompt_sha "
                                     f"{row.get('prompt_sha')}, so this is not byte-exact",
                                     screen, reply, "", events, state_before,
                                     hidden_for_model(game.battle, scenario, prompt),
                                     {"file": source_file,
                                      "rows": f"seed={seed}, kind=decision, index={row.get('index')}",
                                      "commit": row.get("commit")})
                        sidecar.append({"step": len(steps), "index": index, "prefix": prefix,
                                        "actions": row.get("actions"), "recorded_sha": row.get("prompt_sha"),
                                        "sha_ok": sha_ok, "action": action})
                        index += 1
                    else:
                        step = _step(len(steps), f"scripted: {situation_word(situation, game.battle)}",
                                     "scripted", False, None,
                                     "scripted turn: the harness answers it by rule, the model is not asked",
                                     screen, _reply(feed, feed, True), "",
                                     [{"type": "scripted", "text": f"scripted answer: {feed}"}],
                                     state_before, [], {"file": source_file, "rows": f"seed={seed}, scripted turn"})
                    steps.append(step)
                    sim_runner.apply_executor_reply(feed)
                    turns += 1
                    new_lines = [line for _, lines in log.calls[n_calls:] for line in lines]
                    if new_lines:
                        step["result"]["text"] = lines_text(new_lines)
                        previous_lines = new_lines
                    if game.battle is None:
                        outcome = OUTCOME_WORDS.get(game.battle_outcome, "unknown")
                        break
                    turn = sim_runner.next_turn()
        except (SimUnsupported, SimEpisodeEnd) as exc:
            error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001 - mirrors play_model: one battle, recorded
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if sim_runner is not None:
                sim_runner.close()
            unregister(world)
        hp = _fought_hp(game.mons, fought, hp_at_start) if game is not None else 0.0
        won = outcome in ("won", "caught")
        result = {"outcome": outcome, "won": won, "fought_hp": hp, "items": items, "turns": turns,
                  "invalid": invalid, "decisions": index, "error": error}
        steps.append(_closing_step(len(steps), battle_ref, scenario, steps, log, result, ran_out,
                                   source_file))
        return {"steps": steps, "result": result, "decisions": sidecar, "ran_out": ran_out,
                "prompt_matches": prompt_matches, "seconds": round(time.monotonic() - started, 2)}


def _closing_step(i, battle, scenario, steps, log, result, ran_out, source_file) -> dict:
    last_lines = []
    if steps and steps[-1]["result"]["text"]:
        last_lines = steps[-1]["result"]["text"].split("\n")
    state = battle_state(battle, scenario, len(log.calls) if log is not None and hasattr(log, "calls") else 0,
                         last_lines, result["outcome"] if result["outcome"] != "unfinished" else None)
    note = result["outcome"]
    if result.get("error"):
        note += f" ({result['error']})"
    if ran_out:
        note = "replay stopped: the recorded decisions ran out before the battle ended"
    return _step(i, "battle over" if not ran_out else "replay stopped", "auto", False, None,
                 "closing state: no turn follows",
                 "", _reply(None, None, None), "", [{"type": "outcome", "text": note}], state, [],
                 {"file": source_file, "rows": f"seed={scenario['seed']}, kind=battle"})


# -- calibration and solver arms: play_policy with a step per act ----------------------------

def replay_policy(scenario: dict, policy: str, solver_trace: list[dict] | None = None,
                  draws: int = BS.DRAWS, depth: int = BS.DEPTH, max_decisions: int = 40,
                  source_file: str = "") -> dict:
    """Mirror of ``battle_solver.play_policy`` emitting one step per act.

    ``policy`` is battle_solver's: random / greedy (the rule) / heal / solver.
    For solver, ``solver_trace`` holds the solver's recorded valuation per
    decision (precomputed); without it the solver arm cannot be replayed.
    """
    arm = {"random": "random", "greedy": "rule", "heal": "heal", "solver": "solver"}[policy]
    seed = scenario["seed"]
    with LOCK:
        battle = GEN.build_battle(scenario)
        hp_at_start = [mon.hp for mon in battle.party]
        walk = BS._Walk(battle)
        walk.fought.add(battle.active_index[0])
        prefix: list[str] = []
        pstate = BS._PolicyState()
        rng = random.Random(scenario.get("battle_seed", 0))
        decisions = unsupported = dec_count = 0
        error = ""
        steps: list[dict] = []
        sidecar: list[dict] = []
        previous_lines = list(battle.opening_lines)
        src = {"file": source_file, "rows": f"seed={seed}, arm={arm} (replayed)"}
        trace_missing = False

        def do_act(choice: str, decision: bool, record: dict | None, prompt) -> None:
            """BS._act, keeping the returned battle text and a step."""
            nonlocal previous_lines, dec_count
            state = battle_state(battle, scenario, walk.acts, previous_lines)
            screen = screen_text(battle, None, scenario, None,
                                 "party" if (prompt == "send_out") else "menu")
            aid = GEN.action_id(choice)
            hidden = []
            if decision:
                dec_count += 1
                hidden = (hidden_for_solver(battle, draws, depth) if arm == "solver"
                          else hidden_for_policy(arm, battle))
            step = _step(len(steps), f"decision {dec_count}" if decision else
                         f"scripted: {battle_prompt_word(battle, prompt)}",
                         "battle" if decision else "scripted", decision, None,
                         "not a language model: this arm plays the simulator's battle directly, so it "
                         "is never shown a prompt" if decision else
                         "scripted turn: answered by the rule, no prompt",
                         screen, _reply(aid, aid, True), "", [], state, hidden, src)
            step["_actions"] = [GEN.action_id(c) for c in battle.choices()]
            # BS._act: items and the fought set move before the act, the act count after
            if choice.startswith("item:"):
                walk.items += 1
            walk.fought.add(battle.active_index[0])
            lines = battle.act(choice)
            walk.acts += 1
            walk.fought.add(battle.active_index[0])
            step["result"]["text"] = lines_text(lines)
            steps.append(step)
            previous_lines = list(lines)
            if record is not None:
                record["step"] = len(steps) - 1
                sidecar.append(record)

        try:
            while battle.outcome is None and walk.acts < BS.MAX_TURNS:
                # BS._to_menu(walk, log=prefix): answer prompts with the rule
                n = 0
                while battle.outcome is None and battle.prompt is not None and n < BS.MAX_PROMPT_STEPS:
                    choice = GEN.rule_choice(battle)
                    if choice is None:
                        break
                    do_act(choice, False, None, battle.prompt)
                    prefix.append(choice)
                    n += 1
                if battle.outcome is not None:
                    break
                entry = None
                if policy == "solver" and decisions < max_decisions and BS._is_menu(battle):
                    if solver_trace is None or decisions >= len(solver_trace):
                        trace_missing = True
                        break
                    entry = solver_trace[decisions]
                    offered = [GEN.action_id(c) for c in battle.choices()]
                    if entry.get("actions") != offered:
                        error = "TRACE_MISMATCH"
                        trace_missing = True
                        break
                    if "best" not in entry or entry.get("unsupported"):
                        choice = GEN.rule_choice(battle)
                        unsupported += 1
                    else:
                        choice = next(c for c in battle.choices() if GEN.action_id(c) == entry["best"])
                    decisions += 1
                elif policy == "random" and BS._is_menu(battle):
                    choice = rng.choice(list(battle.choices()))
                else:
                    choice = BS.POLICIES.get(policy, BS._greedy)(battle, pstate)
                    if choice is None:
                        choice = GEN.rule_choice(battle)
                if choice is None:
                    error = "the battle waits on nothing"
                    break
                is_decision = BS._is_menu(battle)
                record = None
                if is_decision:
                    record = {"index": dec_count, "prefix": list(prefix),
                              "actions": [GEN.action_id(c) for c in battle.choices()], "solver": entry}
                do_act(choice, is_decision, record, battle.prompt)
                prefix.append(choice)
        except (sim.Refused, ValueError, IndexError, SimUnsupported) as exc:
            error = f"{type(exc).__name__}: {str(exc)[:120]}"
        hp = sum(battle.party[i].hp for i in walk.fought)
        base = sum(hp_at_start[i] for i in walk.fought)
        result = {"outcome": battle.outcome or ("error" if error else "unfinished"),
                  "won": battle.outcome == "won",
                  "fought_hp": min(1.0, hp / base) if base else 0.0, "items": walk.items,
                  "turns": walk.acts, "decisions": decisions, "unsupported": unsupported,
                  "error": error}
        steps.append(_step(len(steps), "battle over", "auto", False, None, "closing state: no turn follows",
                           "", _reply(None, None, None), "",
                           [{"type": "outcome", "text": result["outcome"] + (f" ({error})" if error else "")}],
                           battle_state(battle, scenario, walk.acts, previous_lines, battle.outcome), [], src))
        return {"steps": steps, "result": result, "decisions": sidecar, "trace_missing": trace_missing}


def battle_prompt_word(battle, prompt) -> str:
    return {"next": "yes/no: use next mon?", "shift": "yes/no: change mon?",
            "send_out": "send-out (party screen)", None: "forced choice"}.get(prompt, str(prompt))


# -- solver arm trace (used by the precompute and by tests) -----------------------------------

def solver_trace_run(scenario: dict, draws: int = BS.DRAWS, depth: int = BS.DEPTH,
                     max_decisions: int = 40, on_decision=None) -> dict:
    """Play the solver arm exactly as ``play_policy(.., 'solver')`` does, keeping
    every decision's valuation. Returns {'result': aggregate, 'trace': [...]}.

    This is a copy of play_policy's loop (play_policy discards the valuations);
    ``result`` must equal the aggregate play_policy returns for the same
    scenario (checked by the precompute against the stored seed files).
    """
    battle = GEN.build_battle(scenario)
    hp_at_start = [mon.hp for mon in battle.party]
    walk = BS._Walk(battle)
    walk.fought.add(battle.active_index[0])
    prefix: list[str] = []
    pstate = BS._PolicyState()
    decisions = unsupported = 0
    error = ""
    trace: list[dict] = []
    try:
        while battle.outcome is None and walk.acts < BS.MAX_TURNS:
            BS._to_menu(walk, log=prefix)
            if battle.outcome is not None:
                break
            if decisions < max_decisions and BS._is_menu(battle):
                started = time.monotonic()
                result = BS.solve_state(scenario, prefix, draws=draws, depth=depth, policies=BS.PORTFOLIO)
                entry = {"index": decisions, "actions": [GEN.action_id(c) for c in battle.choices()],
                         "prefix_len": len(prefix), "draws": draws, "depth": depth,
                         "policies": list(BS.PORTFOLIO), "secs": round(time.monotonic() - started, 3)}
                if "best" not in result:
                    choice = GEN.rule_choice(battle)
                    unsupported += 1
                    entry["unsupported"] = result.get("unsupported", "no best")
                else:
                    choice = next(c for c in battle.choices() if GEN.action_id(c) == result["best"])
                    entry |= slim_solve(result)
                decisions += 1
                trace.append(entry)
                if on_decision:
                    on_decision(entry)
            else:
                choice = BS.POLICIES.get("solver", BS._greedy)(battle, pstate)
                if choice is None:
                    choice = GEN.rule_choice(battle)
            if choice is None:
                error = "the battle waits on nothing"
                break
            BS._act(walk, choice)
            prefix.append(choice)
    except (sim.Refused, ValueError, IndexError, SimUnsupported) as exc:
        error = f"{type(exc).__name__}: {str(exc)[:120]}"
    hp = sum(battle.party[i].hp for i in walk.fought)
    base = sum(hp_at_start[i] for i in walk.fought)
    return {"result": {"outcome": battle.outcome or ("error" if error else "unfinished"),
                       "won": battle.outcome == "won",
                       "fought_hp": min(1.0, hp / base) if base else 0.0, "items": walk.items,
                       "turns": walk.acts, "decisions": decisions, "unsupported": unsupported,
                       "error": error},
            "trace": trace}


def slim_solve(result: dict) -> dict:
    """The parts of a solve_state result worth keeping (no per-draw rows)."""
    scores = {a: dict(s, win_rate=round(s["wins"] / max(1, s["draws"]), 4)) for a, s in result["scores"].items()}
    return {"scores": scores, "rank": result["rank"], "best": result["best"], "wrong": result["wrong"],
            "informative": result["informative"]}


# -- SFT sets: replay_prompt with a step per harness turn ------------------------------------

SFT_WORLDGEN_VERSION = 1
CONTINUE_STEPS = 120   # scripted turns replayed after the last recorded reply


def replay_sft(scenario: dict, decisions: list[dict], source_file: str,
               worldgen_version: int = SFT_WORLDGEN_VERSION) -> dict:
    """Rebuild a stored SFT battle: feed the recorded replies, compare each
    decision's prompt with the stored one byte for byte.

    How the dataset was written (gen_sft_battle.play_solver_seed): the solver
    labels EVERY menu decision (up to 8) and the battle follows the label, but
    only INFORMATIVE decisions are written. So ``replies_before`` holds the
    labels of unstored decisions too, and the decision counter (``index``) skips
    them. Those turns are rebuilt here as decisions without a stored prompt or
    values. After the last recorded reply the replay goes on with the scripted
    rule's replies (what the generator did on non-decision turns) until the next
    decision (its label was not stored), the battle ends, or the simulator
    refuses.

    The prompt carries the stub world of ``generate_world(seed)``. The SFT
    battle sets were written before worldgen version 2, so version 1 is what
    reproduces their prompts byte for byte (version 2 changes only the stub
    room's name and map: verified on both datasets)."""
    seed = scenario["seed"]
    decisions = sorted(decisions, key=lambda r: r["index"])
    replies = list(decisions[-1]["replies_before"]) + [decisions[-1]["raw"]] if decisions else []
    with LOCK:
        world = generate_world(seed, worldgen_version=worldgen_version)
        register(world)
        steps: list[dict] = []
        sidecar: list[dict] = []
        checks = {"prompt_ok": 0, "prompt_total": 0, "index_ok": 0, "index_total": 0}
        error = ""
        cur_pos = None
        end = {"kind": "recorded replies used up"}
        sim_runner = game = battle_ref = None
        log = None
        by_len = {len(r["replies_before"]): r for r in decisions}
        dec_i = 0
        try:
            sim_runner, game = GEN.open_runner(scenario, world)
            battle_ref = game.battle
            with ActLog(game.battle) as log:
                turn = sim_runner.next_turn()
                previous_lines = list(battle_ref.opening_lines)
                position = 0
                while True:
                    cur_pos = position
                    continuing = position >= len(replies)
                    if continuing and position - len(replies) >= CONTINUE_STEPS:
                        end = {"kind": "step limit", "text": f"replay stopped after {CONTINUE_STEPS} scripted turns"}
                        break
                    if turn["kind"] != "executor":
                        end = {"kind": "planner" if turn["kind"] == "planner" else turn["kind"],
                               "text": f"the harness handed the turn to its {turn['kind']}"}
                        if not continuing:
                            error = f"turn {turn['kind']} before reply {position}"
                        break
                    st = game.state()
                    situation = st["situation"]
                    decision = GEN.normal_decision(game, situation)
                    row = by_len.get(position) if not continuing else None
                    if continuing and decision:
                        end = {"kind": "next decision not stored",
                               "text": "the next decision's label was not stored (it was not informative, or "
                                       "the cap was reached), so the replay cannot go on"}
                        break
                    n_calls = len(log.calls)
                    prefix = log.choices[:]
                    page = _page_text(game)
                    kind = "party" if situation == "party_menu" else "menu"
                    screen = screen_text(game.battle, st, scenario, page, kind)
                    state_before = battle_state(game.battle, scenario, len(log.calls), previous_lines)
                    if continuing:
                        reply = GEN.scripted_reply(game, situation)
                    else:
                        reply = replies[position]
                        if (position == len(replies) - 1 and row is not None
                                and row["raw"].split("(")[0] not in ("fight", "run", "switch")):
                            # the generator feeds only fight/run/switch labels; an item label (no BAG
                            # screen) continues with the rule, and the last reply is not stored
                            reply = GEN.scripted_reply(game, situation)
                    if decision:
                        offered = [GEN.action_id(c) for c in game.battle.choices()]
                        parsed = GEN.label_action(reply)
                        if row is not None:
                            checks["prompt_total"] += 1
                            ok = turn["prompt"] == row["prompt"]
                            checks["prompt_ok"] += ok
                            checks["index_total"] += 1
                            checks["index_ok"] += row["index"] == dec_i
                            step = _step(len(steps), f"decision {dec_i + 1}", "battle", True, row["prompt"],
                                         None if ok else "the stored prompt is shown; the replay rendered a "
                                         "different one at HEAD", screen,
                                         _reply(row["raw"], row["action"], True), "", [], state_before,
                                         hidden_for_solver(game.battle, row["solver"]["draws"],
                                                           row["solver"]["depth"]) +
                                         [dict(HIDDEN_PROMPT_CONTEXT, label="Label source: prompt context")],
                                         {"file": source_file,
                                          "rows": f"seed={seed}, kind=decision, index={row['index']}"})
                            if reply != row["raw"]:
                                step["result"]["events"].append({
                                    "type": "harness",
                                    "text": f"the label {row['raw']} is an item (the BAG screen is not ported), so the "
                                            f"generator carried on with the rule's move: {reply}"})
                            sidecar.append({"step": len(steps), "index": row["index"], "prefix": prefix,
                                            "actions": row["actions"], "row": row, "offered": offered})
                        else:
                            step = _step(len(steps), f"decision {dec_i + 1} (not stored)", "battle", True,
                                         turn["prompt"],
                                         "this decision was labelled but not informative, so the dataset did not "
                                         "store its prompt or values: the prompt shown is the replay's rebuild",
                                         screen, _reply(reply, parsed, True), "", [], state_before,
                                         hidden_for_solver(game.battle, 200, 2) +
                                         [dict(HIDDEN_PROMPT_CONTEXT, label="Label source: prompt context")],
                                         {"file": source_file, "rows": f"seed={seed}, decision {dec_i} not stored "
                                          "(not informative)"})
                        dec_i += 1
                    else:
                        step = _step(len(steps),
                                     f"scripted: {situation_word(situation, game.battle)}", "scripted",
                                     False, None,
                                     "scripted turn: the generator's rule answered it, no model was asked",
                                     screen, _reply(reply, reply, True), "",
                                     [{"type": "scripted", "text": f"scripted answer: {reply}"}],
                                     state_before, [], {"file": source_file, "rows": f"seed={seed}, scripted turn"})
                    steps.append(step)
                    sim_runner.apply_executor_reply(reply)
                    position += 1
                    new_lines = [line for _, lines in log.calls[n_calls:] for line in lines]
                    if new_lines:
                        step["result"]["text"] = lines_text(new_lines)
                        previous_lines = new_lines
                    if game.battle is None:
                        end = {"kind": "battle over", "outcome": game.battle_outcome,
                               "text": f"battle over: {OUTCOME_WORDS.get(game.battle_outcome, 'unknown')}"}
                        break
                    if dec_i >= GEN.SOLVER_MAX_DECISIONS:  # the generator's own cap, checked after each reply
                        end = {"kind": "decision cap",
                               "text": f"decision cap: the generator labels at most {GEN.SOLVER_MAX_DECISIONS} "
                                       "decisions per battle and stops after the last one's reply"}
                        break
                    turn = sim_runner.next_turn()
        except (SimUnsupported, SimEpisodeEnd) as exc:
            error = f"{type(exc).__name__}: {exc}"
            end = {"kind": "refused", "text": error}
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            end = {"kind": "error", "text": error}
        finally:
            if sim_runner is not None:
                sim_runner.close()
            unregister(world)
        result = {"decisions": dec_i, "stored": len(decisions), "turns": len(steps),
                  "error": error, "error_position": cur_pos if error else None, "n_replies": len(replies),
                  "end": end, "prompt_ok": checks["prompt_ok"], "prompt_total": checks["prompt_total"],
                  "index_ok": checks["index_ok"], "index_total": checks["index_total"]}
        if battle_ref is not None:
            steps.append(_step(len(steps), "recording ends", "auto", False, None, "closing state: no turn follows",
                               "", _reply(None, None, None), "",
                               [{"type": "outcome", "text": end.get("text", end["kind"])}],
                               battle_state(battle_ref, scenario, len(log.calls) if log else 0,
                                            steps[-1]["result"]["text"].split("\n") if steps else [],
                                            OUTCOME_WORDS.get(getattr(game, "battle_outcome", 0))
                                            if end["kind"] == "battle over" else None),
                               [], {"file": source_file, "rows": f"seed={seed}"}))
        return {"steps": steps, "result": result, "decisions": sidecar, "checks": checks}
