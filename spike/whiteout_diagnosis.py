"""Whiteout diagnosis: why synthetic episodes end with the party fainted.

    .venv/bin/python spike/whiteout_diagnosis.py run [SEED_RANGE] [WORKERS]
    .venv/bin/python spike/whiteout_diagnosis.py replay [SEED_RANGE] [WORKERS]

``run`` plays worlds with the oracle planner (``sim.runner.WorldPlanner``)
and the scripted executor, as ``sim_play_check`` does, and records every
battle's start: the battle's kind (wild / gate trainer / gym trainer / gym
leader), the party and the enemy party (size, levels, HP), the party's HP
fraction, potions in the bag, the distance in maps to the nearest Pokemon
Center, runner steps and battles since the last heal, and how far the quest
had got. A battle the party loses is a whiteout (the episode ends there).

``replay`` replays each whiteout world up to its whiteout battle with a
different battle player at that battle only (the heal rule, and with
``--solver`` the solver's fast setting): the play before that battle is
identical, so the battle starts from the same state, and the replay shows
whether better battle play would have won it. Results are cached per world
under ``states/wo_diag`` (git-ignored) and summarised by ``report``.

Seeds default to 8000-8199 (training seeds; eval seeds are refused), both
battle-gate settings, as in ``gen_sft_planner.world_setting``.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))

from gen_sft_battle import rule_choice  # noqa: E402
from sim_key import quest_progress  # noqa: E402

from pokellmon.data import ITEMS, MOVES, SPECIES, type_multiplier  # noqa: E402
from pokellmon.output import ToolCall  # noqa: E402
from pokellmon.sim.game import SimEpisodeEnd, SimGame, SimUnsupported  # noqa: E402
from pokellmon.sim.quest import BADGE  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import (PLAY_STEPS, RUNNER_EXCEPTION,  # noqa: E402
                                  SimRunner, WorldPlanner, sim_config)
from pokellmon.sim.worldgen import (EVAL_SEEDS, generate_world, register,  # noqa: E402
                                    unregister)

OUT = Path(__file__).resolve().parent.parent / "states" / "wo_diag"
SEEDS = (8000, 8199)
POTION_WORDS = ("POTION", "ANTIDOTE", "PARLYZ HEAL", "AWAKENING", "FULL HEAL")


# -- battle choices ------------------------------------------------------------

def heal_choice(battle, game=None) -> str | None:
    """The heal rule: the best potion at a third of HP or less, else the rule."""
    from battle_solver import _heal, _PolicyState
    return _heal(battle, _PolicyState())


def solver_choice(battle, game) -> str | None:
    """The fast solver at a live battle (battle_solver's named fast config)."""
    from battle_solver import live_choice
    return live_choice(battle, game.battle_start)


def choice_to_call(choice: str | None, battle) -> ToolCall | None:
    """A Battle choice string as the harness tool call that makes it."""
    from battle_solver import choice_call
    return choice_call(choice, battle)


# -- recording -----------------------------------------------------------------

def map_distances(world, start) -> dict:
    """Map hops from ``start`` over connections and warps."""
    edges = defaultdict(set)
    for key, data in world.maps.items():
        key = tuple(key)
        for connection in data["connections"]:
            edges[key].add(tuple(connection["to"]))
        for warp in data["warps"]:
            edges[key].add(tuple(warp["to"]))
    distance = {tuple(start): 0}
    frontier = [tuple(start)]
    while frontier:
        nxt = []
        for key in frontier:
            for other in edges[key]:
                if other not in distance:
                    distance[other] = distance[key] + 1
                    nxt.append(other)
        frontier = nxt
    return distance


def heal_maps(world) -> set:
    keys = {tuple(key) for key, _, _ in world.heal}
    keys |= {tuple(key) for key in world.respawns}
    return keys


def potions(game) -> int:
    return sum(slot["quantity"] for slot in game.bag["items"]
               if ITEMS.get(slot["item"], "").upper() in POTION_WORDS)


def party_snapshot(game) -> list[dict]:
    return [{"species": mon.species, "name": SPECIES[mon.species]["name"],
             "level": mon.level, "hp": mon.hp,
             "max_hp": mon.stats["max_hp"], "status": mon.status}
            for mon in (game.mons or [])]


def hp_fraction(party: list[dict]) -> float:
    total = sum(mon["max_hp"] for mon in party)
    return sum(mon["hp"] for mon in party) / total if total else 0.0


def best_multiplier(moves: list[int], species: int) -> float:
    """The best type multiplier of a mon's damaging moves against ``species``."""
    types = SPECIES[species]["battle_types"]
    best = 0.0
    for move in moves:
        data = MOVES[move]
        if data["power"] <= 0:
            continue
        best = max(best, type_multiplier(data["type"], types))
    return best


class RecordingPlanner(WorldPlanner):
    """WorldPlanner that records battle starts and can swap its battle play.

    ``switch_at`` is a 0-based battle index: every battle before it is played
    by the rule; at it, ``choose`` picks (heal rule or fast solver); after it
    the rule again. With ``stop_after`` the run ends once that battle is over.
    """

    def __init__(self, game, records, heals, choose=None, switch_at=None,
                 stop_after=None, battle_player=None) -> None:
        super().__init__(game)
        self.records = records
        self.heals = heals
        self.choose = choose
        self.switch_at = switch_at
        self.stop_after = stop_after
        self.battle_player = battle_player

    def plan(self, obs):
        self._maybe_stop()
        return super().plan(obs)

    def act(self, obs):
        self._maybe_stop()
        if obs.situation in ("battle_menu", "battle_moves"):
            battle = self.game.battle
            if self.battle_player is not None:
                call = self.battle_player(self, obs)
                if call is not None:
                    return call
            index = self.game.battles - 1
            if (self.switch_at is not None and index == self.switch_at
                    and self.choose is not None):
                call = choice_to_call(self.choose(battle, self.game), battle)
                if call is not None:
                    return call
            call = choice_to_call(rule_choice(battle), battle)
            if call is not None:
                return call
        return super().act(obs)

    def _maybe_stop(self) -> None:
        if (self.stop_after is not None and self.game.battles > self.stop_after
                and self.game.battle is None):
            raise StopIteration


class RecordedGame(SimGame):
    """SimGame that records battle starts, heals and battle outcomes.

    A subclass, not monkeypatched methods: ``SimGame.snapshot`` pickles the
    game's ``__dict__``, so an instance attribute holding a closure would make
    the run's final hash fail.
    """

    def __init__(self, world, rng) -> None:
        super().__init__(world, rng)
        self.records: list[dict] = []
        self.heals: list[dict] = []
        self.harness = None
        # A counterfactual replay heals the party just before this battle
        # index (the base method, so the heal is not recorded as observed).
        self.heal_before: int | None = None
        self._distance = map_distances(world, self.key)
        self._centres = heal_maps(world)

    def begin_battle(self, make) -> None:
        if self.heal_before is not None and self.battles == self.heal_before:
            SimGame._heal_party(self)
        record = {
            "index": self.battles,
            "map": self.maps[self.key]["name"],
            "map_kind": self.world.kinds.get(self.key, ""),
            "position": [self.x, self.y],
            "step": self.harness.step,
            "quest": quest_progress(self),
            "chain": len(self.world.quest.steps),
            "party": party_snapshot(self),
            "potions": potions(self),
            "centre_distance": min((self._distance.get(key, 99)
                                    for key in self._centres), default=99),
            "battles_since_heal": self.battles - (
                self.heals[-1]["battle"] if self.heals else 0),
            "steps_since_heal": self.harness.step - (
                self.heals[-1]["step"] if self.heals else 0),
            "outcome": None,
        }
        super().begin_battle(make)
        battle = self.battle
        record["trainer"] = bool(battle.trainer)
        person = getattr(self, "battle_person", None)
        record["role"] = getattr(person, "role", "") if person else ""
        record["enemy"] = [
            {"species": mon.species, "name": SPECIES[mon.species]["name"],
             "level": mon.level, "hp": mon.hp,
             "max_hp": mon.stats["max_hp"]}
            for mon in battle.enemy_party]
        record["player_moves"] = [list(mon.moves) for mon in battle.party]
        self.records.append(record)

    def _heal_party(self) -> None:
        self.heals.append({"battle": self.battles, "step": self.harness.step,
                           "map": self.maps[self.key]["name"]})
        super()._heal_party()

    def _battle_text_done(self) -> None:
        super()._battle_text_done()
        if self.battle is None and self.records \
                and self.records[-1]["outcome"] is None:
            self.records[-1]["outcome"] = self.battle_outcome


def play_recorded(world, choose=None, switch_at=None, stop_after=None,
                  heal_first=None, battle_player=None,
                  max_steps: int = PLAY_STEPS) -> dict:
    """play_world with per-battle records and an optional battle player swap."""
    started = time.monotonic()
    register(world)
    try:
        game = RecordedGame(world, Rng(world.seed))
        game.heal_before = heal_first
        policy = RecordingPlanner(game, game.records, game.heals, choose=choose,
                                  switch_at=switch_at, stop_after=stop_after,
                                  battle_player=battle_player)
        sim = SimRunner(game, policy=policy, config=sim_config(max_steps))
        game.harness = sim.harness
        sim.start()
        planned_stop = False
        try:
            try:
                sim.harness.run()
            except Exception as exc:  # SnapshotInBattle is a SimUnsupported
                if type(exc).__name__ != "SnapshotInBattle":
                    raise
            if stop_after is not None and game.battles > stop_after \
                    and game.battle is None:
                planned_stop = True
            if game.episode_end is not None:
                stop = game.episode_end
            elif BADGE in game.quest_flags:
                stop = "quest done"
            elif planned_stop:
                stop = "replay stop"
            elif sim.harness.stop_reason == "max steps":
                stop = "step cap"
            elif policy.unresolved:
                stop = f"stuck: {policy.unresolved}"
            else:
                stop = f"stopped: {sim.harness.stop_reason}"
        except SimEpisodeEnd as end:
            stop = end.cause
        except (SimUnsupported,) as exc:
            stop = f"refused: {exc}"
        return {"seed": world.seed, "stop": stop,
                "seconds": round(time.monotonic() - started, 2),
                "steps": sim.harness.step, "battles": game.battles,
                "progress": quest_progress(game),
                "chain": len(world.quest.steps),
                "flags": sorted(game.quest_flags),
                "records": game.records, "heals": game.heals,
                "rows": [{"step": row.get("step"),
                          "situation": row.get("situation"),
                          "call": str(row.get("call")),
                          "result": str(row.get("result"))}
                         for row in sim.harness.rows],
                "runner_exceptions": [row["result"] for row in sim.harness.rows
                                      if str(row.get("result", "")).startswith(
                                          RUNNER_EXCEPTION)]}
    finally:
        unregister(world)


# -- one seed ------------------------------------------------------------------

def play_one(seed: int, gates: bool, replay: bool = False,
             solver: bool = False, solver_play: bool = False) -> dict:
    world = generate_world(seed, battle_gates=gates)
    if solver_play:
        from battle_solver import battle_call
        result = play_recorded(world, battle_player=battle_call)
    else:
        result = play_recorded(world)
    result["gates"] = gates
    result["kind"] = "play"
    if replay:
        whiteouts = [record for record in result["records"]
                     if record["outcome"] == 2]
        result["replays"] = []
        for record in whiteouts:
            index = record["index"]
            row = {"index": index, "heal": None, "full_hp": None,
                   "solver": None}
            arms = [("heal", heal_choice, None),
                    ("full_hp", None, index),
                    ("solver", solver_choice if solver else None, None)]
            for name, choose, heal_first in arms:
                if name == "solver" and choose is None:
                    continue
                stats = None
                if name == "solver":
                    from battle_solver import LIVE_STATS
                    LIVE_STATS.update(calls=0, timeouts=0, cached=0,
                                      different=0, seconds=0.0)
                try:
                    replay_result = play_recorded(
                        generate_world(seed, battle_gates=gates),
                        choose=choose, switch_at=index, stop_after=index,
                        heal_first=heal_first)
                except Exception as exc:  # noqa: BLE001 - one replay's bug
                    row[name] = {"error": f"{type(exc).__name__}: {exc}"}
                    continue
                if name == "solver":
                    from battle_solver import LIVE_STATS
                    stats = dict(LIVE_STATS)
                after = (replay_result["records"][index]
                         if len(replay_result["records"]) > index else {})
                row[name] = {"outcome": after.get("outcome"),
                             "stop": replay_result["stop"],
                             "party": after.get("party"),
                             "enemy": after.get("enemy"),
                             "solver_stats": stats,
                             "seconds": replay_result.get("seconds")}
            result["replays"].append(row)
    return result


def _job(seed: int, gates: bool, replay: bool, solver: bool,
         solver_play: bool = False) -> dict:
    started = time.monotonic()
    try:
        result = play_one(seed, gates, replay, solver, solver_play)
    except Exception as exc:  # noqa: BLE001 - one world's bug, recorded
        import traceback
        return {"seed": seed, "gates": gates, "kind": "play",
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-800:]}
    result["seconds"] = round(time.monotonic() - started, 1)
    return result


def run(seeds: list[int], workers: int, replay: bool, solver: bool,
        solver_play: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = ("play" if not replay else
              "replay_solver" if solver else "replay_heal")
    if solver_play:
        suffix = "solver_play"
    jobs = [(seed, gates) for gates in (False, True) for seed in seeds]
    print(f"{len(jobs)} worlds, {workers} workers, {suffix}", flush=True)
    done = 0
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_job, seed, gates, replay, solver,
                               solver_play): (seed, gates)
                   for seed, gates in jobs}
        for future in cf.as_completed(futures):
            seed, gates = futures[future]
            result = future.result()
            done += 1
            path = OUT / f"{suffix}_{seed}_{int(gates)}.json"
            path.write_text(json.dumps(result))
            whiteouts = sum(record["outcome"] == 2
                            for record in result.get("records", []))
            print(f"[{done}/{len(jobs)}] seed {seed} gates {int(gates)}: "
                  f"{result.get('stop', result.get('error'))} whiteouts "
                  f"{whiteouts} {result.get('seconds')} s", flush=True)


# -- report --------------------------------------------------------------------

def load(suffix: str) -> list[dict]:
    return [json.loads(path.read_text())
            for path in sorted(OUT.glob(f"{suffix}_*.json"))]


def share(count: int, total: int) -> str:
    return f"{count:4d}  {count / total:6.1%}" if total else f"{count:4d}"


def paired_ci(values: list[float], base: list[float]) -> tuple[float, float, float]:
    """(mean difference, 2.5%, 97.5%) of 10,000 paired bootstrap resamples,
    seed 0 (docs/eval-v3.md's rule)."""
    diffs = [a - b for a, b in zip(values, base)]
    n = len(diffs)
    rng = random.Random(0)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(10_000))
    return (sum(diffs) / n, means[250], means[9750])


def hp_band(fraction: float) -> str:
    if fraction < 0.25:
        return "<25%"
    if fraction < 0.5:
        return "25-50%"
    if fraction < 0.75:
        return "50-75%"
    return ">=75%"


def outcome_mix(rows: list, field: str) -> Counter:
    return Counter((row.get(field) or {}).get("outcome") for row in rows)


def outcome_line(counter: Counter, total: int) -> str:
    names = {1: "won", 2: "lost", 4: "ran", None: "unfinished"}
    return "  ".join(f"{names.get(outcome, outcome)} {count} "
                     f"({count / total:.0%})"
                     for outcome, count in sorted(
                         counter.items(), key=lambda item: -item[1]))


def kind_of(record: dict) -> str:
    if not record["trainer"]:
        return "wild"
    if record["role"] == "leader":
        return "gym leader"
    return "gym trainer" if record["map_kind"] == "gym" else "gate trainer"


def report() -> None:
    rows = [row for row in load("play") if "error" not in row]
    if not rows:
        print("no results: run first")
        return
    print(f"PLAYED: {len(rows)} worlds (seeds {SEEDS[0]}-{SEEDS[1]}, "
          "both gate settings)")
    stops = Counter(row["stop"] for row in rows)
    for cause, count in stops.most_common():
        print(f"  {share(count, len(rows))}  {cause}")
    whiteout_worlds = [row for row in rows
                       if any(record["outcome"] == 2
                              for record in row["records"])]
    battles = [record for row in rows for record in row["records"]]
    lost = [record for record in battles if record["outcome"] == 2]
    print(f"\nBATTLES: {len(battles)} played, {len(lost)} lost "
          f"({len(lost) / len(battles):.1%}); {len(whiteout_worlds)} worlds "
          f"whited out ({len(whiteout_worlds) / len(rows):.1%})")

    print("\nwhiteout battles by kind (of all battles of that kind):")
    by_kind = Counter(kind_of(record) for record in lost)
    all_kinds = Counter(kind_of(record) for record in battles)
    for name, count in by_kind.most_common():
        print(f"  {name:12} {share(count, all_kinds[name])}  "
              f"(all {all_kinds[name]})")

    def starts(records: list[dict], title: str) -> None:
        print(f"\n{title} ({len(records)})")
        bands = Counter(hp_band(hp_fraction(r["party"])) for r in records)
        print("  party HP at the start: " + "  ".join(
            f"{band} {bands[band]} ({bands[band] / len(records):.0%})"
            for band in ("<25%", "25-50%", "50-75%", ">=75%")))
        sizes = Counter(f"party {len(r['party'])} vs enemy {len(r['enemy'])}"
                        for r in records)
        print("  party vs enemy size: " + "; ".join(
            f"{name} {count} ({count / len(records):.0%})"
            for name, count in sizes.most_common(5)))
        gaps = [max(mon["level"] for mon in r["enemy"])
                - max(mon["level"] for mon in r["party"]) for r in records]
        print(f"  enemy top level minus party top level: "
              f"mean {sum(gaps) / len(gaps):+.1f}, range "
              f"{min(gaps):+d}..{max(gaps):+d}; party at or below the "
              f"enemy's {sum(gap >= 0 for gap in gaps)} "
              f"({sum(gap >= 0 for gap in gaps) / len(gaps):.0%})")
        print(f"  potions in the bag: none {sum(not r['potions'] for r in records)}"
              f" ({sum(not r['potions'] for r in records) / len(records):.0%})")
        for cut in (0, 1, 2, 3):
            count = sum(r["centre_distance"] <= cut for r in records)
            print(f"  nearest Center <= {cut} map(s): {count} "
                  f"({count / len(records):.0%})")
        print(f"  battles since the last heal: "
              f"{dict(sorted(Counter(r['battles_since_heal'] for r in records).items()))}")
        fractions = [r["quest"] / r["chain"] for r in records if r["chain"]]
        print(f"  quest progress: mean {sum(fractions) / len(fractions):.2f} "
              f"of the chain; no step yet {sum(not f for f in fractions)} "
              f"({sum(not f for f in fractions) / len(fractions):.0%}); "
              f"at the gym's own stage or later "
              f"{sum(r['quest'] >= r['chain'] - 1 for r in records)}")
        bad = 0
        for record in records:
            enemy = record["enemy"][0]["species"] if record["enemy"] else 0
            best = max((best_multiplier(moves, enemy)
                        for moves in record["player_moves"]), default=0)
            bad += best <= 1
        print(f"  party has no super-effective damaging move: {bad} "
              f"({bad / len(records):.0%})")

    starts(lost, "WHITEOUT BATTLE STARTS")
    leader_lost = [r for r in lost if kind_of(r) == "gym leader"]
    starts(leader_lost, "GYM LEADER WHITEOUTS")

    solver_rows = [row for row in load("solver_play") if "error" not in row]
    if solver_rows:
        base = {(row["seed"], row["gates"]): row for row in rows}
        other = {(row["seed"], row["gates"]): row for row in solver_rows}
        shared = sorted(set(base) & set(other))
        print(f"\nTHE SAME SAMPLE WITH THE FAST SOLVER ({len(shared)} worlds)")
        causes = sorted({base[key]["stop"] for key in shared}
                        | {other[key]["stop"] for key in shared})
        print(f"  {'stop':50} {'rule':>8} {'solver':>8}")
        for cause in causes:
            a = sum(base[key]["stop"] == cause for key in shared)
            b = sum(other[key]["stop"] == cause for key in shared)
            print(f"  {cause[:50]:50} {a / len(shared):7.1%} "
                  f"{b / len(shared):8.1%}")
        white = Counter((base[key]["stop"] == "whiteout",
                         other[key]["stop"] == "whiteout") for key in shared)
        done = Counter((base[key]["stop"] == "quest done",
                        other[key]["stop"] == "quest done") for key in shared)
        print(f"  whiteout under the rule and not under the solver: "
              f"{white[(True, False)]}; the reverse: {white[(False, True)]}")
        print(f"  quest done under the rule and not under the solver: "
              f"{done[(True, False)]}; the reverse: {done[(False, True)]}")
        for name, pick in (("whiteout", lambda row: row["stop"] == "whiteout"),
                           ("quest done",
                            lambda row: row["stop"] == "quest done")):
            base_values = [float(pick(base[key])) for key in shared]
            other_values = [float(pick(other[key])) for key in shared]
            diff, low, high = paired_ci(other_values, base_values)
            print(f"  paired change in {name} rate (solver - rule): "
                  f"{diff:+.1%} [{low:+.1%}, {high:+.1%}] n={len(shared)}")

    # -- replays -----------------------------------------------------------
    heal = [row for row in load("replay_heal") if "error" not in row]
    solver = [row for row in load("replay_solver") if "error" not in row]
    merged: dict[tuple, dict] = {}
    for row in heal + solver:
        key = row["seed"] + 1000000 * int(row["gates"])
        for replay in row["replays"]:
            slot = merged.setdefault((key, replay["index"]),
                                     {"records": row["records"], "replay": {}})
            slot["replay"].update({name: value
                                   for name, value in replay.items()
                                   if value is not None})
    if not merged:
        return
    flat = [(slot["records"], slot["replay"]) for _, slot in sorted(merged.items())]
    print(f"\nWOULD ANOTHER BATTLE PLAYER HAVE WON? ({len(flat)} whiteout battles)")
    for field, title in (("heal", "heal rule"),
                         ("full_hp", "full HP at the start, rule play"),
                         ("solver", "fast solver")):
        mix = outcome_mix([replay for _, replay in flat], field)
        if not mix or set(mix) == {None}:
            continue
        print(f"  {title:32} {outcome_line(mix, len(flat))}")

    if solver:
        print("\n  fast solver by kind (won / ran / lost / unfinished):")
        for kind in ("wild", "gate trainer", "gym trainer", "gym leader"):
            selected = [replay for records, replay in flat
                        if replay.get("solver")
                        and replay["index"] < len(records)
                        and kind_of(records[replay["index"]]) == kind]
            if not selected:
                continue
            mix = outcome_mix(selected, "solver")
            print(f"    {kind:12} n={len(selected):3}  won {mix.get(1, 0):2}  "
                  f"ran {mix.get(4, 0):2}  lost {mix.get(2, 0):2}  "
                  f"unfinished {mix.get(None, 0):2}")
        stats = [replay["solver"].get("solver_stats") for _, replay in flat
                 if replay.get("solver")]
        stats = [s for s in stats if s]
        calls = sum(s["calls"] for s in stats)
        timeouts = sum(s["timeouts"] for s in stats)
        if calls:
            print(f"    solver calls {calls}, cut by the time cap {timeouts} "
                  f"({timeouts / calls:.1%})")

        print("\nCAUSE ATTRIBUTION of the whiteout battles (a fix removes a "
              "whiteout when the replay ends won, or ran for wild):")
        battle_fix = [replay for _, replay in flat
                      if (replay.get("solver") or {}).get("outcome") in (1, 4)]
        rest = [replay for _, replay in flat if replay not in battle_fix]
        hp_fix = [replay for replay in rest
                  if (replay.get("full_hp") or {}).get("outcome") == 1]
        neither = [replay for replay in rest if replay not in hp_fix]
        for title, count in (
                ("better battle play (fast solver)", len(battle_fix)),
                ("full HP before the battle (rule play)", len(hp_fix)),
                ("neither: difficulty / party size", len(neither))):
            print(f"  {title:40} {count:3}  ({count / len(flat):5.1%})")


def parse_seeds(text: str | None) -> list[int]:
    if text is None:
        return list(range(SEEDS[0], SEEDS[1] + 1))
    seeds = []
    for part in text.split(","):
        low, _, high = part.partition("-")
        seeds += list(range(int(low), int(high or low) + 1))
    held = [seed for seed in seeds if seed in EVAL_SEEDS]
    if held:
        raise SystemExit(f"seeds {held[:3]} are held out for evaluation")
    return seeds


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    for name in ("run", "replay"):
        play = sub.add_parser(name)
        play.add_argument("seeds", nargs="?")
        play.add_argument("workers", nargs="?", type=int, default=3)
        play.add_argument("--solver", action="store_true")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "run":
        run(parse_seeds(args.seeds), args.workers, replay=False, solver=False,
            solver_play=args.solver)
    elif args.command == "replay":
        run(parse_seeds(args.seeds), args.workers, replay=True,
            solver=args.solver)
    else:
        report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
