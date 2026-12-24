"""The reasoning exam: planner questions from made-up worlds, each with the set
of first targets that are right given ONLY what the page has shown.

Held-out seeds 920000-929999 (worldgen.EVAL_SEEDS, used by no other eval and
never by training). Code plays the worlds (no model): it explores, sometimes
wanders after learning where to go, then moves the quest on. At every planner
call this file works out whether the player already KNOWS a useful next place:

  deliver   carrying the item, and the receiver was met before
  gate      a person who blocked the way said what to bring, and we have it
  clue      someone said which town a wanted person lives in, not yet met
  heal      the lead is at 34% HP or less, no potion, a Center was entered before
  explore   none of those, and this map has untried things
  leave     none of those, and nothing untried is left on this map

The first four are asked only when nothing on this map is untried (looking
around first would also be fair) and the page spells the need out. Pages with
another fair move are dropped: a hurt or poisoned party (outside heal), a road
that just opened, an errand in hand (for explore and leave), or a door or road
on the checklist that the harness itself would refuse. A target is
right when it is the first step of a shortest way there over roads and doors
already walked. For explore it is right when it
is untried; for leave when it is on the shortest way to a known untried thing.
Knowledge comes from the harness memory, never from the hidden map alone.

    .venv/bin/python spike/build_reasoning_exam.py play --seeds 920000-920199
    .venv/bin/python spike/build_reasoning_exam.py pick
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import re
import signal
import sys
from collections import Counter, defaultdict, deque
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "spike")]

import gen_sft_planner as gen  # noqa: E402
from eval_episodes import EpisodeTeacher, QueuedArm, accepted_points, explorer_labels  # noqa: E402
from pokellmon.llm import LLMPolicy  # noqa: E402
from pokellmon.oracle import rule_battle  # noqa: E402
from pokellmon.sim.battle import Refused  # noqa: E402
from pokellmon.sim.game import SimEpisodeEnd, SimGame, SimUnsupported  # noqa: E402
from pokellmon.sim.rng import Rng  # noqa: E402
from pokellmon.sim.runner import SimRunner, SnapshotInBattle, sim_config  # noqa: E402
from pokellmon.sim.worldgen import generate_world, register, unregister  # noqa: E402
from pokellmon.world import DIRECTION_WORDS, MAPS  # noqa: E402

SEEDS = range(920000, 930000)
OUT = ROOT / "states/eval/reasoning_v1"
# The switches of the live v6b runs (scratch/serving/live_1222/run_travel.py).
LIVE = ("target_fixes", "facts_not_verdicts", "show_status", "field_items",
        "show_move_types", "game_primer", "npc_names", "talk_fixes",
        "lift_on_party", "loop_guard")
KINDS = ("deliver", "gate", "clue", "heal", "explore", "leave")
KNOWN = KINDS[:4]
LOW_HP, OK_HP = 0.34, 0.5
WANDER = (0, 4, 8, 12, 16)     # decisions spent wandering once a goal is known
MAX_DECISIONS = 70
WORLD_SECONDS = 30              # a normal world takes about one
KEEP = {"explore": 0.01, "leave": 0.1}   # common, so only a sample is stored
HEAL_EVERY = 5                  # every fifth seed is a low-HP world
NEWS = 6                        # decisions a changed quest still counts as news
MAX_RIGHT_SHARE = 0.5           # a random pick must be wrong at least half the time
PER_KIND = 20                   # and one question per world
ASKED = KINDS[:5]               # leave: nearly every road out is right, no fair test
SAYS = {"npc": "I'll talk to {0} and see what they say.",
        "sign": "I'll read {0}.", "door": "I'll go through {0}.",
        "exit": "I'll cross {0}.", "region": "I'll look at the unseen area {0}."}


class Knowledge:
    """What the player could know now, and which first targets follow from it."""

    def __init__(self, teacher) -> None:
        self.game, self.memory = teacher.game, teacher.runner.world
        self.quest = self.game.world.quest
        self.flags = frozenset(self.game.quest_flags)
        self.here = self.quest.node(self.game.key, (self.game.x, self.game.y),
                                    self.flags)
        self.points = accepted_points(teacher)
        taken = {i["label"] for i in self.points}
        self.refused = any(i["kind"] in ("door", "exit") and i["label"] not in taken
                           for i in getattr(teacher.obs, "point_items", None) or [])
        self.news = teacher.news

    def talked(self, key, person) -> bool:
        return self.memory.talk_count(key, f"N{person.local_id}") > 0

    def heard(self) -> str:
        """Every page the player has been shown, from people and signs."""
        said = [talk.get("last", "") + " " + talk.get("prev", "")
                for talks in self.memory.talks.values() for talk in talks.values()]
        world = self.game.world
        for (key, x, y), pages in world.signs.items():
            label = self.memory.point_labels.get(key, {}).get(f"sign:{x},{y}")
            if label and self.memory.read_count_key(key, label):
                said += pages
        return " ".join(" ".join(said).split())

    def goals(self) -> list[tuple]:
        """(kind, map, person tile or None) of every useful place now known."""
        state = self.game.state()
        lead = state["party"][0] if state["party"] else None
        share = lead["hp"] / max(1, lead["max_hp"]) if lead else 1
        unwell = any(mon["hp"] / max(1, mon["max_hp"]) < OK_HP or mon["status"]
                     for mon in state["party"])
        if share < OK_HP and any("POTION" in slot["name"] for slots in
                                 state["bag"].values() for slot in slots):
            return [("hurt", None, None)]
        heard, found = self.heard(), []
        for (key, x, y), person in self.game.world.people.items():
            done = person.sets_flag in self.flags
            ready = person.needs_flag is None or person.needs_flag in self.flags
            if person.role == "nurse":
                if share <= LOW_HP and key in self.memory.visited:
                    found.append(("heal", key, (x, y)))
            elif person.role == "receiver" and ready and not done \
                    and self.talked(key, person):
                found.append(("deliver", key, (x, y)))
            elif person.role == "gate" and person.needs_flag and ready \
                    and not done and self.talked(key, person):
                # "Come back when you've done what's needed" names no need.
                if "Come back with" in " ".join(person.waiting).replace("\n", " "):
                    found.append(("gate", key, (x, y)))
                else:
                    found.append(("vague", None, None))
            elif person.role == "giver" and not done \
                    and not self.talked(key, person):
                told = re.search(re.escape(person.name) + r" lives [^.]*? ([A-Z][A-Z ]+)\.",
                                 heard, re.I)
                town = told and next(
                    (k for k, m in self.game.world.maps.items()
                     if self.game.world.kinds.get(k) == "town"
                     and told.group(1).upper().endswith(m["name"].upper())), None)
                if town and town in self.memory.visited:
                    found.append(("clue", town, None))
        if share <= LOW_HP:
            return [goal for goal in found if goal[0] == "heal"] or [("hurt", None, None)]
        if unwell:
            return [("hurt", None, None)]
        return found

    def errand(self) -> bool:
        """What someone waits for is in hand, whether or not they were met."""
        return any(p.role in ("receiver", "gate") and p.needs_flag in self.flags
                   and p.sets_flag not in self.flags
                   for p in self.game.world.people.values())

    def fresh(self, key, item) -> bool:
        label, kind = item["label"], item["kind"]
        if kind == "npc":
            return not self.memory.talk_count(key, label)
        if kind == "sign":
            return not self.memory.read_count_key(key, label)
        if kind == "region":
            return True
        if kind == "door":
            return not self.memory.entered_key(key, label) and not any(
                (warp["x"], warp["y"]) == tuple(item["tile"])
                and tuple(warp["to"]) in self.memory.visited
                for warp in MAPS[key]["warps"])
        # An edge walked in through still reads "not crossed", but the exits
        # line names the visited map behind it.
        return kind == "exit" and not any(
            DIRECTION_WORDS[link["direction"]] == item["direction"]
            and tuple(link["to"]) in self.memory.visited
            for link in MAPS[key]["connections"])

    def first_steps(self, reached, walked: bool = True) -> tuple[set, int]:
        """The entities that start a shortest walked way to ``reached`` and
        its length in targets (0 = already there, 1 = one target)."""
        best, firsts = None, set()
        queue, depth = deque([(self.here, 0, None)]), {self.here: 0}
        starts: dict = defaultdict(set)
        while queue:
            node, steps, _ = queue.popleft()
            if best is not None and steps > best:
                break
            hit = reached(node)
            if hit is not None:
                extra = steps + len(hit[:1])
                if best is None or extra < best:
                    best, firsts = extra, set()
                if extra == best:
                    firsts |= starts[node] if steps else set(hit)
                continue
            for entity, nxt in self.quest.actions(node):
                if entity[0] == "npc" or walked and tuple(sorted(
                        (node[0], nxt[0]))) not in self.memory.walked:
                    continue
                if nxt not in depth:
                    depth[nxt] = steps + 1
                    queue.append((nxt, steps + 1, None))
                if depth[nxt] == steps + 1:
                    starts[nxt] |= starts[node] if steps else {entity}
        return firsts, best or 0

    def steer(self) -> set[str]:
        """For the code player only: towards someone who will say what they
        wait for (a receiver, gate person or nurse not met yet), so the pool
        holds worlds where the need was seen before it could be met."""
        for (key, x, y), person in self.game.world.people.items():
            waits = person.role in ("receiver", "gate") and person.needs_flag \
                and person.needs_flag not in self.flags
            if (waits or person.role == "nurse") and not self.talked(key, person):
                firsts, _ = self.first_steps(
                    lambda node: [e for e, _ in self.quest.actions(node)
                                  if e == ("npc", (x, y))] or None
                    if node[0] == key else None, walked=False)
                if firsts and self.labels(firsts):
                    return self.labels(firsts)
        return set()

    def labels(self, entities) -> set[str]:
        out = set()
        for item in self.points:
            entity = {"door": ("door", tuple(item["tile"] or ())),
                      "npc": ("npc", tuple(item["tile"] or ())),
                      "exit": ("exit", direction_key(item.get("direction")))
                      }.get(item["kind"])
            if entity in entities:
                out.add(item["label"])
        return out

    def question(self) -> dict | None:
        goals = self.goals()
        if self.refused or any(kind in ("hurt", "vague") for kind, _, _ in goals):
            return None
        if "road" in self.news or not goals and (self.news or self.errand()):
            return None               # following that up is fair too
        key, hops, right = self.here[0], 0, set()
        fresh = {i["label"] for i in self.points if self.fresh(key, i)}
        # An edge walked in through still reads "not crossed" on the page.
        unsure = {i["label"] for i in self.points if i["kind"] == "exit"
                  and not self.memory.crossed_key(key, i["label"])} - fresh
        if goals:
            if fresh or unsure:
                return None       # looking around here first is also fair
            kinds = []
            for kind, where, tile in goals:
                if tile is None and where == key:
                    return None       # in the town, the house is not known
                def reached(node, where=where, tile=tile):
                    if node[0] != where:
                        return None
                    if tile is None:
                        return []
                    hit = [e for e, _ in self.quest.actions(node) if e == ("npc", tile)]
                    return hit or None
                firsts, steps = self.first_steps(reached)
                names = self.labels(firsts)
                if not names:
                    return None       # known, but not on this page's checklist
                right |= names
                kinds.append((steps, kind, MAPS[where]["name"]))
            hops, kind, place = min(kinds)
        else:
            kind, place = ("explore", "") if fresh else ("leave", "")
            right = fresh | unsure if fresh else fresh
            if not fresh:
                if unsure:
                    return None
                there = {k for k in self.memory.visited if k in self.game.world.maps
                         and k != key and (any(
                             i["kind"] != "edge" and self.fresh(k, i)
                             for i in self.memory.points_for_map(k))
                             or any(tuple(link["to"]) not in self.memory.visited
                                    for link in MAPS[k]["connections"]))}
                # Any map with untried things will do, not only the nearest.
                ways = [self.first_steps(lambda node, k=k: [] if node[0] == k else None)
                        for k in there]
                firsts = set().union(*(way for way, _ in ways))
                hops = min((steps for way, steps in ways if way), default=0)
                right = self.labels(firsts)
        labels = [i["label"] for i in self.points]
        if not right or len(right) == len(set(labels)):
            return None
        return {"kind": kind, "place": place, "hops": hops, "right": sorted(right),
                "labels": list(dict.fromkeys(labels)),
                "points": [{k: v for k, v in i.items() if k != "frontier"}
                           for i in self.points],
                "fresh": sorted(fresh),
                "goals": len(goals), "outdoor": bool(MAPS[key]["connections"])}


def direction_key(word) -> str:
    return next((d for d, w in DIRECTION_WORDS.items() if w == word), "")


class Collector(EpisodeTeacher):
    """Plays by code and keeps every planner page that makes a question."""

    def __init__(self, game) -> None:
        super().__init__(game, QueuedArm())
        self.rng = random.Random(game.world.seed)
        self.questions: list[dict] = []
        self.known_since: int | None = None
        self.wander = 0
        self.low = game.world.seed % HEAL_EVERY == 0
        self.flags_before = frozenset(game.quest_flags)
        self.changed: dict[str, int] = {}    # what changed -> decision index

    @property
    def news(self) -> set[str]:
        return {what for what, when in self.changed.items()
                if self.decision_index - when < NEWS}

    def _llm_plan(self, obs):
        for flag in frozenset(self.game.quest_flags) - self.flags_before:
            self.changed["road" if flag.startswith("open:") else "quest"] = \
                self.decision_index
        self.flags_before = frozenset(self.game.quest_flags)
        know = Knowledge(self)
        if self.last_map not in (None, self.game.key):
            self.came_from = self.last_map
        if self.low and self.decision_index % 8 == 7 \
                and any(role.role == "nurse" and know.talked(key, role)
                        for (key, _, _), role in self.game.world.people.items()):
            self.hurt_next = True
        question = know.question()
        known = any(kind in KNOWN for kind, _, _ in know.goals())
        if known and self.known_since is None:
            self.known_since = self.decision_index
            self.wander = self.rng.choice(WANDER)
        if not known:
            self.known_since = None
        waited = self.decision_index - self.known_since if known else 0
        if question and self.rng.random() < KEEP.get(question["kind"], 1):
            listed = [line.split()[0] for line in self.planner_prompt.split(
                "== CHECKLIST ==")[1].split("\n== ")[0].splitlines() if line.split()]
            question["labels"].sort(key=listed.index)   # as the page lists them
            self.questions.append(
                question | {"seed": self.game.world.seed, "index": self.decision_index,
                            "waited": waited, "map": MAPS[self.game.key]["name"],
                            "back": sorted(know.labels(
                                entity for entity, nxt in know.quest.actions(know.here)
                                if entity[0] != "npc" and nxt[0] == self.came_from)),
                            "prompt": self.planner_prompt})
        labels = explorer_labels(self)
        follow = (sorted(question["right"] if question else self.best())
                  if known and waited >= self.wander else
                  [] if known or self.rng.random() < 0.4 else
                  sorted(know.steer() or self.best()))
        if not follow and self.rng.random() < 0.25:
            self.rng.shuffle(labels)
        order = follow + [label for label in labels if label not in follow]
        kinds = {i["label"]: i["kind"] for i in know.points}
        self.arm.queue = deque(order)
        self.arm.check_queue()
        self.arm.kinds = kinds
        self.last_map = self.game.key
        return LLMPolicy.plan(self, obs)

    last_map = came_from = None
    hurt_next = False

    def best(self) -> list[str]:
        scores = self.quest_scores or {}
        allowed = {i["label"] for i in accepted_points(self)}
        top = max((v for k, v in scores.items() if k in allowed), default=None)
        return [k for k, v in scores.items()
                if k in allowed and v == top and v > self.quest_stay]

    def _ask(self, prompt: str) -> str:
        label = self.arm.queue.popleft() if self.arm.queue else "ZZZ"
        say = SAYS.get(self.arm.kinds.get(label, ""), "I'll try {0}.").format(label)
        return f'{say}\nset_target("{label}")'


def play(seed: int) -> list[dict]:
    if seed not in SEEDS:
        raise SystemExit(f"seed {seed} is outside the exam's own range")
    world = generate_world(seed, battle_gates=seed % 2 == 1)
    register(world)
    try:
        game = SimGame(world, Rng(world.seed))
        teacher = Collector(game)
        teacher.battle_player = rule_battle
        config = sim_config(1500)
        for name in LIVE:
            setattr(config, name, True)
        sim = SimRunner(game, policy=teacher, config=config)
        sim.start()
        harness, step_once = sim.harness, sim.harness._step_once

        def step() -> None:
            if teacher.hurt_next and game.battle is None:
                teacher.hurt_next = False
                gen.inject_low_hp(game, NoItems(seed))
            step_once()
            if teacher.decision_index >= MAX_DECISIONS:
                raise StopIteration

        harness._step_once = step
        stop = ""
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                harness.run()
            stop = harness.stop_reason
        except SnapshotInBattle:
            stop = "in battle"
        except (SimEpisodeEnd, SimUnsupported, Refused, StopIteration) as exc:
            stop = f"{type(exc).__name__}: {exc}"
        return [q | {"stop": stop} for q in teacher.questions]
    finally:
        unregister(world)


def play_limited(seed: int) -> tuple[int, str, list[dict]]:
    def late(*_):
        raise TimeoutError
    signal.signal(signal.SIGALRM, late)
    signal.alarm(WORLD_SECONDS)
    try:
        found = play(seed)
        return seed, found[0]["stop"] if found else "no questions", found
    except TimeoutError:
        return seed, "too slow", []
    finally:
        signal.alarm(0)


class NoItems(random.Random):
    """inject_low_hp's draws with every optional extra off, and no potions."""

    def random(self) -> float:
        return 0.99

    def randint(self, low: int, high: int) -> int:
        return low + int(super().random() * (high - low + 1))


# Habits that must not pass: each names labels from the page's own layout.
def habits(q: dict) -> dict[str, float]:
    right, labels = set(q["right"]), q["labels"]
    ways = [x for x in labels if x[0] in "DX" and x not in q["fresh"]]
    edges = [x for x in labels if x[0] == "X"]

    def share(named):
        return sum(x in right for x in named) / len(named) if named else 0.0
    return {"random": share(labels), "always untried": share(q["fresh"]),
            "any known way": share(ways), "turn round": share(q["back"]),
            "first road": share(edges[:1]), "last road": share(edges[-1:]),
            "first label": share(labels[:1]), "last label": share(labels[-1:])}


def pick() -> None:
    """A balanced exam: in every kind, no layout habit is right on more than
    half the questions, so a score above that needs the page to be read."""
    rows = [json.loads(line) for line in (OUT / "pool.jsonl").read_text().splitlines()]
    rng, chosen, worlds = random.Random(20261223), [], set()
    for kind in ASKED:
        pool = [q for q in rows if q["kind"] == kind
                and len(q["right"]) / len(q["labels"]) <= MAX_RIGHT_SHARE
                # A room's only door is no choice: these are asked outdoors.
                and (kind == "explore" or q["outdoor"])]
        rng.shuffle(pool)
        # Pages with three or more choices first (two only fill a short kind),
        # then longer ways and pages with failed tries on them, then the pages
        # that the fewest habits get right.
        pool.sort(key=lambda q: (
            len(q["labels"]) < 3, -(q["hops"] >= 3) - (q["waited"] >= 3),
            sum(v > 0.5 for v in habits(q).values())))
        hits: Counter = Counter()
        taken = 0
        for q in pool:
            own = {h for h, v in habits(q).items() if v > 0.5
                   and (kind, h) != ("explore", "always untried")}
            if taken == PER_KIND or q["seed"] in worlds \
                    or any(hits[h] >= PER_KIND // 2 for h in own):
                continue
            taken += 1
            hits.update(own)
            worlds.add(q["seed"])
            chosen.append(q | {"id": f"{kind}-{taken:02d}"})
        mine = [q for q in chosen if q["kind"] == kind]
        over = [h for h in habits(mine[0]) if (kind, h) != ("explore", "always untried")
                and sum(habits(q)[h] for q in mine) > len(mine) / 2]
        if taken < PER_KIND or over:
            raise SystemExit(f"{kind}: {taken} of {PER_KIND} questions, habits over half: {over}")
    (OUT / "exam.jsonl").write_text("".join(json.dumps(q) + "\n" for q in chosen))
    report(rows, "pool")
    report(chosen, "exam")


def report(rows: list[dict], name: str) -> None:
    print(f"\n{name}: {len(rows)} questions, {len({q['seed'] for q in rows})} worlds")
    for kind in (*KINDS, "known", "all"):
        group = [q for q in rows if kind in (q["kind"], "all")
                 or kind == "known" and q["kind"] in KNOWN]
        if not group:
            print(f"  {kind:8} 0")
            continue
        means = {h: sum(habits(q)[h] for q in group) / len(group)
                 for h in habits(group[0])}
        print(f"  {kind:8} {len(group):5}  worlds {len({q['seed'] for q in group}):4}"
              f"  waited>=3 {sum(q['waited'] >= 3 for q in group):4}"
              f"  hops {dict(sorted(Counter(q['hops'] for q in group).items()))}  "
              + " | ".join(f"{h} {v:.0%}" for h, v in means.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("play", "pick"))
    parser.add_argument("--seeds", default="920000-920199")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.command == "pick":
        return pick()
    low, high = map(int, args.seeds.split("-"))
    OUT.mkdir(parents=True, exist_ok=True)
    # Saved world by world, so a stopped build goes on where it was.
    done = {json.loads(line)["seed"] for line in open(OUT / "worlds.jsonl")} \
        if (OUT / "worlds.jsonl").exists() else set()
    todo = [seed for seed in range(low, high + 1) if seed not in done]
    with Pool(args.workers) as pool, (OUT / "pool.jsonl").open("a") as questions, \
            (OUT / "worlds.jsonl").open("a") as worlds:
        for seed, stop, found in pool.imap_unordered(play_limited, todo):
            questions.writelines(json.dumps(q) + "\n" for q in found)
            questions.flush()
            worlds.write(json.dumps({"seed": seed, "stop": stop}) + "\n")
            worlds.flush()
    rows = [json.loads(line) for line in (OUT / "pool.jsonl").read_text().splitlines()]
    print(Counter(json.loads(line)["stop"][:60] for line in open(OUT / "worlds.jsonl")))
    report(rows, "pool")


if __name__ == "__main__":
    main()
